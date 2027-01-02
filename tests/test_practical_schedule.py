"""CPU-only scheduler contracts for selected practical SDPA outputs."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming import (
    ContinuousBatchScheduler, ExecutionPolicy, LlamaModelAdapter, PlacementMode, SamplingConfig,
)
from layer_streaming import batch_scheduler
from layer_streaming.batch_schedule import BatchExecution, BatchSchedule, BatchScheduleCapability, RAGGED_CHUNKS
from layer_streaming.engine import plan_dense_rank_budget
from layer_streaming.parallel_topology import plan_pipeline_ranks
from tests.test_batch_scheduler import FakeKVRuntime
from tests.test_plan import tiny_config


class _PackedExecutor:
    top_k = 1
    requestwise_linear = True
    kv_cache = None

    def __init__(self):
        self.calls = []

    def begin(self, ids, position_ids, output_positions):
        self.calls.append((ids.tolist(), position_ids.tolist(), output_positions))
        return ids[:, list(output_positions)]

    def finish(self, selected):
        return SimpleNamespace(topk_values=selected.float().unsqueeze(-1),
                               topk_indices=selected.unsqueeze(-1))


def _advance(executor, state):
    for req, count in zip(executor.kv_cache.states, executor.kv_cache.query_lengths):
        req.sequence_length += count
    return state


class PracticalScheduleTest(unittest.TestCase):
    def scheduler(self):
        kv = FakeKVRuntime(pages=32)
        kv.attention_backend = SimpleNamespace(name="native_practical_sdpa")
        create = kv.create_request

        def request(limit, request_id):
            req = create(limit, request_id)
            req.pending_append = None
            return req

        kv.create_request = request
        executor = _PackedExecutor()
        runtime = SimpleNamespace(device=torch.device("cpu"), run=_advance)
        cap = BatchScheduleCapability(
            prefill_mode=RAGGED_CHUNKS, decode_widths=range(1, 4),
            full_prefill_tokens=3, visible_tokens=32, reservation_tokens=32, page_size=2,
            max_consecutive_prefills=2, aggregate_prefill_tokens=8,
            phase_routes=(("prefill", "gather_sdpa_prefill"), ("decode", "native_practical_sdpa")),
            execution=BatchExecution(compact_output=True, requestwise_decode=True,
                                     max_prefill_requests=3, max_decode_requests=3,
                                     prefill_required_bytes=1000, decode_required_bytes=1000,
                                     decode_reserved_bytes=1000),
        )
        schedule = BatchSchedule(cap, 8, 3, 3, 3, 32, 8, 3)
        # Supply scheduling limits without claiming a physical CUDA provider.
        with patch.object(batch_scheduler, "prepare_batch_schedule", return_value=schedule):
            scheduler = ContinuousBatchScheduler(kv, executor, runtime)
        self.addCleanup(scheduler.close)
        return scheduler

    def test_intermediate_chunks_and_packed_endpoint_ownership(self):
        s = self.scheduler()
        cfg = SamplingConfig(top_k=1, max_new_tokens=2)
        s.submit(17, (1, 2, 3, 4, 5, 6, 7), cfg)
        self.assertEqual(s.step(), {17: None})
        self.assertEqual(s.executor.calls[-1], ([[1, 2, 3]], [[0, 1, 2]], ()))
        self.assertEqual(s.requests[17].state.sequence_length, 3)
        s.submit(9, (8, 9), cfg)
        s.submit(2, (10,), cfg)
        self.assertEqual(s.step(), {17: None, 9: 9, 2: 10})
        self.assertEqual(s.executor.calls[-1], ([[4, 5, 6, 8, 9, 10]], [[3, 4, 5, 0, 1, 0]], (4, 5)))
        self.assertEqual(s.step(), {9: 9, 2: 10})
        self.assertEqual(s.executor.calls[-1][2], (0, 1))
        self.assertEqual(s.step(), {17: 7})
        self.assertEqual(s.executor.calls[-1][1:], ([[6]], (0,)))
        self.assertEqual(s.step(), {17: 7})
        self.assertCountEqual(s.kv_runtime.released, [17, 9, 2])
        self.assertIsNone(s.executor.kv_cache)

    def test_corrupt_endpoint_map_cancels_and_restores_cache(self):
        s = self.scheduler()
        for rid in (21, 22):
            s.submit(rid, (2, 3), SamplingConfig(top_k=1, max_new_tokens=1))

        def corrupt(executor, state):
            executor.kv_cache.output_request_indices = (1, 0)
            return state

        s.model_runtime.run = corrupt
        with self.assertRaisesRegex(ValueError, "output ownership"):
            s.step()
        self.assertCountEqual(s.kv_runtime.released, [21, 22])
        self.assertFalse(s.active)
        self.assertIsNone(s.executor.kv_cache)

    def test_wrong_provider_cannot_trigger_fallback(self):
        s = self.scheduler()
        s.submit(5, (2, 3), SamplingConfig(top_k=1, max_new_tokens=1))
        s.kv_runtime.attention_backend.name = "other"
        with self.assertRaisesRegex(ValueError, "backend changed"):
            s.step()
        self.assertEqual(s.kv_runtime.released, [5])
        self.assertEqual(s.executor.calls, [])

    def test_full_diagnostics_reserved_per_step_before_allocation(self):
        config = SimpleNamespace(**tiny_config(num_hidden_layers=8))
        for mode in (PlacementMode.RESIDENT, PlacementMode.STREAMED):
            policy = ExecutionPolicy(vocab_chunk_bytes=4096, lm_head_mode=mode)
            plan = LlamaModelAdapter().build_execution_plan(config, policy)
            rank = plan_pipeline_ranks(plan, ("cuda:0",))[0]
            opts = dict(slots=2, page_count=32, page_size=16, max_batch_tokens=8,
                        requestwise_linear=True, gpu_weight_budget_bytes=1 << 24,
                        pinned_budget_bytes=1 << 24)
            _, bare = plan_dense_rank_budget(plan, rank, config, **opts)
            opts["practical_sdpa"] = True
            _, practical = plan_dense_rank_budget(plan, rank, config, **opts)
            self.assertGreaterEqual(practical.gpu_activation_bytes - bare.gpu_activation_bytes,
                                    8 * config.vocab_size * 4)
            _, longer = plan_dense_rank_budget(plan, rank, config, **dict(opts, page_count=64))
            self.assertEqual(practical.gpu_activation_bytes, longer.gpu_activation_bytes)
            self.assertGreater(longer.gpu_kv_bytes, practical.gpu_kv_bytes)
            with self.assertRaisesRegex(ValueError, "planned total"):
                plan_dense_rank_budget(plan, rank, config, **opts, gpu_free_bytes=practical.gpu_total_bytes - 1)
