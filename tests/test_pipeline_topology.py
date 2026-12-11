import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from threading import Thread
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from layer_streaming import (
    ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter, adapter_for_config,
    PagedKVRuntime, PlacementMode, RequestKVCacheV1,
)
from layer_streaming.engine import plan_dense_rank_budget
from layer_streaming.parallel_topology import (
    LocalLayerKVCache, PipelineStepCoordinator, load_rank_weight_tensors,
    pack_pipeline_handoff, plan_pipeline_ranks, run_rank_cpu_stage,
    slice_pipeline_execution_plan, unpack_pipeline_handoff,
)
from tests.test_checkpoint_manifest import expected_tensors
from tests.test_plan import tiny_config
from tests.test_mixtral_adapter import tiny_mixtral
from tests.test_qwen3_moe_adapter import tiny_qwen3_moe


class PipelineTopologyTest(unittest.TestCase):
    def test_ragged_handoff_keeps_request_order_and_output_positions(self):
        source = SimpleNamespace(
            hidden_states=torch.arange(20.).reshape(1, 5, 4),
            position_ids=torch.tensor([[0, 1, 2, 0, 1]]),
            output_positions=torch.tensor([2, 4]),
            layer_values={}, logits=None,
        )
        handoff = pack_pipeline_handoff(source, (7, 9))
        restored = unpack_pipeline_handoff(handoff, (7, 9))
        torch.testing.assert_close(restored.hidden_states, source.hidden_states)
        torch.testing.assert_close(restored.position_ids, source.position_ids)
        torch.testing.assert_close(restored.output_positions, source.output_positions)
        source.hidden_states.zero_()
        source.output_positions.zero_()
        self.assertEqual(handoff.request_ids, (7, 9))
        self.assertEqual(handoff.output_positions.tolist(), [2, 4])
        with self.assertRaisesRegex(ValueError, "request order"):
            unpack_pipeline_handoff(handoff, (9, 7))
        source.output_positions = torch.tensor([4, 2])
        with self.assertRaisesRegex(ValueError, "output positions"):
            pack_pipeline_handoff(source, (7, 9))

    def test_eighty_layers_across_one_to_eight_ranks(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=80), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        for count in (1, 2, 3, 4, 8):
            with self.subTest(count=count):
                ranks = plan_pipeline_ranks(plan, range(count))
                self.assertEqual(tuple(len(rank.kv_layer_ids) for rank in ranks),
                                 (27, 27, 26) if count == 3 else
                                 tuple(80 // count for _ in ranks))
                self.assertEqual(tuple(layer for rank in ranks
                                       for layer in rank.kv_layer_ids), tuple(range(80)))
                self.assertIn("model.embed_tokens.weight", ranks[0].weight_names)
                self.assertIn("lm_head.weight", ranks[-1].weight_names)
                self.assertIn("model.norm.weight", ranks[-1].weight_names)
                self.assertEqual(sum(rank.streamed_bytes_per_token for rank in ranks),
                                 plan.stream_bytes_per_token)
                self.assertEqual(sum(rank.host_weight_bytes for rank in ranks),
                                 sum(spec.storage_nbytes for spec in plan.weights.values()
                                     if spec.alias_of is None))

    def test_explicit_nonuniform_layer_ownership(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=8), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        ranks = plan_pipeline_ranks(plan, ("cuda:7", "cuda:2", "cuda:5"),
                                    layer_counts=(1, 2, 5))
        self.assertEqual(tuple(rank.kv_layer_ids for rank in ranks),
                         ((0,), (1, 2), (3, 4, 5, 6, 7)))
        self.assertEqual(tuple(rank.device for rank in ranks),
                         ("cuda:7", "cuda:2", "cuda:5"))
        with self.assertRaisesRegex(ValueError, "layer counts"):
            plan_pipeline_ranks(plan, ("cuda:7", "cuda:2", "cuda:5"), (1, 1, 5))

    def test_invalid_devices_and_tied_head_replica(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(tie_word_embeddings=True), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        for devices in ((), (0, 0), range(4)):
            with self.assertRaises(ValueError):
                plan_pipeline_ranks(plan, devices)
        ranks = plan_pipeline_ranks(plan, range(2))
        self.assertIn("model.embed_tokens.weight", ranks[-1].weight_names)
        self.assertIn("lm_head.weight", ranks[-1].weight_names)

    def test_rank_plan_rebases_only_owned_weight_arenas(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=3), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        ranks = plan_pipeline_ranks(plan, ("cuda:3", "cuda:7"))
        local = [slice_pipeline_execution_plan(plan, rank) for rank in ranks]
        for rank, part in zip(ranks, local):
            self.assertEqual(set(part.weights), set(rank.weight_names))
            self.assertLess(part.host_arena_bytes, plan.host_arena_bytes)
            self.assertTrue(all(rank.layer_start <= unit.layer_id < rank.layer_stop
                                for unit in part.units))
            for item in part.units:
                for tensor in item.tensors:
                    self.assertEqual(tensor.host_offset,
                                     part.host_offsets[tensor.weight_name])
            for item in part.resident:
                self.assertLess(item.device_offset + item.storage_bytes,
                                part.resident_bytes + 1)
        self.assertEqual(tuple(len(part.units) for part in local), (8, 4))
        self.assertIn("lm_head.weight", local[-1].weights)
        self.assertNotIn("lm_head.weight", local[0].weights)

    def test_streaming_rank_budget_rejects_before_allocator(self):
        config = SimpleNamespace(**tiny_config(num_hidden_layers=8))
        plan = LlamaModelAdapter().build_execution_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096,
                                    embedding_mode=PlacementMode.STREAMED,
                                    lm_head_mode=PlacementMode.STREAMED),
        )
        rank = plan_pipeline_ranks(plan, ("cuda:7",))[0]
        options = dict(slots=2, page_count=32, page_size=16,
                       max_batch_tokens=128, gpu_weight_budget_bytes=1 << 20,
                       pinned_budget_bytes=1 << 20)
        local, budget = plan_dense_rank_budget(plan, rank, config, **options)
        self.assertLess(budget.gpu_weight_bytes, local.host_arena_bytes)
        self.assertGreater(budget.host_pinned_bytes, 0)
        self.assertEqual(budget.host_total_bytes,
                         budget.host_pageable_bytes + budget.host_pinned_bytes
                         + budget.host_load_temp_bytes)
        self.assertEqual(budget.gpu_weight_bytes,
                         budget.gpu_resident_bytes + budget.gpu_transfer_slots_bytes
                         + budget.gpu_workspace_bytes)
        with self.assertRaisesRegex(ValueError, "GPU weight slots"):
            plan_dense_rank_budget(plan, rank, config,
                                   **{**options, "gpu_weight_budget_bytes": 1})
        with self.assertRaisesRegex(ValueError, "pinned staging"):
            plan_dense_rank_budget(plan, rank, config,
                                   **{**options, "pinned_budget_bytes": 1})
        with self.assertRaisesRegex(ValueError, "host arena"):
            plan_dense_rank_budget(plan, rank, config,
                                   **{**options, "host_budget_bytes": 1})

    def test_rank_loads_only_owned_tensors_after_metadata_validation(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=2), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        ranks = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))
        tensors = expected_tensors(plan.weights.values())
        with TemporaryDirectory() as directory:
            filename = Path(directory) / "model.safetensors"
            save_file(tensors, str(filename))
            for rank in ranks:
                loaded = load_rank_weight_tensors(directory, plan, rank)
                self.assertEqual(set(loaded), set(rank.weight_names))
                self.assertTrue(all(torch.equal(loaded[name], tensors[name])
                                    for name in loaded))
            tensors["model.layers.1.self_attn.q_proj.weight"] = torch.zeros(1)
            save_file(tensors, str(filename))
            with patch("layer_streaming.parallel_topology.safe_open") as opening:
                with self.assertRaisesRegex(ValueError, "shape conflicts"):
                    load_rank_weight_tensors(directory, plan, ranks[1])
                opening.assert_not_called()

    def test_moe_experts_and_router_follow_layer_ownership(self):
        for config in (tiny_mixtral(), tiny_qwen3_moe()):
            model_type = config["model_type"] if isinstance(config, dict) else config.model_type
            with self.subTest(model=model_type):
                plan = adapter_for_config(config).build_execution_plan(
                    config, ExecutionPolicy(vocab_chunk_bytes=4096),
                )
                ranks = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))
                for rank in ranks:
                    self.assertEqual(rank.kv_layer_ids, (rank.rank,))
                    expert_names = [name for name in rank.weight_names
                                    if ".experts." in name]
                    self.assertTrue(expert_names)
                    self.assertTrue(all(name.startswith(
                        "model.layers.{}.".format(rank.rank),
                    ) for name in expert_names))
                    self.assertTrue(any(".gate.weight" in name
                                        for name in rank.weight_names))
                self.assertEqual(sum(item.host_weight_bytes for item in ranks),
                                 sum(spec.storage_nbytes for spec in plan.weights.values()
                                     if spec.alias_of is None))

    def test_ordered_handoff_empty_batch_and_step_reuse(self):
        for count in (1, 2, 3, 4, 8):
            with self.subTest(count=count):
                coordinator = PipelineStepCoordinator(count, 2)
                for step in range(2):
                    for microbatch in range(2):
                        shape = (0 if microbatch else 2, 3, 16)
                        for rank in range(count):
                            coordinator.submit(rank=rank, step=step,
                                               microbatch=microbatch, shape=shape)
                self.assertEqual(coordinator.expected, (2, 0, 0))

    def test_duplicate_shape_timeout_and_abort(self):
        coordinator = PipelineStepCoordinator(2, 1)
        with self.assertRaises(TimeoutError):
            coordinator.submit(rank=1, step=0, microbatch=0,
                               shape=(1, 2, 16), timeout_seconds=0.001)
        coordinator.submit(rank=0, step=0, microbatch=0, shape=(1, 2, 16))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            coordinator.submit(rank=0, step=0, microbatch=0, shape=(1, 2, 16))
        with self.assertRaisesRegex(ValueError, "shape changed"):
            coordinator.submit(rank=1, step=0, microbatch=0, shape=(1, 3, 16))
        coordinator.submit(rank=1, step=0, microbatch=0, shape=(1, 2, 16))
        with self.assertRaisesRegex(ValueError, "activation shape"):
            coordinator.submit(rank=0, step=1, microbatch=0, shape=(-1, 2, 16))
        result = []
        waiting = Thread(target=lambda: result.append(self._wait_for_abort(coordinator)))
        waiting.start()
        coordinator.abort(ValueError("rank failure"))
        waiting.join(timeout=1)
        self.assertEqual(result, ["rank failure"])

    def test_rank_local_kv_remaps_global_layer_ids(self):
        class Cache:
            calls = []

            def sequence_length(self):
                return 4

            def append_only(self, layer, key, value):
                self.calls.append(("append", layer))

            def attend(self, layer, query, **kwargs):
                self.calls.append(("attend", layer))

            def close(self):
                self.calls.append(("close",))

        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=3), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        rank = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))[1]
        cache = Cache()
        view = LocalLayerKVCache(cache, rank)
        self.assertEqual(view.sequence_length(), 4)
        view.append_only(2, None, None)
        view.attend(2, None)
        with self.assertRaisesRegex(ValueError, "not owned"):
            view.append_only(1, None, None)
        view.close()
        self.assertEqual(cache.calls, [("append", 0), ("attend", 0), ("close",)])

    def test_two_rank_cpu_logits_match_single_executor(self):
        class Resident(dict):
            device = torch.device("cpu")

        config = SimpleNamespace(**tiny_config(
            num_hidden_layers=2, hidden_size=32, intermediate_size=64,
            vocab_size=65, max_position_embeddings=64, rope_scaling=None,
            rope_theta=10000.0, hidden_act="silu", torch_dtype=torch.bfloat16,
        ))
        plan = LlamaModelAdapter().build_execution_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        ranks = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))
        torch.manual_seed(7)
        weights = Resident({
            name: (torch.ones(spec.storage_shape, dtype=torch.bfloat16)
                   if spec.role == "norm" else
                   torch.randn(spec.storage_shape, dtype=torch.bfloat16) / 8)
            for name, spec in plan.weights.items() if spec.alias_of is None
        })
        tokens = torch.tensor([[1, 2, 3]])
        with Llama31DecodeExecutor(config, weights, max_cache_length=16,
                                   allow_kv_reference=True) as single:
            state = single.begin(tokens)
            for unit in plan.units:
                state = single(unit, weights, state)
            expected = single.finish(state).logits
        local_executors = []
        managers = []
        try:
            state = None
            for rank in ranks:
                manager = PagedKVRuntime(
                    layer_count=len(rank.kv_layer_ids), num_query_heads=4,
                    num_kv_heads=2, head_dim=8, page_count=1,
                    page_size=16, dtype=torch.bfloat16, device="cpu",
                    allow_reference=True,
                )
                managers.append(manager)
                cache = LocalLayerKVCache(
                    RequestKVCacheV1(manager, manager.create_request(16)), rank,
                )
                resident = Resident({name: weights[name] for name in rank.weight_names
                                     if name in weights})
                executor = Llama31DecodeExecutor(config, resident, kv_cache=cache)
                local_executors.append(executor)
                local_weights = {name: weights[name] for name in rank.weight_names
                                 if name in weights}
                state = run_rank_cpu_stage(
                    rank, plan, executor, local_weights, state=state,
                    input_ids=tokens if rank.rank == 0 else None,
                )
                if rank.rank == 0:
                    handoff = pack_pipeline_handoff(state, (17,))
                    with self.assertRaisesRegex(ValueError, "request order"):
                        unpack_pipeline_handoff(handoff, (18,))
                    state = unpack_pipeline_handoff(handoff, (17,))
            torch.testing.assert_close(state.logits, expected, atol=0, rtol=0)
            self.assertEqual([manager.layer_count for manager in managers], [1, 1])
        finally:
            for executor in local_executors:
                executor.close()
            for manager in managers:
                manager.close()

    @staticmethod
    def _wait_for_abort(coordinator):
        try:
            coordinator.submit(rank=1, step=1, microbatch=0,
                               shape=(1, 2, 16), timeout_seconds=1)
        except RuntimeError as error:
            return str(error.__cause__)


if __name__ == "__main__":
    unittest.main()
