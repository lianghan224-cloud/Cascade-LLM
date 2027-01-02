"""Public batch work items call the OLMoE engine and exact Expert scheduler."""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import OlmoeForCausalLM

from layer_streaming import ExecutionPolicy, run_batch_work_item
from layer_streaming.kv import FixedBatchKVCache, PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.moe import ExpertCache, ExpertKey, ExpertResidencyManager
from layer_streaming.moe.cache import UnifiedResidentWeightBudget
from layer_streaming.moe.hf_runtime import StreamingOlmoeSparseMoeBlock
from layer_streaming.moe.olmoe_engine import (
    OlmoeAttentionExecutor, OlmoeStreamingEngine, plan_olmoe_streaming,
)
from layer_streaming.moe.runtime import ExpertScheduler
from tests.test_moe_adapter import tiny_olmoe_config


class FakeEvent:
    def __init__(self, **_):
        pass

    def record(self, _stream):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


class FakeStream:
    def wait_event(self, _event):
        pass

    def synchronize(self):
        pass


class CPUExpertTransfer:
    """CPU slot with the real ExpertScheduler and residency transactions."""

    def __init__(self, plan, weights, unit_bytes, stream):
        self.plan = plan
        self.weights = weights
        self.compute_stream = stream
        self.residency = ExpertResidencyManager()
        for key in (ExpertKey(layer, expert)
                    for layer in range(plan.geometry.num_hidden_layers)
                    for expert in range(4)):
            self.residency.register(key)
        self.cache = ExpertCache(self.residency, UnifiedResidentWeightBudget(0, 0))
        self.temporary_cache = ExpertCache(
            self.residency, UnifiedResidentWeightBudget(unit_bytes, 0),
        )
        self.temporary_arena = SimpleNamespace(free=lambda _key: None)
        self.arena = SimpleNamespace(free=lambda _key: None)
        self._tickets = {}
        self._compute_timing_pairs = []
        self.profile = False
        self.loads = []
        self.closed = False

    def submit(self, key, unit):
        entry = self.temporary_cache.reserve(key, unit.transfer_bytes)
        self.residency.mark_inflight(key)
        ticket = SimpleNamespace(key=key, unit=unit, temporary=True,
                                 ready_event=FakeEvent(), cache_entry=entry)
        self._tickets[key] = ticket
        self.loads.append(key)
        return ticket

    def activate(self, ticket):
        self.residency.mark_ready(ticket.key, ready_event=ticket.ready_event)
        self.temporary_cache.mark_ready(ticket.key, ready_event=ticket.ready_event)
        self._tickets.pop(ticket.key)
        return self.weight_views(ticket.key, ticket.unit)

    def weight_views(self, _key, unit, temporary=False):
        return {item.weight_name: self.weights[item.weight_name]
                for item in unit.tensors}

    def evict(self, key):
        self.temporary_cache.remove(key)

    def close(self):
        assert not self._tickets and not self.temporary_cache.entries
        assert self.residency.quiescent()
        self.closed = True


class OlmoePublicBatchTest(unittest.TestCase):
    def test_b1_b4_fixed_and_ragged_use_engine_and_release_slots(self):
        torch.manual_seed(619)
        config = tiny_olmoe_config()
        reference = OlmoeForCausalLM(config).to(torch.bfloat16).eval()
        with torch.no_grad():
            reference.lm_head.weight.copy_(torch.randn_like(reference.lm_head.weight) / 4)

        class Resident(dict):
            device = torch.device("cpu")

        weights = Resident(reference.state_dict())
        sidecar, plan, _ = plan_olmoe_streaming(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
            max_batch_tokens=8, max_context_tokens=16,
            expert_cache_bytes=0, gpu_budget_bytes=1 << 30,
            pinned_budget_bytes=1 << 30,
        )
        stream = FakeStream()
        active = [stream]

        @contextmanager
        def use_stream(selected):
            previous = active[0]
            active[0] = selected
            try:
                yield
            finally:
                active[0] = previous

        class CPUAttentionRuntime:
            device = torch.device("cpu")

            def run_units(self, executor, state, units):
                for unit in units:
                    state = executor(unit, weights, state)
                return state

        for prompts in (((2,),), ((2,),) * 4,
                        ((2, 3), (2,), (2, 3, 4), (2, 3))):
            with self.subTest(lengths=tuple(map(len, prompts))):
                ragged = len(set(map(len, prompts))) > 1
                with PagedKVRuntime(
                    layer_count=config.num_hidden_layers,
                    num_query_heads=config.num_attention_heads,
                    num_kv_heads=config.num_key_value_heads,
                    head_dim=config.hidden_size // config.num_attention_heads,
                    page_count=len(prompts) * config.num_hidden_layers,
                    page_size=16, dtype=torch.bfloat16, device="cpu",
                    allow_reference=True,
                ) as manager:
                    states = [manager.create_request(16, request_id=index + 1)
                              for index in range(len(prompts))]
                    cache = (RaggedBatchKVCache.legacy(manager, states) if ragged else
                             FixedBatchKVCache(manager, states))
                    transfer = CPUExpertTransfer(
                        sidecar.execution_plan, weights,
                        max(unit.transfer_bytes for unit in sidecar.execution_plan.units
                            if unit.operation == "expert"), stream,
                    )
                    scheduler = ExpertScheduler(
                        transfer,
                        lambda key: sidecar.expert_unit(key.layer_id, key.expert_id),
                    )
                    with (patch.object(torch.cuda, "current_stream", return_value=stream),
                          patch.object(torch.cuda, "stream", side_effect=use_stream),
                          patch.object(torch.cuda, "Event", side_effect=FakeEvent),
                          patch("layer_streaming.moe.hf_runtime.SelectedExpertHostBridge",
                                return_value=SimpleNamespace(
                                    copy=lambda ids: tuple(ids.reshape(-1).tolist())))):
                        blocks = tuple(StreamingOlmoeSparseMoeBlock(
                            SimpleNamespace(weight=weights[sidecar.router_names_by_layer[layer]]),
                            sidecar.moe_config, layer, scheduler,
                            max_iteration_tokens=8,
                        ) for layer in range(config.num_hidden_layers))
                        with OlmoeAttentionExecutor(config, weights, kv_cache=cache,
                                                    top_k=3) as executor, torch.inference_mode():
                            engine = object.__new__(OlmoeStreamingEngine)
                            engine.closed = False
                            engine.device = torch.device("cpu")
                            engine.executor = executor
                            engine.runtime = CPUAttentionRuntime()
                            engine.resident = weights
                            engine.blocks = blocks
                            engine.attention_units = tuple(
                                tuple(unit for unit in plan.units if unit.layer_id == layer)
                                for layer in range(config.num_hidden_layers)
                            )
                            engine.expert_transfer = transfer
                            engine.stack = ExitStack()
                            try:
                                outputs = run_batch_work_item(
                                    executor, engine, tuple(range(1, len(prompts) + 1)),
                                    prompts,
                                    tuple(tuple(range(len(prompt))) for prompt in prompts),
                                )
                                self.assertEqual(len(outputs), len(prompts))
                                for request_id, prompt in enumerate(prompts, start=1):
                                    expected = reference(torch.tensor([prompt])).logits[0, -1].float()
                                    expected_values, expected_ids = expected.topk(3)
                                    values, indices = outputs[request_id]
                                    torch.testing.assert_close(values.float(), expected_values,
                                                               rtol=3e-2, atol=3e-2)
                                    self.assertEqual(indices.tolist(), expected_ids.tolist())
                                selected = sum(block.metrics.selected_experts_per_step[0]
                                               for block in blocks)
                                self.assertEqual(len(transfer.loads), selected)
                                self.assertEqual(len(set(transfer.loads)), selected)
                                self.assertEqual(transfer.temporary_cache.used_bytes, 0)
                                self.assertEqual(transfer._tickets, {})
                                self.assertTrue(transfer.residency.quiescent())
                            finally:
                                engine.close()
                                engine.close()
                            self.assertTrue(transfer.closed)
                    cache.close()
                    self.assertEqual(manager.page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
