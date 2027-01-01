"""No model or oversized allocation. Exercise the actual planner and constructor arguments."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import torch
from layer_streaming.adapter import ModelGeometry
from layer_streaming.attention.paged import ReferencePagedExactBackend
from layer_streaming.attention.paged.workspace import PagedWorkspaceEstimate, PagedWorkspaceShape
from layer_streaming.kv.active_runtime import ActiveTierRuntimeMixin
from layer_streaming.kv_policy import KVPolicy, kv_page_pool_bytes
from layer_streaming.memory import MemoryPlanner


def planner(**args):
    geometry = ModelGeometry("unit", "llama", 16, 64, 1, 2, 1, 8, 257, 1 << 56)
    plan = SimpleNamespace(slot_bytes=1024, host_arena_bytes=2048, resident_bytes=0,
                           vocab=SimpleNamespace(chunk_rows=16, stream_embedding=False))
    options = dict(max_context=33, max_prefill_tokens=4, cuda_safety_margin_bytes=0)
    return MemoryPlanner(plan, geometry, **dict(options, **args))


class ExactPageBudget(unittest.TestCase):
    def test_neighbors_keep_the_last_partial_page(self):
        for boundary in (16, 32, 1 << 54):
            for delta in (-1, 0, 1):
                n = boundary + delta
                expected = boundary // 16 + (delta > 0)
                with self.subTest(at=boundary, delta=delta, kind="plan"):
                    estimate = planner(max_context=n).estimate()
                    self.assertEqual(estimate.kv_page_count, expected)
                    self.assertEqual(estimate.kv_cache_bytes, expected * 2 * 16 * 8 * 2)
                with self.subTest(at=boundary, delta=delta, kind="watermark"):
                    high = ActiveTierRuntimeMixin._tier_watermark_pages
                    self.assertEqual(high(n, 16, expected+3, True), expected)
                    self.assertEqual(high(n, 16, expected+3, False), n//16)

    def test_constructor_size_before_allocation(self):
        from layer_streaming.llama31 import Llama31DecodeExecutor
        from transformers import LlamaConfig
        config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1)
        class Seen(Exception):
            pass
        for n in (16, 17, 1 << 54, (1 << 54) + 1):
            with self.subTest(n=n), patch("layer_streaming.llama31.PagedKVRuntime", side_effect=Seen) as pool:
                with self.assertRaises(Seen):
                    Llama31DecodeExecutor(config, SimpleNamespace(device='cpu'), max_cache_length=n)
                self.assertEqual(pool.call_args.kwargs["page_count"], (n+15)//16)

    def test_byte_and_shape_inputs_cannot_truncate(self):
        for value in (True, 1.5, "1", torch.tensor(1)):
            for field in ("batch_size", "max_context", "max_prefill_tokens", "kv_block_size", "logits_tokens",
                          "temporary_workspace_bytes", "cuda_safety_margin_bytes", "embedding_staging_rows", "top_k"):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    planner(**{field:value})
            with self.subTest(field="pool", value=value), self.assertRaises(ValueError):
                kv_page_pool_bytes(layer_count=1, page_count=value, num_key_value_heads=1, page_size=16, head_dim=8)
            with self.subTest(field="policy", value=value), self.assertRaises(ValueError):
                KVPolicy(storage="gpu_cpu", gpu_hot_budget_bytes=value, cpu_budget_bytes=512)
            with self.subTest(field="workspace", value=value), self.assertRaises(ValueError):
                PagedWorkspaceShape(1, 16, 2, 1, 8, 16, "bf16", value).validate()

    def test_signed_and_provider_budget(self):
        for field in ("temporary_workspace_bytes", "cuda_safety_margin_bytes", "logits_tokens"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                planner(return_full_logits=True, **{field:-1}).estimate()
        for value in (-1, 0.5, "1", True):
            with self.subTest(provider=value), self.assertRaises(ValueError):
                class Fake(ReferencePagedExactBackend):
                    def estimate_workspace_shape(self, shape):
                        return PagedWorkspaceEstimate(value, "test", False, False, False)
                planner(kv_prefill_provider=Fake()).estimate()
        base = planner().estimate()
        extra = planner(temporary_workspace_bytes=7, cuda_safety_margin_bytes=2).estimate()
        self.assertEqual(extra.estimated_gpu_peak_bytes - base.estimated_gpu_peak_bytes, 9)

    def test_recent_window_and_page_budget(self):
        from layer_streaming.kv import PagedKVRuntime
        for total, window in ((2, 16), (2, 17), (2, 1 << 1024), (1 << 54, (1 << 54) + 1)):
            policy = KVPolicy(accuracy="sparse", selection="rgkv", page_size=16,
                              attention_backend="reference_paged_exact",
                              page_budget=total, recent_window=window)
            with self.subTest(total=total, window=window), PagedKVRuntime(
                1, 1, 1, 8, 2, 16, device="cpu", policy=policy, allow_reference=True
            ) as kv:
                budget = kv.selection.budget
                pages, remaining = divmod(window, 16)
                recent = min(total, pages + bool(remaining))
                self.assertEqual(budget.recent_pages, recent)
                self.assertEqual(budget.resolve(2), (2, min(2, recent), 2-min(2, recent)))

    def test_rgkv_scorer_count(self):
        from layer_streaming.kv.selection import RGKVBudget, RGKVGPUScorer
        from layer_streaming.kv.selection.rgkv_index import RGKVIndex
        scorer = RGKVGPUScorer()
        page = RGKVIndex().build_page(0, torch.ones((2, 2, 3)), data_epoch=1)
        scorer.publish_summary((9, 0), page, capacity=2)
        for count in (True, "1", 1.5, torch.tensor(1)):
            with self.subTest(count=count), self.assertRaises(ValueError):
                scorer.select((9, 0), torch.ones((1, 4, 3)), RGKVBudget(1), candidate_count=count)
        actual = scorer.select((9, 0), torch.ones((1, 4, 3)), RGKVBudget(1), candidate_count=1)
        self.assertEqual(actual.selected_logical_pages.tolist(), [0])

    def test_rgkv_integer_budget(self):
        from layer_streaming.kv.selection import RGKVBudget
        for bad in (True, "1", 1.5, torch.tensor(1)):
            with self.subTest(total=bad), self.assertRaises(ValueError):
                RGKVBudget(bad)
            with self.subTest(recent=bad), self.assertRaises(ValueError):
                RGKVBudget(2, bad)
            with self.subTest(candidate_count=bad), self.assertRaises(ValueError):
                RGKVBudget(2).resolve(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
