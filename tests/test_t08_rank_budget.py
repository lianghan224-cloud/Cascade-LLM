"""Offline, shape-derived T08 budgets. No CUDA discovery, weights or timing."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from layer_streaming import ExecutionPolicy, LlamaModelAdapter, PlacementMode
from layer_streaming.dense_fusion import NAMES
from layer_streaming.parallel_topology import (plan_pipeline_ranks, slice_pipeline_execution_plan,
                                                validate_pipeline_ranks)
from layer_streaming.pipeline_rank import plan_pipeline_rank

GIB = 1 << 30
MODELS = {
    "llama8": ("llama", 32, 4096, 14336, 32, 128256),
    "qwen8": ("qwen3", 36, 4096, 12288, 32, 151936),
    "llama70": ("llama", 80, 8192, 28672, 64, 128256),
}


def geometry(name):
    model, layers, hidden, intermediate, heads, vocab = MODELS[name]
    return dict(model_type=model, num_hidden_layers=layers, hidden_size=hidden,
                intermediate_size=intermediate, num_attention_heads=heads, num_key_value_heads=8,
                head_dim=128, vocab_size=vocab, torch_dtype="bfloat16", tie_word_embeddings=False,
                max_position_embeddings=131072, rope_theta=500000.0, rms_norm_eps=1e-5,
                attention_bias=False, hidden_act="silu")


def options():
    return dict(device="cuda:0", slots=2, page_count=128, page_size=16,
                max_active=9, max_batch_size=7, max_work_item_tokens=192, prefill_chunk_tokens=64,
                max_context_tokens=512, top_k=10, requestwise_linear=False,
                dense_compute_mode="packed_live_rows", attention_mode="bucketed_sdpa", fusions=NAMES,
                gpu_weight_budget_bytes=36 * GIB, pinned_budget_bytes=8 * GIB, host_budget_bytes=200 * GIB,
                gpu_free_bytes=48_000_000_000, workspace_mib=256, safety_margin_bytes=2*GIB,
                max_inflight=3, communication_bytes=128 << 20, validate_headers=False)


class RankBudget(unittest.TestCase):
    def test_global_resident_prefix_is_not_replicated(self):
        with TemporaryDirectory() as directory, patch("torch.cuda.is_available", side_effect=AssertionError), \
                patch("torch.cuda.get_device_capability", side_effect=AssertionError), \
                patch("torch.cuda.current_device", side_effect=AssertionError):
            root = Path(directory)
            for name in MODELS:
                cfg = geometry(name)
                (root / "config.json").write_text(json.dumps(cfg))
                cut = cfg["num_hidden_layers"]//2
                layout = (("cuda:7", cut), ("cuda:1", cut))
                prefix = 16 if name == "llama70" else 0
                opts = dict(options(), resident_prefix_layers=prefix)
                ranks = [plan_pipeline_rank(root, layout, i, **opts) for i in range(len(layout))]
                for i, item in enumerate(ranks):
                    self.assertTrue(item.backend_plan.plan_only)
                    self.assertEqual(item.capability.execution.attention_mode, "bucketed_sdpa")
                    self.assertEqual(item.budget.gpu_attention_workspace_bytes, sum(item.phase_workspace_bounds))
                    self.assertEqual(item.budget.gpu_total_bytes,
                        sum(getattr(item.budget, key) for key in (
                            "gpu_weight_bytes", "gpu_kv_bytes", "gpu_activation_bytes", "gpu_inflight_bytes",
                            "gpu_communication_bytes", "gpu_safety_margin_bytes", "gpu_attention_workspace_bytes")))
                    self.assertEqual(item.budget.host_total_bytes, item.budget.host_pageable_bytes
                        + item.budget.host_pinned_bytes + item.budget.host_load_temp_bytes)
                    self.assertGreater(item.budget.gpu_inflight_bytes, 0)
                    self.assertEqual(item.budget.prefetch_depth, 2)
                    self.assertEqual(plan_pipeline_rank(root, layout, i, **dict(opts,
                        prefetch_depth=0)).budget, replace(item.budget, prefetch_depth=0))
                self.assertEqual(tuple(n for item in ranks for n in item.budget.resident_layer_ids),
                                 tuple(range(prefix)))
                if name == "llama70":
                    payload = [r.budget.streamed_matrix_bytes_per_pass for r in ranks]
                    self.assertEqual([n/GIB for n in payload], [38.25, 63.75])
                    self.assertEqual(sum(payload)/GIB, 102)
                    self.assertEqual(sum(payload)*2/GIB, 204)
                    for i, item in enumerate(ranks):
                        for field, value in (("gpu_free_bytes", item.budget.gpu_total_bytes),
                                             ("pinned_budget_bytes", item.budget.host_pinned_bytes),
                                             ("host_budget_bytes", item.budget.host_total_bytes),
                                             ("gpu_weight_budget_bytes", item.budget.gpu_weight_bytes)):
                            with self.assertRaises(ValueError):
                                plan_pipeline_rank(root, layout, i, **dict(opts, **{field: value - 1}))

    def test_odd_topology_and_tied_physical_replicas(self):
        cfg = dict(geometry("llama8"), num_hidden_layers=17, tie_word_embeddings=True)
        plan = LlamaModelAdapter().build_execution_plan(cfg, ExecutionPolicy(
            lm_head_mode=PlacementMode.RESIDENT, embedding_mode=PlacementMode.STREAMED))
        for n in (1, 2, 3, 4, 8):
            ranks = plan_pipeline_ranks(plan, reversed(range(n)))
            self.assertEqual(validate_pipeline_ranks(plan, ranks), ranks)
            parts = tuple(slice_pipeline_execution_plan(plan, rank) for rank in ranks)
            self.assertEqual(tuple(layer for r in ranks for layer in r.kv_layer_ids), tuple(range(17)))
            self.assertEqual(sum("model.embed_tokens.weight" in p.weights for p in parts), min(n, 2))
            self.assertEqual(sum("lm_head.weight" in p.weights for p in parts), 1)
            self.assertEqual(sum(t.weight_name == "model.embed_tokens.weight"
                                 for p in parts for t in p.resident), 1)
        for wrong in ((0,17), (1,17), (2,14), (2.5,14.5), (True,16)):
            with self.assertRaises(ValueError):
                plan_pipeline_ranks(plan, range(2), wrong)
        with self.assertRaises(ValueError):
            plan_pipeline_ranks(plan, ("cuda:4", "cuda:4"))
        ranks = plan_pipeline_ranks(plan, range(3), (2,12,3))
        for broken in (replace(ranks[1], layer_start=1), replace(ranks[1], layer_stop=13),
                       replace(ranks[1], rank=0), replace(ranks[1], weight_names=ranks[2].weight_names)):
            with self.assertRaises(ValueError):
                validate_pipeline_ranks(plan, (ranks[0], broken, ranks[2]))
