import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from layer_streaming import ExecutionPolicy, adapter_for_config
from layer_streaming.model_config import load_local_model_config
from layer_streaming.parallel_topology import (
    load_rank_weight_tensors, plan_pipeline_ranks,
)
from layer_streaming.moe import (
    ExpertDispatcher, ExpertWeights, MoEFFN, NaiveExpertBackend, Router,
)
import torch.nn.functional as F
from layer_streaming.moe.adapters import Qwen3MoeModelAdapter


def tiny_qwen3_moe(**changes):
    values = dict(
        model_type="qwen3_moe", hidden_size=32, intermediate_size=64,
        moe_intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=16, num_experts_per_tok=8, norm_topk_prob=True,
        decoder_sparse_step=1, mlp_only_layers=[],
        vocab_size=97, max_position_embeddings=64,
        attention_bias=False, rope_scaling=None, torch_dtype="bfloat16",
    )
    values.update(changes)
    return values


class Qwen3MoeAdapterTest(unittest.TestCase):
    def test_top8_plan_and_separate_expert_fixture(self):
        config = tiny_qwen3_moe()
        adapter = adapter_for_config(config)
        self.assertIsInstance(adapter, Qwen3MoeModelAdapter)
        plan = adapter.build_moe_plan(config, ExecutionPolicy(vocab_chunk_bytes=4096))
        self.assertEqual(plan.execution_plan.geometry.head_dim, 16)
        self.assertEqual(plan.moe_config.experts_per_token, 8)
        self.assertEqual(len(plan.weight_objects.iter_experts()), 32)
        self.assertEqual(plan.execution_plan.weights[
            "model.layers.0.self_attn.q_proj.weight"
        ].logical_shape, (64, 32))
        self.assertEqual(plan.execution_plan.weights[
            "model.layers.0.self_attn.q_norm.weight"
        ].logical_shape, (16,))
        tensors = {
            spec.name: torch.zeros(spec.storage_shape, dtype=torch.bfloat16)
            for spec in plan.execution_plan.weights.values()
            if spec.alias_of is None
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(load_local_model_config(root).model_type, "qwen3_moe")
            path = root / "model.safetensors"
            save_file(tensors, str(path))
            self.assertTrue(adapter.validate_checkpoint(root, config).ok)
            ranks = plan_pipeline_ranks(plan.execution_plan, ("cpu:0", "cpu:1"))
            loaded = [load_rank_weight_tensors(root, plan.execution_plan, rank)
                      for rank in ranks]
            self.assertEqual(set(loaded[0]) | set(loaded[1]), set(tensors))
            self.assertFalse(set(loaded[0]) & set(loaded[1]))
            self.assertTrue(any(".experts.15." in name for name in loaded[1]))
            tensors["model.layers.0.mlp.experts.gate_up_proj"] = torch.zeros(
                16, 32, 32, dtype=torch.bfloat16,
            )
            save_file(tensors, str(path))
            self.assertFalse(adapter.validate_checkpoint(root, config).ok)

    def test_top8_router_matches_direct_cpu(self):
        config = tiny_qwen3_moe()
        moe = Qwen3MoeModelAdapter().build_moe_config(config)
        torch.manual_seed(41)
        hidden = torch.randn(5, 32)
        weight = torch.randn(16, 32)
        routed = Router(moe, weight)(hidden)
        expected = torch.softmax(hidden @ weight.t(), dim=-1).topk(8, dim=-1)
        torch.testing.assert_close(routed.expert_weights,
                                   expected.values / expected.values.sum(-1, keepdim=True))
        self.assertTrue(torch.equal(routed.expert_ids, expected.indices))

    def test_top8_bucketed_expert_output_matches_direct_cpu(self):
        config = tiny_qwen3_moe()
        moe = Qwen3MoeModelAdapter().build_moe_config(config)
        torch.manual_seed(43)
        hidden = torch.randn(3, 32)
        gate = torch.randn(16, 32) / 8
        weights = {
            expert: ExpertWeights(
                torch.randn(16, 32) / 8,
                torch.randn(16, 32) / 8,
                torch.randn(32, 16) / 8,
            )
            for expert in range(16)
        }
        runtime = MoEFFN(
            Router(moe, gate), ExpertDispatcher(16), NaiveExpertBackend(), weights,
        )
        actual, routed, _ = runtime(hidden)
        expected = torch.zeros_like(hidden)
        for token in range(hidden.shape[0]):
            for slot in range(8):
                expert = weights[int(routed.expert_ids[token, slot])]
                value = F.silu(F.linear(hidden[token], expert.gate))
                value *= F.linear(hidden[token], expert.up)
                value = F.linear(value, expert.down)
                expected[token] += value * routed.expert_weights[token, slot]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_unsupported_sparse_mix_is_rejected(self):
        adapter = Qwen3MoeModelAdapter()
        for change, message in (
            ({"decoder_sparse_step": 2}, "decoder_sparse_step"),
            ({"mlp_only_layers": [0]}, "mlp_only_layers"),
            ({"shared_expert_intermediate_size": 16}, "shared expert"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                adapter.build_geometry(tiny_qwen3_moe(**change))


if __name__ == "__main__":
    unittest.main()
