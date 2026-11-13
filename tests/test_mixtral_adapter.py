import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock

from layer_streaming import ExecutionPolicy, adapter_for_config
from layer_streaming.moe.adapters import MixtralModelAdapter
from layer_streaming.parallel_topology import plan_pipeline_ranks
from layer_streaming.moe import (
    ExpertDispatcher, ExpertWeights, MoEFFN, NaiveExpertBackend, Router,
)
from dataclasses import replace


def tiny_mixtral(**changes):
    values = dict(
        vocab_size=97, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=8, num_experts_per_tok=2,
        max_position_embeddings=64, attention_bias=False,
        tie_word_embeddings=False, torch_dtype="bfloat16",
    )
    values.update(changes)
    return MixtralConfig(**values)


class MixtralAdapterTest(unittest.TestCase):
    def test_top2_plan_and_checkpoint_fixture(self):
        config = tiny_mixtral()
        adapter = adapter_for_config(config)
        self.assertIsInstance(adapter, MixtralModelAdapter)
        sidecar = adapter.build_moe_plan(config, ExecutionPolicy(vocab_chunk_bytes=4096))
        self.assertEqual(sidecar.moe_config.experts_per_token, 2)
        self.assertTrue(sidecar.moe_config.normalize_topk)
        self.assertEqual(sidecar.moe_config.expert_weight_layout, "w1_w3_w2")
        self.assertEqual(len(sidecar.weight_objects.iter_experts()), 16)
        self.assertEqual(sidecar.q_norm_names_by_layer, {})
        self.assertEqual(sidecar.router_names_by_layer[0],
                         "model.layers.0.block_sparse_moe.gate.weight")
        first = sidecar.expert_unit(0, 0)
        self.assertEqual(tuple(t.weight_name for t in first.tensors), (
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            "model.layers.0.block_sparse_moe.experts.0.w3.weight",
            "model.layers.0.block_sparse_moe.experts.0.w2.weight",
        ))
        tensors = {
            spec.name: torch.zeros(spec.storage_shape, dtype=torch.bfloat16)
            for spec in sidecar.execution_plan.weights.values()
            if spec.alias_of is None
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(tensors, str(path))
            self.assertTrue(adapter.validate_checkpoint(directory, config).ok)
            key = "model.layers.0.block_sparse_moe.experts.0.w1.weight"
            tensors[key] = torch.zeros(1, 1, dtype=torch.bfloat16)
            save_file(tensors, str(path))
            self.assertFalse(adapter.validate_checkpoint(directory, config).ok)

    def test_sliding_attention_rejected_before_plan(self):
        with self.assertRaisesRegex(ValueError, "sliding_window"):
            MixtralModelAdapter().build_geometry(tiny_mixtral(sliding_window=32))

    def test_top2_routing_and_expert_output_match_hf_cpu(self):
        torch.manual_seed(31)
        config = tiny_mixtral(num_hidden_layers=1)
        reference = MixtralSparseMoeBlock(config).float()
        hidden = torch.randn(2, 3, config.hidden_size)
        expected, logits = reference(hidden)
        moe = replace(MixtralModelAdapter().build_moe_config(config),
                      router_dtype="float32")
        weights = {
            index: ExpertWeights(expert.w1.weight, expert.w3.weight, expert.w2.weight)
            for index, expert in enumerate(reference.experts)
        }
        runtime = MoEFFN(
            Router(moe, reference.gate.weight),
            ExpertDispatcher(moe.num_experts), NaiveExpertBackend(), weights,
        )
        actual, routing, _ = runtime(hidden)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(routing.router_logits.reshape(logits.shape), logits)

    def test_two_pipeline_rank_experts_match_serial_hf_cpu(self):
        torch.manual_seed(37)
        config = tiny_mixtral(num_hidden_layers=2)
        adapter = MixtralModelAdapter()
        sidecar = adapter.build_moe_plan(config, ExecutionPolicy(vocab_chunk_bytes=4096))
        ranks = plan_pipeline_ranks(sidecar.execution_plan, ("cpu:0", "cpu:1"))
        references = [MixtralSparseMoeBlock(config).float() for _ in ranks]
        hidden = torch.randn(1, 2, config.hidden_size)
        expected = hidden
        for reference in references:
            expected = reference(expected)[0]
        actual = hidden
        for rank, reference in zip(ranks, references):
            self.assertEqual(rank.kv_layer_ids, (rank.rank,))
            moe = replace(sidecar.moe_config, router_dtype="float32")
            weights = {
                index: ExpertWeights(expert.w1.weight, expert.w3.weight,
                                     expert.w2.weight)
                for index, expert in enumerate(reference.experts)
            }
            runtime = MoEFFN(
                Router(moe, reference.gate.weight),
                ExpertDispatcher(moe.num_experts), NaiveExpertBackend(), weights,
            )
            actual = runtime(actual)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
