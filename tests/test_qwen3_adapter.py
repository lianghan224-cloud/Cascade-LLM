"""Qwen3 Dense metadata stays separate from quantization and Llama geometry."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming import (
    ExecutionPolicy, Qwen3DecodeExecutor, Qwen3ModelAdapter,
    adapter_for_config,
)
from layer_streaming.llama31 import Llama31DecodeExecutor


def tiny_config(**changes):
    config = {
        "model_type": "qwen3", "hidden_size": 12,
        "intermediate_size": 24, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 6, "vocab_size": 32,
        "max_position_embeddings": 64, "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0, "torch_dtype": "bfloat16",
    }
    config.update(changes)
    return config


class Qwen3AdapterTest(unittest.TestCase):
    def test_qk_norm_is_per_head_before_rotary(self):
        class Resident(dict):
            device = torch.device("cpu")

        config = SimpleNamespace(
            **tiny_config(), rope_scaling=None, hidden_act="silu"
        )
        resident = Resident({
            "model.layers.0.self_attn.q_norm.weight": torch.arange(1, 7).float(),
            "model.layers.0.self_attn.k_norm.weight": torch.arange(1, 7).float(),
        })
        executor = Qwen3DecodeExecutor(
            config, resident, max_cache_length=16, allow_kv_reference=True
        )
        try:
            self.assertEqual(executor.head_dim, 6)
            self.assertEqual(executor.kv_cache.runtime.head_dim, 6)
            query = torch.arange(1, 49).float().reshape(1, 2, 24)
            key = torch.arange(1, 25).float().reshape(1, 2, 12)
            state = SimpleNamespace(layer_values={"q": query, "k": key})
            captured = {}

            def capture(parent, layer, state):
                captured.update(state.layer_values)
                return None

            with patch.object(Llama31DecodeExecutor, "_attention_output", capture):
                executor._attention_output(0, state)
            for name, source, count in (("q", query, 4), ("k", key, 2)):
                heads = source.reshape(1, 2, count, 6)
                expected = heads * torch.rsqrt(heads.square().mean(-1, keepdim=True) + 1e-6)
                expected *= resident[f"model.layers.0.self_attn.{name}_norm.weight"]
                torch.testing.assert_close(captured[name], expected.reshape(source.shape))
        finally:
            executor.close()

    def test_independent_head_dim_and_qk_norm_shapes(self):
        config = tiny_config()
        adapter = adapter_for_config(config)
        self.assertIsInstance(adapter, Qwen3ModelAdapter)
        geometry = adapter.build_geometry(config)
        self.assertEqual(geometry.hidden_size, 12)
        self.assertEqual(geometry.num_attention_heads * geometry.head_dim, 24)
        policy = ExecutionPolicy.from_config(config)
        specs = {spec.key: spec for spec in adapter.enumerate_weights(config, policy=policy)}
        self.assertEqual(specs["model.layers.0.self_attn.q_proj.weight"].logical_shape, (24, 12))
        self.assertEqual(specs["model.layers.0.self_attn.k_proj.weight"].logical_shape, (12, 12))
        self.assertEqual(specs["model.layers.0.self_attn.o_proj.weight"].logical_shape, (12, 24))
        self.assertEqual(specs["model.layers.0.self_attn.q_norm.weight"].logical_shape, (6,))
        self.assertEqual(specs["model.layers.1.self_attn.k_norm.weight"].logical_shape, (6,))
        plan = adapter.build_execution_plan(config, policy)
        self.assertIn("model.layers.0.self_attn.q_norm.weight", plan.weights)
        self.assertEqual(adapter.build_transfer_units(geometry, policy), plan.units)

    def test_unsupported_attention_features_fail_in_metadata_preflight(self):
        adapter = Qwen3ModelAdapter()
        for change, message in (
            ({"attention_bias": True}, "bias"),
            ({"use_sliding_window": True}, "sliding"),
            ({"layer_types": ["sliding_attention"]}, "full attention"),
            ({"rope_scaling": {"factor": 2}}, "rope_scaling"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                adapter.build_geometry(tiny_config(**change))


if __name__ == "__main__":
    unittest.main()
