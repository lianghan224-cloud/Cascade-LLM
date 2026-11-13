"""Qwen3 Dense metadata stays separate from quantization and Llama geometry."""

import unittest

from layer_streaming import ExecutionPolicy, Qwen3ModelAdapter, adapter_for_config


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
