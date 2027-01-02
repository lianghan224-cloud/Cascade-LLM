"""Qwen3 Dense metadata stays separate from quantization and Llama geometry."""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from layer_streaming import (
    ExecutionPolicy, Qwen3DecodeExecutor, Qwen3ModelAdapter,
    adapter_for_config,
)
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.llama31 import MATRIX_ORDER
from layer_streaming.model_config import (
    load_local_model_config, require_dense_executor,
)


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
    def test_dense_entry_rejects_moe_metadata_before_execution(self):
        for model_type in ("llama", "qwen3"):
            require_dense_executor(SimpleNamespace(model_type=model_type))
        for model_type in ("olmoe", "mixtral", "qwen3_moe"):
            with self.assertRaisesRegex(ValueError, "Dense executor"):
                require_dense_executor(SimpleNamespace(model_type=model_type))

    def test_local_config_loader_keeps_qwen3_head_dim_and_llama_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(tiny_config()), encoding="utf-8")
            config = load_local_model_config(directory)
            self.assertEqual(config.model_type, "qwen3")
            self.assertEqual(config.head_dim, 6)
            self.assertIsNone(config.rope_scaling)
            self.assertEqual(Qwen3ModelAdapter().build_geometry(config).head_dim, 6)
            path.write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
            self.assertEqual(load_local_model_config(directory).model_type, "llama")

    def test_local_config_rejects_invalid_qwen_heads_before_defaulting(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for family in ("qwen3", "qwen3_moe"):
                for invalid_heads in (0, False, 2.75):
                    for explicit_dim in (True, False):
                        config = tiny_config(model_type=family, num_attention_heads=invalid_heads)
                        if not explicit_dim:
                            del config["head_dim"]
                        path.write_text(json.dumps(config), encoding="utf-8")
                        with self.subTest(family=family, heads=invalid_heads, explicit=explicit_dim):
                            with self.assertRaisesRegex(ValueError, "num_attention_heads must be"):
                                load_local_model_config(directory)

    def test_local_config_defaults_only_an_absent_qwen_head_dim(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for family in ("qwen3", "qwen3_moe"):
                config = tiny_config(model_type=family, hidden_size=32, head_dim=16)
                path.write_text(json.dumps(config), encoding="utf-8")
                self.assertEqual(load_local_model_config(directory).head_dim, 16)
                del config["head_dim"]
                path.write_text(json.dumps(config), encoding="utf-8")
                self.assertEqual(load_local_model_config(directory).head_dim, 128 if family == "qwen3" else 8)
                config["head_dim"] = None
                path.write_text(json.dumps(config), encoding="utf-8")
                self.assertIsNone(load_local_model_config(directory).head_dim)

    def test_qwen_dense_absent_and_explicit_null_differ(self):
        from layer_streaming.model_registry import resolve_model
        config = tiny_config(num_attention_heads=64)
        del config["head_dim"], config["num_key_value_heads"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for change, kv in (({}, 32), ({"num_key_value_heads": None}, 64)):
                fields = dict(config, **change)
                path.write_text(json.dumps(fields), encoding="utf-8")
                loaded = load_local_model_config(directory)
                self.assertEqual((loaded.head_dim, loaded.num_key_value_heads), (128, kv))
                for obj in (fields, loaded):
                    g = Qwen3ModelAdapter().build_geometry(obj)
                    heads = resolve_model(obj).layers[0].heads
                    self.assertEqual((g.head_dim, g.num_key_value_heads), (128, kv))
                    self.assertEqual((heads.head_dim, heads.key_value_heads), (128, kv))
        with self.assertRaisesRegex(ValueError, "head_dim"):
            Qwen3ModelAdapter().build_geometry(dict(config, head_dim=None))
        with self.assertRaisesRegex(ValueError, "divisible"):
            Qwen3ModelAdapter().build_geometry(dict(config, num_attention_heads=4))

    def test_tiny_qwen3_layer_matches_direct_cpu_equations(self):
        class Resident(dict):
            device = torch.device("cpu")

        torch.manual_seed(29)
        config = SimpleNamespace(**tiny_config(num_hidden_layers=1), rope_scaling=None,
                                 hidden_act="silu")
        weights = Resident()
        weights["model.embed_tokens.weight"] = torch.randn(32, 12).bfloat16() / 4
        weights["model.norm.weight"] = torch.ones(12, dtype=torch.bfloat16)
        weights["lm_head.weight"] = torch.randn(32, 12).bfloat16() / 4
        prefix = "model.layers.0"
        for name, shape in (
            ("self_attn.q_proj", (24, 12)),
            ("self_attn.k_proj", (12, 12)),
            ("self_attn.v_proj", (12, 12)),
            ("self_attn.o_proj", (12, 24)),
            ("mlp.gate_proj", (24, 12)),
            ("mlp.up_proj", (24, 12)),
            ("mlp.down_proj", (12, 24)),
        ):
            weights[f"{prefix}.{name}.weight"] = torch.randn(shape).bfloat16() / 4
        for name, size in (
            ("input_layernorm", 12), ("post_attention_layernorm", 12),
            ("self_attn.q_norm", 6), ("self_attn.k_norm", 6),
        ):
            weights[f"{prefix}.{name}.weight"] = torch.ones(size, dtype=torch.bfloat16)

        def norm(value, weight):
            return (value.float() * torch.rsqrt(
                value.float().square().mean(-1, keepdim=True) + 1e-6
            )).to(value.dtype) * weight

        executor = Qwen3DecodeExecutor(
            config, weights, max_cache_length=16, allow_kv_reference=True,
            top_k=3, return_full_logits=True,
        )
        input_ids = torch.tensor([[1, 2, 3]])
        try:
            with torch.inference_mode():
                state = executor.begin(input_ids)
                for operation in MATRIX_ORDER:
                    key = executor._matrix_key(0, operation)
                    state = executor(
                        SimpleNamespace(layer_index=0, operation=operation),
                        {key: weights[key]}, state,
                    )
                actual = executor.finish(state).logits

                hidden = F.embedding(input_ids, weights["model.embed_tokens.weight"])
                normalized = norm(hidden, weights[f"{prefix}.input_layernorm.weight"])
                q = F.linear(normalized, weights[f"{prefix}.self_attn.q_proj.weight"]).view(1, 3, 4, 6)
                k = F.linear(normalized, weights[f"{prefix}.self_attn.k_proj.weight"]).view(1, 3, 2, 6)
                v = F.linear(normalized, weights[f"{prefix}.self_attn.v_proj.weight"]).view(1, 3, 2, 6)
                q = norm(q, weights[f"{prefix}.self_attn.q_norm.weight"]).transpose(1, 2)
                k = norm(k, weights[f"{prefix}.self_attn.k_norm.weight"]).transpose(1, 2)
                v = v.transpose(1, 2)
                positions = torch.arange(3).unsqueeze(0)
                cos, sin = executor.rotary(v, positions)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                attention = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(2, dim=1),
                    v.repeat_interleave(2, dim=1), is_causal=True,
                )
                attention = attention.transpose(1, 2).reshape(1, 3, 24)
                hidden = hidden + F.linear(attention, weights[f"{prefix}.self_attn.o_proj.weight"])
                normalized = norm(hidden, weights[f"{prefix}.post_attention_layernorm.weight"])
                gate = F.silu(F.linear(normalized, weights[f"{prefix}.mlp.gate_proj.weight"]))
                up = F.linear(normalized, weights[f"{prefix}.mlp.up_proj.weight"])
                hidden = hidden + F.linear(gate * up, weights[f"{prefix}.mlp.down_proj.weight"])
                expected = F.linear(norm(hidden, weights["model.norm.weight"]), weights["lm_head.weight"]).float()
            torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
            self.assertEqual(int(actual[0, -1].argmax()), int(expected[0, -1].argmax()))
        finally:
            executor.close()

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
