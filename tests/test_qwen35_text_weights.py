import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from safetensors.torch import save_file

from layer_streaming.qwen35_text_weights import (
    preflight_qwen35_text_checkpoint, qwen35_text_layer_weights,
    qwen35_text_weight_shapes,
)
from layer_streaming.qwen35_decoder_cpu import decoder_block_cpu
from tools.preflight_qwen35_text import main as preflight_main


def tiny_config():
    return {"model_type": "qwen3_5", "tie_word_embeddings": False,
            "text_config": {
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "hidden_size": 4, "intermediate_size": 8, "vocab_size": 16,
                "linear_num_key_heads": 1, "linear_key_head_dim": 2,
                "linear_num_value_heads": 2, "linear_value_head_dim": 2,
                "linear_conv_kernel_dim": 3,
                "num_attention_heads": 2, "num_key_value_heads": 1,
                "head_dim": 2, "dtype": "bfloat16",
            }}


class Qwen35TextWeightsTest(unittest.TestCase):
    def test_checkpoint_keys_feed_both_cpu_decoder_layers(self):
        torch.manual_seed(73)
        config = tiny_config()
        tensors = {name: torch.randn(shape) / 5
                   for name, shape in qwen35_text_weight_shapes(config).items()}
        hidden = torch.randn(1, 2, 4) / 5
        linear = qwen35_text_layer_weights(tensors, config, 0)
        self.assertEqual(tuple(linear["in_proj_qkv.weight"].shape), (8, 4))
        hidden, recurrent = decoder_block_cpu(
            hidden, linear, kind="linear_attention",
            attention_args=dict(
                key_heads=1, key_width=2, value_heads=2, value_width=2,
            ),
        )
        full = qwen35_text_layer_weights(tensors, config, 1)
        hidden, kv = decoder_block_cpu(
            hidden, full, kind="full_attention",
            attention_args=dict(query_heads=2, kv_heads=1, head_width=2),
            cos=torch.ones(1, 2, 2), sin=torch.zeros(1, 2, 2),
        )
        self.assertEqual(tuple(hidden.shape), (1, 2, 4))
        self.assertEqual(tuple(recurrent[0].shape), (1, 2, 8))
        self.assertEqual(tuple(kv[0].shape), (1, 1, 2, 2))
        self.assertTrue(torch.isfinite(hidden).all())
        bad = dict(tensors)
        del bad["model.language_model.layers.1.self_attn.q_proj.weight"]
        with self.assertRaisesRegex(ValueError, "q_proj.weight"):
            qwen35_text_layer_weights(bad, config, 1)

    def test_tiny_text_headers_and_bad_shape_dtype(self):
        config = tiny_config()
        shapes = qwen35_text_weight_shapes(config)
        self.assertEqual(shapes[
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        ], (8, 4))
        self.assertEqual(shapes[
            "model.language_model.layers.1.self_attn.q_proj.weight"
        ], (8, 4))
        tensors = {name: torch.zeros(shape, dtype=torch.bfloat16)
                   for name, shape in shapes.items()}
        tensors["model.language_model.layers.0.linear_attn.A_log"] = torch.zeros(2)
        with TemporaryDirectory() as directory:
            shard = Path(directory) / "model.safetensors"
            save_file(tensors, str(shard))
            result = preflight_qwen35_text_checkpoint(directory, config)
            self.assertEqual(result["tensor_count"], len(shapes))
            self.assertGreater(result["text_weight_bytes"], 0)
            (Path(directory) / "config.json").write_text(json.dumps(config), encoding="utf-8")
            output = Path(directory) / "result.json"
            with redirect_stdout(StringIO()):
                cli = preflight_main([
                    "--checkpoint", directory, "--output", str(output),
                ])
            self.assertTrue(cli["metadata_only"])
            self.assertEqual(json.loads(output.read_text())["tensor_count"], len(shapes))
            bad = "model.language_model.layers.1.self_attn.q_proj.weight"
            tensors[bad] = torch.zeros(7, 4, dtype=torch.bfloat16)
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "q_proj.weight shape"):
                preflight_qwen35_text_checkpoint(directory, config)
            tensors[bad] = torch.zeros(8, 4, dtype=torch.float32)
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "q_proj.weight dtype"):
                preflight_qwen35_text_checkpoint(directory, config)
            del tensors[bad]
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "missing .*q_proj.weight"):
                preflight_qwen35_text_checkpoint(directory, config)

    def test_unknown_model_and_bad_dimensions_rejected(self):
        config = tiny_config()
        with self.assertRaisesRegex(ValueError, "requires qwen3_5"):
            qwen35_text_weight_shapes(dict(config, model_type="unknown"))
        bad = tiny_config()
        bad["text_config"]["linear_key_head_dim"] = 0
        with self.assertRaisesRegex(ValueError, "linear_key_head_dim"):
            qwen35_text_weight_shapes(bad)

    def test_packed_moe_headers(self):
        config = tiny_config()
        config["model_type"] = "qwen3_5_moe"
        config["text_config"].update(num_experts=3, num_experts_per_tok=2,
                                     moe_intermediate_size=2,
                                     shared_expert_intermediate_size=3)
        del config["text_config"]["intermediate_size"]
        shapes = qwen35_text_weight_shapes(config)
        prefix = "model.language_model.layers.0.mlp."
        self.assertEqual(shapes[prefix + "experts.gate_up_proj"], (3, 4, 4))
        self.assertEqual(shapes[prefix + "experts.down_proj"], (3, 4, 2))
        self.assertEqual(shapes[prefix + "shared_expert_gate.weight"], (1, 4))
        self.assertNotIn(prefix + "gate_proj.weight", shapes)
        tensors = {name: torch.zeros(shape, dtype=torch.bfloat16)
                   for name, shape in shapes.items()}
        with TemporaryDirectory() as directory:
            shard = Path(directory) / "model.safetensors"
            save_file(tensors, str(shard))
            result = preflight_qwen35_text_checkpoint(directory, config)
            self.assertEqual(result["tensor_count"], len(shapes))
            (Path(directory) / "config.json").write_text(json.dumps(config))
            with redirect_stdout(StringIO()):
                cli = preflight_main(["--checkpoint", directory])
            self.assertEqual(cli["tensor_count"], len(shapes))
            self.assertTrue(cli["metadata_only"])
            tensors[prefix + "experts.down_proj"] = torch.zeros(3, 4, 3,
                                                                 dtype=torch.bfloat16)
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "experts.down_proj shape"):
                preflight_qwen35_text_checkpoint(directory, config)
        config["text_config"]["num_experts_per_tok"] = 4
        with self.assertRaisesRegex(ValueError, "top-k exceeds"):
            qwen35_text_weight_shapes(config)


if __name__ == "__main__":
    unittest.main()
