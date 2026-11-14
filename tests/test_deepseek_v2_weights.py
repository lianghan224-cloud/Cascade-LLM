import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from io import StringIO

import torch
from safetensors.torch import save_file

from layer_streaming.deepseek_v2_weights import (
    deepseek_v2_lite_layer_weights, deepseek_v2_lite_weight_shapes,
    preflight_deepseek_v2_lite_checkpoint,
)
from tools.preflight_deepseek_v2_lite import main as preflight_main


def tiny_config():
    return {
        "model_type": "deepseek_v2", "torch_dtype": "bfloat16",
        "hidden_size": 4, "intermediate_size": 8,
        "moe_intermediate_size": 3, "num_hidden_layers": 2,
        "num_attention_heads": 2, "vocab_size": 16,
        "kv_lora_rank": 2, "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2, "v_head_dim": 2,
        "n_routed_experts": 2, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "first_k_dense_replace": 1,
        "moe_layer_freq": 1, "tie_word_embeddings": False,
    }


class DeepSeekV2WeightsTest(unittest.TestCase):
    def test_checkpoint_layer_keys_separate_dense_and_moe(self):
        config = tiny_config()
        tensors = {name: torch.zeros(shape)
                   for name, shape in deepseek_v2_lite_weight_shapes(config).items()}
        dense = deepseek_v2_lite_layer_weights(tensors, config, 0)
        sparse = deepseek_v2_lite_layer_weights(tensors, config, 1)
        self.assertIn("mlp.gate_proj.weight", dense)
        self.assertNotIn("mlp.gate.weight", dense)
        self.assertIn("mlp.gate.weight", sparse)
        self.assertEqual(sparse["mlp.experts.1.up_proj.weight"].shape, (3, 4))
        bad = dict(tensors)
        del bad["model.layers.1.self_attn.kv_b_proj.weight"]
        with self.assertRaisesRegex(ValueError, "kv_b_proj.weight"):
            deepseek_v2_lite_layer_weights(bad, config, 1)

    def test_dense_then_moe_checkpoint_header_shapes(self):
        config = tiny_config()
        shapes = deepseek_v2_lite_weight_shapes(config)
        self.assertEqual(shapes["model.layers.0.self_attn.q_proj.weight"], (8, 4))
        self.assertEqual(shapes["model.layers.1.mlp.shared_experts.down_proj.weight"],
                         (4, 3))
        self.assertNotIn("model.layers.0.mlp.gate.weight", shapes)
        tensors = {name: torch.zeros(shape, dtype=torch.bfloat16)
                   for name, shape in shapes.items()}
        with TemporaryDirectory() as directory:
            shard = Path(directory) / "model.safetensors"
            save_file(tensors, str(shard))
            result = preflight_deepseek_v2_lite_checkpoint(directory, config)
            self.assertEqual(result["tensor_count"], len(shapes))
            self.assertGreater(result["weight_bytes"], 0)
            key = "model.layers.1.mlp.experts.1.up_proj.weight"
            tensors[key] = torch.zeros(2, 4, dtype=torch.bfloat16)
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "experts.1.up_proj.weight shape"):
                preflight_deepseek_v2_lite_checkpoint(directory, config)
            tensors[key] = torch.zeros(3, 4, dtype=torch.float32)
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "experts.1.up_proj.weight dtype"):
                preflight_deepseek_v2_lite_checkpoint(directory, config)
            del tensors[key]
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "missing .*experts.1.up_proj.weight"):
                preflight_deepseek_v2_lite_checkpoint(directory, config)

    def test_unsupported_lora_and_bad_moe_config_rejected(self):
        with self.assertRaisesRegex(ValueError, "direct Q"):
            deepseek_v2_lite_weight_shapes(dict(tiny_config(), q_lora_rank=2))
        with self.assertRaisesRegex(ValueError, "moe_layer_freq"):
            deepseek_v2_lite_weight_shapes(dict(tiny_config(), moe_layer_freq=0))

    def test_local_metadata_cli(self):
        config = tiny_config()
        shapes = deepseek_v2_lite_weight_shapes(config)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "config.json").write_text(json.dumps(config))
            save_file({name: torch.zeros(shape, dtype=torch.bfloat16)
                       for name, shape in shapes.items()},
                      str(checkpoint / "model.safetensors"))
            output = checkpoint / "preflight.json"
            with redirect_stdout(StringIO()):
                result = preflight_main(["--checkpoint", str(checkpoint),
                                         "--output", str(output)])
            self.assertEqual(result["tensor_count"], len(shapes))
            self.assertTrue(result["metadata_only"])
            self.assertEqual(json.loads(output.read_text()), result)


if __name__ == "__main__":
    unittest.main()
