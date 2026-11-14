import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from layer_streaming.checkpoint import CheckpointManifest
from layer_streaming.deepseek_fp8 import (
    dequantize_fp8_block_cpu, validate_fp8_block_manifest,
)
from tools.preflight_deepseek_fp8 import main as preflight_main


def config():
    return dict(model_type="deepseek_v3", kv_lora_rank=2,
                qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2,
                n_routed_experts=4, num_experts_per_tok=2,
                n_group=2, topk_group=1,
                quantization_config={"quant_method": "fp8", "fmt": "e4m3",
                                     "weight_block_size": [2, 2]})


class DeepSeekFP8Test(unittest.TestCase):
    def test_header_pairs_index_and_cpu_fallback(self):
        weight = torch.tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]).to(
            torch.float8_e4m3fn
        )
        scale = torch.tensor([[2., 3.], [4., 5.]])
        name = "model.layers.0.mlp.gate_proj.weight"
        scale_name = name + "_scale_inv"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file({name: weight, scale_name: scale}, str(root / "part.safetensors"))
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {
                name: "part.safetensors", scale_name: "part.safetensors",
            }}), encoding="utf-8")
            manifest = CheckpointManifest.from_path(root)
            result = validate_fp8_block_manifest(config(), manifest)
            self.assertEqual(result["fp8_weight_count"], 1)
            self.assertEqual(result["fp8_weight_and_scale_bytes"], 25)
            self.assertEqual(result["dense_bf16_fallback_bytes"], 18)
            (root / "config.json").write_text(json.dumps(config()), encoding="utf-8")
            output = root / "report.json"
            cli_result = preflight_main([
                "--checkpoint", str(root), "--output", str(output),
            ])
            self.assertEqual(cli_result["fp8_weight_count"], 1)
            self.assertTrue(json.loads(output.read_text())["metadata_only"])
            actual = dequantize_fp8_block_cpu(weight, scale, (2, 2))
            expected = torch.tensor([[2., 4., 9.], [8., 10., 18.], [28., 32., 45.]])
            torch.testing.assert_close(actual.float(), expected)
            with self.assertRaisesRegex(ValueError, "scale shape"):
                dequantize_fp8_block_cpu(weight, scale[:1], (2, 2))
            save_file({name: weight, scale_name: scale[:1]}, str(root / "part.safetensors"))
            with self.assertRaisesRegex(ValueError, "requires FP32 scale shape"):
                validate_fp8_block_manifest(config(), CheckpointManifest.from_path(root))
            index.write_text(json.dumps({"weight_map": {name: "part.safetensors"}}),
                             encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "index or shard"):
                validate_fp8_block_manifest(config(), CheckpointManifest.from_path(root))


if __name__ == "__main__":
    unittest.main()
