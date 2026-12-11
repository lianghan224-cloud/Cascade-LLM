import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from layer_streaming.deepseek_v3_weights import (
    deepseek_v3_weight_shapes, preflight_deepseek_v3_checkpoint,
)
from tests.test_deepseek_v2_weights import tiny_config
from tools.preflight_deepseek_v3_text import main as preflight_main


def v3_config():
    config = tiny_config()
    config.update(model_type="deepseek_v3", q_lora_rank=2,
                  n_group=2, topk_group=1, topk_method="noaux_tc",
                  quantization_config={"quant_method": "fp8", "fmt": "e4m3",
                                       "weight_block_size": [2, 2]})
    return config


class DeepSeekV3WeightsTest(unittest.TestCase):
    def test_q_lora_moe_bias_fp8_headers(self):
        config = v3_config()
        shapes = deepseek_v3_weight_shapes(config)
        self.assertEqual(shapes["model.layers.0.self_attn.q_a_proj.weight"], (2, 4))
        self.assertEqual(shapes["model.layers.0.self_attn.q_b_proj.weight"], (8, 2))
        self.assertEqual(shapes["model.layers.1.mlp.gate.e_score_correction_bias"], (2,))
        self.assertEqual(shapes[
            "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv"
        ], (2, 2))
        self.assertNotIn("model.layers.0.self_attn.q_proj.weight", shapes)
        tensors = {name: torch.zeros(shape, dtype=(
            torch.float32 if name.endswith("_scale_inv") else
            torch.float8_e4m3fn if name + "_scale_inv" in shapes else
            torch.bfloat16
        )) for name, shape in shapes.items()}
        with TemporaryDirectory() as directory:
            shard = Path(directory) / "model.safetensors"
            save_file(tensors, str(shard))
            result = preflight_deepseek_v3_checkpoint(directory, config)
            self.assertEqual(result["tensor_count"], len(shapes))
            (Path(directory) / "config.json").write_text(json.dumps(config))
            output = Path(directory) / "preflight.json"
            with redirect_stdout(StringIO()):
                cli = preflight_main(["--checkpoint", directory,
                                      "--output", str(output)])
            self.assertEqual(cli["tensor_count"], len(shapes))
            self.assertEqual(json.loads(output.read_text()), cli)
            scale = "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv"
            tensors[scale] = torch.zeros(1, 2, dtype=torch.float32)
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "gate_proj.weight_scale_inv shape"):
                preflight_deepseek_v3_checkpoint(directory, config)
            del tensors[scale]
            save_file(tensors, str(shard))
            with self.assertRaisesRegex(ValueError, "missing .*weight_scale_inv"):
                preflight_deepseek_v3_checkpoint(directory, config)

    def test_unsupported_routing_or_quantization_rejected(self):
        with self.assertRaisesRegex(ValueError, "noaux_tc"):
            deepseek_v3_weight_shapes(dict(v3_config(), topk_method="greedy"))
        with self.assertRaisesRegex(ValueError, "e4m3"):
            deepseek_v3_weight_shapes(dict(v3_config(), quantization_config={}))


if __name__ == "__main__":
    unittest.main()
