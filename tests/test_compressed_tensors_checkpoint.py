"""Small metadata fixture for the pinned 70B compressed-tensors layout."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from layer_streaming import ExecutionPolicy, LlamaModelAdapter, WeightFormat
from tests.test_plan import tiny_config


def compressed_config():
    config = tiny_config(num_hidden_layers=1, vocab_size=31, torch_dtype="bfloat16")
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "config_groups": {"group_0": {
            "targets": ["Linear"],
            "weights": {"num_bits": 8, "type": "int", "strategy": "channel",
                        "dynamic": False,
                        "symmetric": True, "group_size": None,
                        "block_structure": None},
            "input_activations": {"num_bits": 8, "strategy": "token"},
        }},
    }
    return config


class CompressedTensorsCheckpointTest(unittest.TestCase):
    def test_w8a8_metadata_uses_explicit_w8a16_fallback(self):
        config = compressed_config()
        policy = ExecutionPolicy.from_config(config)
        self.assertEqual(policy.weight_format, WeightFormat.INT8_DEQUANT_BF16_FALLBACK)
        self.assertEqual(policy.quantization.granularity, "per_channel")
        adapter = LlamaModelAdapter()
        specs = adapter.enumerate_weights(config, policy=policy)
        tensors = {}
        dtype = {"int8": torch.int8, "bfloat16": torch.bfloat16}
        for spec in specs:
            if spec.alias_of is None:
                tensors[spec.name] = torch.zeros(spec.storage_shape,
                                                 dtype=dtype[spec.storage_dtype])
        key = "model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(tuple(tensors[key + "_scale"].shape), (64, 1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(tensors, str(root / "part.safetensors"))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {name: "part.safetensors" for name in tensors}})
            )
            result = adapter.validate_checkpoint(root, config, policy)
            self.assertTrue(result.ok, result.format_errors())

    def test_unknown_weight_layout_fails_before_manifest_allocation(self):
        config = compressed_config()
        config["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] = 4
        with self.assertRaisesRegex(ValueError, "config_groups weights layout"):
            ExecutionPolicy.from_config(config)


if __name__ == "__main__":
    unittest.main()
