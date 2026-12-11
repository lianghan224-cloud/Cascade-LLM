import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.advanced_text_cpu import load_tiny_advanced_text_checkpoint_cpu
from layer_streaming.deepseek_v2_cpu import run_deepseek_v2_lite_text_tokens_cpu
from layer_streaming.deepseek_v2_weights import deepseek_v2_lite_weight_shapes
from layer_streaming.deepseek_v3_cpu import run_deepseek_v3_text_tokens_cpu
from layer_streaming.deepseek_v3_weights import deepseek_v3_weight_shapes
from layer_streaming.qwen35_text_cpu import run_qwen35_text_tokens_cpu
from layer_streaming.qwen35_text_weights import qwen35_text_weight_shapes
from tests.test_deepseek_v2_weights import tiny_config
from tests.test_deepseek_v3_weights import v3_config
from tests.test_qwen35_moe_cpu import moe_config
from tests.test_qwen35_text_tower_cpu import request_state
from tests.test_qwen35_text_weights import tiny_config as qwen_config


class AdvancedTextCPUTest(unittest.TestCase):
    def test_local_tiny_headers_to_token_logits(self):
        v3 = v3_config()
        v3.update(n_routed_experts=4, scoring_func="sigmoid")
        cases = (
            (tiny_config(), deepseek_v2_lite_weight_shapes,
             run_deepseek_v2_lite_text_tokens_cpu),
            (v3, deepseek_v3_weight_shapes, run_deepseek_v3_text_tokens_cpu),
            (qwen_config(), qwen35_text_weight_shapes, run_qwen35_text_tokens_cpu),
            (moe_config(), qwen35_text_weight_shapes, run_qwen35_text_tokens_cpu),
        )
        for config, shapes, run in cases:
            with self.subTest(model_type=config["model_type"]):
                torch.manual_seed(131)
                expected = shapes(config)
                tensors = {}
                for name, shape in expected.items():
                    if name.endswith("_scale_inv"):
                        tensors[name] = torch.ones(shape)
                    elif name + "_scale_inv" in expected:
                        tensors[name] = (torch.randn(shape) / 8).to(torch.float8_e4m3fn)
                    elif name.endswith((".A_log", ".dt_bias")):
                        tensors[name] = torch.randn(shape) / 8
                    else:
                        tensors[name] = (torch.randn(shape) / 8).to(torch.bfloat16)
                with TemporaryDirectory() as directory:
                    shard = Path(directory) / "model.safetensors"
                    save_file(tensors, str(shard))
                    loaded = load_tiny_advanced_text_checkpoint_cpu(directory, config)
                    self.assertEqual(set(loaded), set(expected))
                    tokens = torch.tensor([[1, 2]], dtype=torch.long)
                    if config["model_type"].startswith("qwen"):
                        state_a, state_b = request_state(), request_state()
                        args_a = (tokens, config, tensors, state_a)
                        args_b = (tokens, config, loaded, state_b)
                        kwargs = dict(cos=torch.ones(1, 2, 2),
                                      sin=torch.zeros(1, 2, 2))
                    else:
                        args_a = (tokens, config, tensors)
                        args_b = (tokens, config, loaded)
                        kwargs = {}
                    original = run(*args_a, **kwargs)
                    actual = run(*args_b, **kwargs)
                    if isinstance(original, tuple):
                        original, _ = original
                        actual, _ = actual
                    torch.testing.assert_close(original, actual)
                    self.assertEqual(tuple(actual.shape), (1, 2, 16))
                    bad = dict(tensors)
                    bad["model.embed_tokens.weight" if config["model_type"].startswith("deepseek")
                        else "model.language_model.embed_tokens.weight"] = torch.zeros(2, 4)
                    save_file(bad, str(shard))
                    with patch("layer_streaming.advanced_text_cpu.safe_open") as reader:
                        with self.assertRaisesRegex(ValueError, "embed_tokens.weight shape"):
                            load_tiny_advanced_text_checkpoint_cpu(directory, config)
                        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
