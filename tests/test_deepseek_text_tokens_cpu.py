import unittest

import torch

from layer_streaming.deepseek_v2_cpu import run_deepseek_v2_lite_text_tokens_cpu
from layer_streaming.deepseek_v2_weights import deepseek_v2_lite_weight_shapes
from layer_streaming.deepseek_v3_cpu import run_deepseek_v3_text_tokens_cpu
from layer_streaming.deepseek_v3_weights import deepseek_v3_weight_shapes
from tests.test_deepseek_v2_weights import tiny_config
from tests.test_deepseek_v3_weights import v3_config


class DeepSeekTextTokensCPUTest(unittest.TestCase):
    def test_v2_and_v3_token_logits_split_and_head_rollback(self):
        v3 = v3_config()
        v3.update(n_routed_experts=4, scoring_func="sigmoid",
                  rope_scaling={"type": "yarn", "factor": 2,
                                "original_max_position_embeddings": 16,
                                "beta_fast": 32, "beta_slow": 1,
                                "mscale": 1, "mscale_all_dim": 1})
        cases = (
            (tiny_config(), deepseek_v2_lite_weight_shapes,
             run_deepseek_v2_lite_text_tokens_cpu),
            (v3, deepseek_v3_weight_shapes, run_deepseek_v3_text_tokens_cpu),
        )
        for config, shape_map, run in cases:
            with self.subTest(model_type=config["model_type"]):
                torch.manual_seed(127)
                shapes = shape_map(config)
                tensors = {}
                for name, shape in shapes.items():
                    if name.endswith("_scale_inv"):
                        tensors[name] = torch.ones(shape)
                    elif name + "_scale_inv" in shapes:
                        tensors[name] = (torch.randn(shape) / 8).to(torch.float8_e4m3fn)
                    else:
                        tensors[name] = torch.randn(shape) / 8
                tokens = torch.tensor([[1, 2, 3]])
                whole, whole_states = run(tokens, config, tensors)
                states, pieces = None, []
                for index in range(3):
                    logits, states = run(tokens[:, index:index + 1],
                                         config, tensors, states)
                    pieces.append(logits)
                torch.testing.assert_close(whole, torch.cat(pieces, dim=1),
                                           atol=1e-5, rtol=1e-5)
                self.assertEqual(tuple(whole.shape), (1, 3, 16))
                for full, split in zip(whole_states, states):
                    torch.testing.assert_close(full.compressed, split.compressed)
                    torch.testing.assert_close(full.rope_keys, split.rope_keys)
                missing = dict(tensors)
                del missing["lm_head.weight"]
                with self.assertRaisesRegex(ValueError, "lm_head.weight"):
                    run(tokens[:, :1], config, missing, states)
                self.assertEqual(tuple(item.sequence_length for item in states),
                                 (3, 3))
                with self.assertRaisesRegex(ValueError, "token IDs"):
                    run(torch.tensor([[16]]), config, tensors, states)


if __name__ == "__main__":
    unittest.main()
