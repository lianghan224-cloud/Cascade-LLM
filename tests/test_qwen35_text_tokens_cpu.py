import unittest

import torch

from layer_streaming.hybrid_state import HybridLayerOwner, HybridRequestState
from layer_streaming.qwen35_text_cpu import run_qwen35_text_tokens_cpu
from layer_streaming.qwen35_text_weights import qwen35_text_weight_shapes
from tests.test_qwen35_moe_cpu import moe_config
from tests.test_qwen35_text_weights import tiny_config


def request_state():
    return HybridRequestState((HybridLayerOwner(0, 0, "recurrent"),
                               HybridLayerOwner(1, 0, "kv")))


class Qwen35TextTokensCPUTest(unittest.TestCase):
    def test_dense_and_packed_moe_token_logits_split(self):
        for config in (tiny_config(), moe_config()):
            with self.subTest(model_type=config["model_type"]):
                torch.manual_seed(113)
                tensors = {name: torch.randn(shape) / 8
                           for name, shape in qwen35_text_weight_shapes(config).items()}
                tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
                cos, sin = torch.ones(1, 3, 2), torch.zeros(1, 3, 2)
                full_state, split_state = request_state(), request_state()
                full = run_qwen35_text_tokens_cpu(
                    tokens, config, tensors, full_state, cos=cos, sin=sin,
                )
                pieces = [run_qwen35_text_tokens_cpu(
                    tokens[:, i:i + 1], config, tensors, split_state,
                    cos=cos[:, i:i + 1], sin=sin[:, i:i + 1],
                ) for i in range(3)]
                torch.testing.assert_close(full, torch.cat(pieces, dim=1))
                self.assertEqual(tuple(full.shape), (1, 3, 16))
                self.assertEqual(split_state.step, 3)
                for layer in (0, 1):
                    for whole, split in zip(full_state.values[layer],
                                            split_state.values[layer]):
                        torch.testing.assert_close(whole, split)
                broken = dict(tensors)
                del broken["lm_head.weight"]
                with self.assertRaisesRegex(ValueError, "lm_head.weight"):
                    run_qwen35_text_tokens_cpu(
                        tokens[:, :1], config, broken, split_state,
                        cos=cos[:, :1], sin=sin[:, :1],
                    )
                self.assertEqual(split_state.step, 3)
                with self.assertRaisesRegex(ValueError, "token IDs"):
                    run_qwen35_text_tokens_cpu(
                        torch.tensor([[16]]), config, tensors, split_state,
                        cos=cos[:, :1], sin=sin[:, :1],
                    )


if __name__ == "__main__":
    unittest.main()
