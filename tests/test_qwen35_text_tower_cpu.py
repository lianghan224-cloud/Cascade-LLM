import unittest

import torch

from layer_streaming.hybrid_state import HybridLayerOwner, HybridRequestState
from layer_streaming.qwen35_text_cpu import run_qwen35_text_tower_cpu
from layer_streaming.qwen35_text_weights import qwen35_text_weight_shapes
from tests.test_qwen35_text_weights import tiny_config


def request_state():
    return HybridRequestState((
        HybridLayerOwner(0, 0, "recurrent"),
        HybridLayerOwner(1, 0, "kv"),
    ))


class Qwen35TextTowerCPUTest(unittest.TestCase):
    def test_mixed_layers_split_state_and_failed_step_rollback(self):
        torch.manual_seed(79)
        config = tiny_config()
        weights = {name: torch.randn(shape) / 5
                   for name, shape in qwen35_text_weight_shapes(config).items()}
        hidden = torch.randn(1, 3, 4) / 5
        cos = torch.ones(1, 3, 2)
        sin = torch.zeros(1, 3, 2)
        whole_state = request_state()
        whole = run_qwen35_text_tower_cpu(
            hidden, config, weights, whole_state, cos=cos, sin=sin,
        )
        split_state = request_state()
        pieces = []
        for index in range(3):
            pieces.append(run_qwen35_text_tower_cpu(
                hidden[:, index:index + 1], config, weights, split_state,
                cos=cos[:, index:index + 1], sin=sin[:, index:index + 1],
            ))
        torch.testing.assert_close(whole, torch.cat(pieces, dim=1))
        self.assertEqual((whole_state.step, split_state.step), (1, 3))
        for layer in (0, 1):
            for full, split in zip(whole_state.values[layer], split_state.values[layer]):
                torch.testing.assert_close(full, split)
        snapshot = {layer: tuple(item.clone() for item in pair)
                    for layer, pair in split_state.values.items()}
        missing = dict(weights)
        del missing["model.language_model.layers.1.self_attn.q_proj.weight"]
        with self.assertRaisesRegex(ValueError, "q_proj.weight"):
            run_qwen35_text_tower_cpu(
                hidden[:, :1], config, missing, split_state,
                cos=cos[:, :1], sin=sin[:, :1],
            )
        self.assertEqual(split_state.step, 3)
        for layer in (0, 1):
            for actual, old in zip(split_state.values[layer], snapshot[layer]):
                torch.testing.assert_close(actual, old)
        split_state.close()
        self.assertEqual(split_state.values, {})
        with self.assertRaisesRegex(RuntimeError, "closed"):
            run_qwen35_text_tower_cpu(
                hidden[:, :1], config, weights, split_state,
                cos=cos[:, :1], sin=sin[:, :1],
            )

    def test_bf16_checkpoint_tensors_execute_in_cpu_reference(self):
        config = tiny_config()
        weights = {name: torch.randn(shape).to(torch.bfloat16)
                   for name, shape in qwen35_text_weight_shapes(config).items()}
        hidden = torch.randn(1, 2, 4).to(torch.bfloat16)
        output = run_qwen35_text_tower_cpu(
            hidden, config, weights, request_state(),
            cos=torch.ones(1, 2, 2), sin=torch.zeros(1, 2, 2),
        )
        self.assertEqual(output.dtype, torch.float32)
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
