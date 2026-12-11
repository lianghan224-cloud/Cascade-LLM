import unittest

import torch
import torch.nn.functional as F

from layer_streaming.hybrid_state import HybridLayerOwner, HybridRequestState
from layer_streaming.qwen35_moe_cpu import qwen35_packed_moe_cpu
from layer_streaming.qwen35_text_cpu import run_qwen35_text_tower_cpu
from layer_streaming.qwen35_text_weights import qwen35_text_weight_shapes
from tests.test_qwen35_text_weights import tiny_config


def moe_config():
    config = tiny_config()
    config["model_type"] = "qwen3_5_moe"
    config["text_config"].update(num_experts=3, num_experts_per_tok=2,
                                 moe_intermediate_size=2,
                                 shared_expert_intermediate_size=3)
    del config["text_config"]["intermediate_size"]
    return config


class Qwen35MoeCPUTest(unittest.TestCase):
    def test_packed_routing_matches_explicit_experts(self):
        torch.manual_seed(89)
        config = moe_config()
        prefix = "model.language_model.layers.0."
        tensors = {name[len(prefix):]: torch.randn(shape) / 4
                   for name, shape in qwen35_text_weight_shapes(config).items()
                   if name.startswith(prefix)}
        hidden = torch.randn(4, 4) / 4
        actual = qwen35_packed_moe_cpu(hidden, tensors, 2)
        probs = F.softmax(F.linear(hidden, tensors["mlp.gate.weight"]), dim=-1)
        scores, indices = probs.topk(2, dim=-1)
        scores = scores / scores.sum(-1, keepdim=True)
        expected = torch.zeros_like(hidden)
        for token in range(4):
            for slot in range(2):
                expert = indices[token, slot]
                gate, up = F.linear(
                    hidden[token], tensors["mlp.experts.gate_up_proj"][expert],
                ).chunk(2)
                expected[token] += scores[token, slot] * F.linear(
                    F.silu(gate) * up, tensors["mlp.experts.down_proj"][expert],
                )
        shared = F.linear(
            F.silu(F.linear(hidden, tensors["mlp.shared_expert.gate_proj.weight"]))
            * F.linear(hidden, tensors["mlp.shared_expert.up_proj.weight"]),
            tensors["mlp.shared_expert.down_proj.weight"],
        )
        expected += shared * torch.sigmoid(F.linear(
            hidden, tensors["mlp.shared_expert_gate.weight"],
        ))
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(ValueError, "top-k"):
            qwen35_packed_moe_cpu(hidden, tensors, 4)

    def test_mixed_tower_split_and_failed_step_rollback(self):
        torch.manual_seed(97)
        config = moe_config()
        weights = {name: torch.randn(shape) / 5
                   for name, shape in qwen35_text_weight_shapes(config).items()}
        hidden = torch.randn(1, 3, 4) / 5
        cos, sin = torch.ones(1, 3, 2), torch.zeros(1, 3, 2)

        def state():
            return HybridRequestState((HybridLayerOwner(0, 0, "recurrent"),
                                       HybridLayerOwner(1, 0, "kv")))

        full_state, split_state = state(), state()
        full = run_qwen35_text_tower_cpu(
            hidden, config, weights, full_state, cos=cos, sin=sin,
        )
        pieces = [run_qwen35_text_tower_cpu(
            hidden[:, i:i + 1], config, weights, split_state,
            cos=cos[:, i:i + 1], sin=sin[:, i:i + 1],
        ) for i in range(3)]
        torch.testing.assert_close(full, torch.cat(pieces, dim=1))
        for layer in (0, 1):
            for whole, split in zip(full_state.values[layer], split_state.values[layer]):
                torch.testing.assert_close(whole, split)
        snapshot = {layer: tuple(item.clone() for item in pair)
                    for layer, pair in split_state.values.items()}
        del weights["model.language_model.layers.1.mlp.experts.down_proj"]
        with self.assertRaisesRegex(ValueError, "experts.down_proj"):
            run_qwen35_text_tower_cpu(
                hidden[:, :1], config, weights, split_state,
                cos=cos[:, :1], sin=sin[:, :1],
            )
        self.assertEqual(split_state.step, 3)
        for layer in (0, 1):
            for current, old in zip(split_state.values[layer], snapshot[layer]):
                torch.testing.assert_close(current, old)


if __name__ == "__main__":
    unittest.main()
