import unittest

import torch

from layer_streaming.qwen35_full_attention import (
    gated_full_attention_cpu, gated_full_attention_layer_cpu,
)


class Qwen35FullAttentionTest(unittest.TestCase):
    def test_projected_layer_split_with_rotary_and_gate(self):
        torch.manual_seed(23)
        hidden = torch.randn(1, 3, 4) / 4
        weights = {
            "q_proj.weight": torch.randn(8, 4) / 4,
            "k_proj.weight": torch.randn(2, 4) / 4,
            "v_proj.weight": torch.randn(2, 4) / 4,
            "o_proj.weight": torch.randn(4, 4) / 4,
            "q_norm.weight": torch.randn(2) / 4,
            "k_norm.weight": torch.randn(2) / 4,
        }
        angle = torch.arange(3.).reshape(1, 3, 1) / 3
        cos = angle.cos().expand(1, 3, 2)
        sin = angle.sin().expand(1, 3, 2)
        args = dict(query_heads=2, kv_heads=1, head_width=2)
        full, full_kv = gated_full_attention_layer_cpu(
            hidden, weights, cos, sin, **args,
        )
        prefix, old_kv = gated_full_attention_layer_cpu(
            hidden[:, :2], weights, cos[:, :2], sin[:, :2], **args,
        )
        snapshot = (old_kv[0].clone(), old_kv[1].clone())
        suffix, resumed = gated_full_attention_layer_cpu(
            hidden[:, 2:], weights, cos[:, 2:], sin[:, 2:], past=old_kv,
            **args,
        )
        torch.testing.assert_close(full, torch.cat((prefix, suffix), dim=1))
        for actual, expected, old, saved in zip(resumed, full_kv, old_kv, snapshot):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(old, saved)
        with self.assertRaisesRegex(ValueError, "q_proj.weight"):
            gated_full_attention_layer_cpu(
                hidden, dict(weights, **{"q_proj.weight": torch.empty(7, 4)}),
                cos, sin, **args,
            )

    def test_causal_grouped_gate_and_kv_resume(self):
        query = torch.zeros(1, 2, 2, 2)
        key = torch.zeros(1, 1, 2, 2)
        value = torch.tensor([[[[2., 4.], [6., 8.]]]])
        gate = torch.zeros(1, 2, 4)
        full, full_kv = gated_full_attention_cpu(query, key, value, gate)
        expected = torch.tensor([[[2., 4., 2., 4.], [4., 6., 4., 6.]]]) * 0.5
        torch.testing.assert_close(full, expected)
        first, old_kv = gated_full_attention_cpu(
            query[:, :, :1], key[:, :, :1], value[:, :, :1], gate[:, :1]
        )
        second, resumed_kv = gated_full_attention_cpu(
            query[:, :, 1:], key[:, :, 1:], value[:, :, 1:], gate[:, 1:], old_kv
        )
        torch.testing.assert_close(torch.cat((first, second), dim=1), full)
        torch.testing.assert_close(resumed_kv[0], full_kv[0])
        self.assertEqual(old_kv[0].shape[2], 1)
        with self.assertRaisesRegex(ValueError, "prior KV shape"):
            gated_full_attention_cpu(query, key, value, gate,
                                     (torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2)))


if __name__ == "__main__":
    unittest.main()
