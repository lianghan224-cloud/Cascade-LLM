import unittest

import torch

from layer_streaming.qwen35_full_attention import gated_full_attention_cpu


class Qwen35FullAttentionTest(unittest.TestCase):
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
