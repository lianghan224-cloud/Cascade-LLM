import unittest

import torch

from layer_streaming.qwen35_delta import gated_delta_recurrent_cpu


class Qwen35DeltaTest(unittest.TestCase):
    def test_one_token_equation_and_split_sequence_state(self):
        query = torch.tensor([[[[1., 0.]], [[0., 1.]]]])
        key = query.clone()
        value = torch.tensor([[[[2., 3.]], [[4., 5.]]]])
        decay = torch.zeros(1, 2, 1)
        beta = torch.ones(1, 2, 1)
        full, final_state = gated_delta_recurrent_cpu(
            query, key, value, decay, beta, normalize_qk=False,
        )
        first, state = gated_delta_recurrent_cpu(
            query[:, :1], key[:, :1], value[:, :1], decay[:, :1], beta[:, :1],
            normalize_qk=False,
        )
        snapshot = state.clone()
        second, resumed = gated_delta_recurrent_cpu(
            query[:, 1:], key[:, 1:], value[:, 1:], decay[:, 1:], beta[:, 1:],
            state, normalize_qk=False,
        )
        torch.testing.assert_close(full, torch.cat((first, second), dim=1))
        torch.testing.assert_close(final_state, resumed)
        torch.testing.assert_close(state, snapshot)
        torch.testing.assert_close(full, value / 2 ** 0.5)
        with self.assertRaisesRegex(ValueError, "state shape"):
            gated_delta_recurrent_cpu(query, key, value, decay, beta,
                                      torch.zeros(1, 1, 3, 2))

    def test_grouped_value_heads_share_query_key(self):
        query = torch.ones(1, 1, 1, 2)
        key = query.clone()
        value = torch.tensor([[[[1., 2.], [3., 4.]]]])
        output, state = gated_delta_recurrent_cpu(
            query, key, value, torch.zeros(1, 1, 2), torch.ones(1, 1, 2)
        )
        self.assertEqual(tuple(output.shape), (1, 1, 2, 2))
        self.assertEqual(tuple(state.shape), (1, 2, 2, 2))


if __name__ == "__main__":
    unittest.main()
