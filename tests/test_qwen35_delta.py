import unittest

import torch

from layer_streaming.qwen35_delta import (
    causal_depthwise_conv_cpu, gated_delta_layer_cpu, gated_delta_recurrent_cpu,
)


class Qwen35DeltaTest(unittest.TestCase):
    def test_linear_layer_chunked_prefill_and_decode(self):
        torch.manual_seed(17)
        hidden = torch.randn(1, 4, 4) / 4
        shapes = {
            "in_proj_qkv.weight": (12, 4), "in_proj_z.weight": (8, 4),
            "in_proj_b.weight": (2, 4), "in_proj_a.weight": (2, 4),
            "out_proj.weight": (4, 8), "norm.weight": (4,),
            "A_log": (2,), "dt_bias": (2,), "conv1d.weight": (12, 1, 3),
        }
        weights = {name: torch.randn(shape) / 4 for name, shape in shapes.items()}
        args = dict(key_heads=1, key_width=2, value_heads=2, value_width=4)
        full, full_state = gated_delta_layer_cpu(hidden, weights, **args)
        prefix, state = gated_delta_layer_cpu(hidden[:, :3], weights, **args)
        snapshots = (state[0].clone(), state[1].clone())
        suffix, resumed = gated_delta_layer_cpu(
            hidden[:, 3:], weights, conv_state=state[0],
            recurrent_state=state[1], **args,
        )
        torch.testing.assert_close(full, torch.cat((prefix, suffix), dim=1))
        for actual, expected, old, snapshot in zip(resumed, full_state, state, snapshots):
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(old, snapshot)
        broken = dict(weights, **{"out_proj.weight": torch.empty(3, 8)})
        with self.assertRaisesRegex(ValueError, "out_proj.weight"):
            gated_delta_layer_cpu(hidden, broken, **args)

    def test_depthwise_convolution_split_and_history(self):
        values = torch.arange(1., 13.).reshape(1, 4, 3) / 10
        weight = torch.tensor([[1., 2., 3.], [2., -1., 1.], [0., 1., 2.]])
        full, full_state = causal_depthwise_conv_cpu(values, weight)
        first, state = causal_depthwise_conv_cpu(values[:, :2], weight)
        snapshot = state.clone()
        second, resumed = causal_depthwise_conv_cpu(values[:, 2:], weight, state)
        torch.testing.assert_close(full, torch.cat((first, second), dim=1))
        torch.testing.assert_close(full_state, resumed)
        torch.testing.assert_close(state, snapshot)
        for token in range(4):
            source = torch.zeros(3)
            for offset in range(3):
                if token - offset >= 0:
                    source += values[0, token - offset] * weight[:, 2 - offset]
            torch.testing.assert_close(full[0, token], torch.nn.functional.silu(source))
        with self.assertRaisesRegex(ValueError, "state shape"):
            causal_depthwise_conv_cpu(values, weight, torch.zeros(1, 1, 3))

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
