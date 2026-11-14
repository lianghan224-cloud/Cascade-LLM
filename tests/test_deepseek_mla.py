import math
import unittest

import torch

from layer_streaming.deepseek_mla import MLAState, mla_v2_cpu


class DeepSeekMLATest(unittest.TestCase):
    def test_compressed_state_and_causal_tiny_equation(self):
        config = dict(model_type="deepseek_v2", kv_lora_rank=2,
                      qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2,
                      n_routed_experts=4, num_experts_per_tok=2,
                      num_attention_heads=1, hidden_size=2, rms_norm_eps=0.)
        weights = {
            "q_proj": torch.zeros(4, 2),
            "kv_a_proj_with_mqa": torch.tensor([
                [1., 0.], [0., 1.], [0., 0.], [0., 0.],
            ]),
            "kv_a_layernorm": torch.ones(2),
            "kv_b_proj": torch.tensor([
                [0., 0.], [0., 0.], [1., 0.], [0., 1.],
            ]),
            "o_proj": torch.eye(2),
        }
        first, state = mla_v2_cpu(torch.tensor([[[1., 0.]]]), weights, config)
        torch.testing.assert_close(first, torch.tensor([[[math.sqrt(2.), 0.]]]))
        self.assertEqual(state.sequence_length, 1)
        second, next_state = mla_v2_cpu(
            torch.tensor([[[0., 1.]]]), weights, config, state,
        )
        torch.testing.assert_close(second, torch.tensor([[[1 / math.sqrt(2.),
                                                           1 / math.sqrt(2.)]]]))
        self.assertEqual(next_state.sequence_length, 2)
        self.assertEqual(state.sequence_length, 1)
        full, _ = mla_v2_cpu(torch.tensor([[[1., 0.], [0., 1.]]]), weights, config)
        torch.testing.assert_close(full[:, :1], first)
        torch.testing.assert_close(full[:, 1:], second)
        with self.assertRaisesRegex(ValueError, "prior state"):
            mla_v2_cpu(torch.tensor([[[0., 1.]]]), weights, config,
                       MLAState(torch.ones(2, 1, 2), torch.ones(2, 1, 2)))
        with self.assertRaisesRegex(ValueError, "weight shape"):
            mla_v2_cpu(torch.tensor([[[1., 0.]]]), dict(weights, q_proj=torch.ones(1, 2)), config)


if __name__ == "__main__":
    unittest.main()
