import math
import unittest

import torch

from layer_streaming.deepseek_mla import MLAState, _yarn_parameters, mla_v2_cpu, mla_v3_cpu


class DeepSeekMLATest(unittest.TestCase):
    def test_v3_q_lora_split_and_yarn_gate(self):
        torch.manual_seed(101)
        config = dict(model_type="deepseek_v3", kv_lora_rank=2,
                      qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2,
                      n_routed_experts=4, num_experts_per_tok=2,
                      num_attention_heads=2, hidden_size=4, q_lora_rank=2,
                      n_group=2, topk_group=1)
        shapes = {
            "q_a_proj": (2, 4), "q_a_layernorm": (2,),
            "q_b_proj": (8, 2), "kv_a_proj_with_mqa": (4, 4),
            "kv_a_layernorm": (2,), "kv_b_proj": (8, 2),
            "o_proj": (4, 4),
        }
        weights = {name: torch.randn(shape) / 4 for name, shape in shapes.items()}
        hidden = torch.randn(1, 3, 4) / 4
        whole, full_state = mla_v3_cpu(hidden, weights, config)
        pieces, state = [], None
        for token in range(3):
            output, state = mla_v3_cpu(hidden[:, token:token + 1], weights,
                                       config, state)
            pieces.append(output)
        torch.testing.assert_close(whole, torch.cat(pieces, dim=1))
        torch.testing.assert_close(full_state.compressed, state.compressed)
        yarn = dict(config, rope_scaling={
            "type": "yarn", "factor": 2,
            "original_max_position_embeddings": 16,
            "beta_fast": 32, "beta_slow": 1,
            "mscale": 1, "mscale_all_dim": 1,
        }, qk_rope_head_dim=4)
        yarn_weights = dict(weights, q_b_proj=torch.randn(12, 2) / 4,
                            kv_a_proj_with_mqa=torch.randn(6, 4) / 4)
        frequencies, rope_scale, score_scale = _yarn_parameters(
            yarn, 4, 10000.0, hidden.device,
        )
        torch.testing.assert_close(frequencies, torch.tensor([1., .005]))
        self.assertEqual(rope_scale, 1.0)
        self.assertGreater(score_scale, 1.0)
        yarn_whole, _ = mla_v3_cpu(hidden, yarn_weights, yarn)
        yarn_first, yarn_state = mla_v3_cpu(hidden[:, :1], yarn_weights, yarn)
        yarn_rest, _ = mla_v3_cpu(hidden[:, 1:], yarn_weights, yarn, yarn_state)
        torch.testing.assert_close(yarn_whole, torch.cat((yarn_first, yarn_rest), dim=1))
        with self.assertRaisesRegex(ValueError, "YaRN"):
            mla_v3_cpu(hidden, weights, dict(config, rope_scaling={"type": "linear"}))
        with self.assertRaisesRegex(ValueError, "weight shape"):
            mla_v3_cpu(hidden, dict(weights, q_b_proj=torch.ones(3, 2)), config)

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
