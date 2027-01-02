import unittest

import torch

from layer_streaming.deepseek_routing import route_deepseek_cpu


def config(**changes):
    values = dict(model_type="deepseek_v2", kv_lora_rank=8,
                  qk_nope_head_dim=4, qk_rope_head_dim=2, v_head_dim=4,
                  n_routed_experts=4, num_experts_per_tok=2,
                  n_group=1, topk_group=1, topk_method="greedy",
                  scoring_func="softmax", norm_topk_prob=False,
                  routed_scaling_factor=1.0)
    values.update(changes)
    return values


class DeepSeekRoutingTest(unittest.TestCase):
    def test_v2_greedy_softmax_and_v3_bias_group_selection(self):
        hidden = torch.tensor([[1., 0.]])
        weight = torch.tensor([[4., 0.], [3., 0.], [1., 0.], [0., 0.]])
        v2 = route_deepseek_cpu(hidden, weight, config())
        self.assertEqual(set(v2.expert_ids[0].tolist()), {0, 1})
        expected = torch.softmax(torch.tensor([4., 3., 1., 0.]), dim=0)
        torch.testing.assert_close(
            v2.expert_weights[0], expected[v2.expert_ids[0]],
        )
        v3_config = config(model_type="deepseek_v3", n_group=2,
                           topk_method="noaux_tc", scoring_func="sigmoid",
                           routed_scaling_factor=2.5, norm_topk_prob=True)
        bias = torch.tensor([0., 0., 4., 4.])
        v3 = route_deepseek_cpu(hidden, weight, v3_config, bias)
        self.assertEqual(set(v3.expert_ids[0].tolist()), {2, 3})
        original = torch.sigmoid(torch.tensor([4., 3., 1., 0.]))[v3.expert_ids[0]]
        torch.testing.assert_close(v3.expert_weights[0], original / original.sum() * 2.5)

    def test_bad_group_and_missing_bias_rejected(self):
        hidden = torch.ones(1, 2)
        weight = torch.ones(4, 2)
        with self.assertRaisesRegex(ValueError, "group capacity"):
            route_deepseek_cpu(hidden, weight, config(n_group=3))
        with self.assertRaisesRegex(ValueError, "correction bias"):
            route_deepseek_cpu(hidden, weight, config(
                model_type="deepseek_v3", n_group=2,
                topk_method="noaux_tc", scoring_func="sigmoid",
            ))


if __name__ == "__main__":
    unittest.main()
