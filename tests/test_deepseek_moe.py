import unittest

import torch
import torch.nn.functional as F

from layer_streaming.deepseek_moe import compose_deepseek_moe_cpu
from layer_streaming.moe import RoutingResult


class DeepSeekMoETest(unittest.TestCase):
    def test_routed_plus_shared_expert_tiny_equation(self):
        config = dict(model_type="deepseek_v2", kv_lora_rank=2,
                      qk_nope_head_dim=2, qk_rope_head_dim=2, v_head_dim=2,
                      hidden_size=2, moe_intermediate_size=2,
                      n_routed_experts=2, n_shared_experts=1,
                      num_experts_per_tok=2)
        identity = torch.eye(2)
        routed = {
            0: (identity, identity, identity),
            1: (identity, identity, identity * 2),
        }
        shared = (identity, identity, identity * 3)
        hidden = torch.tensor([[1., 2.], [2., 1.]])
        routing = RoutingResult(
            torch.tensor([[1, 0], [0, 1]]),
            torch.tensor([[0.75, 0.25], [0.4, 0.6]]),
        )
        actual = compose_deepseek_moe_cpu(hidden, routing, routed, shared, config)
        base = F.silu(hidden) * hidden
        expected = torch.stack((base[0] * (2 * 0.75 + 0.25 + 3),
                                base[1] * (0.4 + 2 * 0.6 + 3)))
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(ValueError, "shared expert weight"):
            compose_deepseek_moe_cpu(hidden, routing, routed, None, config)


if __name__ == "__main__":
    unittest.main()
