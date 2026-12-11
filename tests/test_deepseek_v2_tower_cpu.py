import unittest

import torch

from layer_streaming.deepseek_v2_cpu import run_deepseek_v2_lite_cpu
from layer_streaming.deepseek_v2_weights import deepseek_v2_lite_weight_shapes
from tests.test_deepseek_v2_weights import tiny_config


class DeepSeekV2TowerCPUTest(unittest.TestCase):
    def test_dense_then_shared_moe_split_and_failure_rollback(self):
        torch.manual_seed(83)
        config = tiny_config()
        weights = {name: torch.randn(shape) / 8
                   for name, shape in deepseek_v2_lite_weight_shapes(config).items()}
        hidden = torch.randn(1, 3, 4) / 8
        whole, full_states = run_deepseek_v2_lite_cpu(hidden, config, weights)
        pieces = []
        states = None
        for index in range(3):
            output, states = run_deepseek_v2_lite_cpu(
                hidden[:, index:index + 1], config, weights, states,
            )
            pieces.append(output)
        torch.testing.assert_close(whole, torch.cat(pieces, dim=1),
                                   atol=1e-6, rtol=1e-6)
        self.assertEqual(len(states), 2)
        for final, split in zip(full_states, states):
            torch.testing.assert_close(final.compressed, split.compressed)
            torch.testing.assert_close(final.rope_keys, split.rope_keys)
        snapshots = tuple((item.compressed.clone(), item.rope_keys.clone())
                          for item in states)
        broken = dict(weights)
        del broken["model.layers.1.mlp.experts.1.down_proj.weight"]
        with self.assertRaisesRegex(ValueError, "experts.1.down_proj.weight"):
            run_deepseek_v2_lite_cpu(hidden[:, :1], config, broken, states)
        for state, (old_compressed, old_rope) in zip(states, snapshots):
            torch.testing.assert_close(state.compressed, old_compressed)
            torch.testing.assert_close(state.rope_keys, old_rope)
        with self.assertRaisesRegex(ValueError, "one MLA state"):
            run_deepseek_v2_lite_cpu(hidden, config, weights, states[:1])


if __name__ == "__main__":
    unittest.main()
