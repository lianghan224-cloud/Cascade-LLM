import unittest

import torch

from layer_streaming.deepseek_v3_cpu import run_deepseek_v3_cpu
from layer_streaming.deepseek_v3_weights import deepseek_v3_weight_shapes
from tests.test_deepseek_v3_weights import v3_config


class DeepSeekV3TowerCPUTest(unittest.TestCase):
    def test_fp8_q_lora_yarn_moe_split_and_failure_rollback(self):
        torch.manual_seed(107)
        config = v3_config()
        config.update(n_routed_experts=4, rope_scaling={
            "type": "yarn", "factor": 2,
            "original_max_position_embeddings": 16,
            "beta_fast": 32, "beta_slow": 1,
            "mscale": 1, "mscale_all_dim": 1,
        }, scoring_func="sigmoid", routed_scaling_factor=2.5)
        shapes = deepseek_v3_weight_shapes(config)
        weights = {}
        for name, shape in shapes.items():
            if name.endswith("_scale_inv"):
                weights[name] = torch.ones(shape, dtype=torch.float32)
            elif name + "_scale_inv" in shapes:
                weights[name] = (torch.randn(shape) / 8).to(torch.float8_e4m3fn)
            else:
                weights[name] = (torch.randn(shape) / 8).to(torch.bfloat16)
        hidden = torch.randn(1, 3, 4) / 8
        whole, whole_states = run_deepseek_v3_cpu(hidden, config, weights)
        states = None
        pieces = []
        for token in range(3):
            output, states = run_deepseek_v3_cpu(
                hidden[:, token:token + 1], config, weights, states,
            )
            pieces.append(output)
        torch.testing.assert_close(whole, torch.cat(pieces, dim=1),
                                   atol=1e-5, rtol=1e-5)
        for full, split in zip(whole_states, states):
            torch.testing.assert_close(full.compressed, split.compressed)
            torch.testing.assert_close(full.rope_keys, split.rope_keys)
        snapshots = tuple((item.compressed.clone(), item.rope_keys.clone())
                          for item in states)
        broken = dict(weights)
        del broken["model.layers.1.mlp.experts.1.down_proj.weight_scale_inv"]
        with self.assertRaisesRegex(ValueError, "experts.1.down_proj.weight_scale_inv"):
            run_deepseek_v3_cpu(hidden[:, :1], config, broken, states)
        for state, (compressed, rope) in zip(states, snapshots):
            torch.testing.assert_close(state.compressed, compressed)
            torch.testing.assert_close(state.rope_keys, rope)


if __name__ == "__main__":
    unittest.main()
