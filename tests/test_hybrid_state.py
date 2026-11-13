import unittest
from types import SimpleNamespace

import torch

from layer_streaming.hybrid_state import (
    HybridRequestState, plan_hybrid_state_owners,
)


class HybridStateTest(unittest.TestCase):
    def test_rank_ownership_and_transactional_lifecycle(self):
        config = {"model_type": "qwen3_5", "text_config": {
            "num_hidden_layers": 3,
            "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        }}
        ranks = (SimpleNamespace(rank=0, layer_start=0, layer_stop=2),
                 SimpleNamespace(rank=1, layer_start=2, layer_stop=3))
        owners = plan_hybrid_state_owners(config, ranks)
        self.assertEqual([(o.rank, o.state_kind) for o in owners],
                         [(0, "recurrent"), (0, "kv"), (1, "recurrent")])
        state = HybridRequestState(owners)
        initial = {
            0: (torch.ones(2, 3), torch.ones(2, 4)),
            1: (torch.ones(1, 1, 2, 4), torch.ones(1, 1, 2, 4)),
            2: (torch.ones(2, 3), torch.ones(2, 4)),
        }
        state.commit(0, initial)
        initial[0][0].zero_()
        self.assertEqual(state.values[0][0].sum().item(), 6)
        with self.assertRaisesRegex(ValueError, "every owned layer"):
            state.commit(1, {0: initial[0]})
        with self.assertRaisesRegex(ValueError, "KV state did not grow"):
            state.commit(1, initial)
        self.assertEqual(state.step, 1)
        self.assertEqual(state.values[0][0].sum().item(), 6)
        next_values = dict(initial)
        next_values[1] = (torch.ones(1, 1, 3, 4), torch.ones(1, 1, 3, 4))
        state.commit(1, next_values)
        self.assertEqual(state.step, 2)
        state.close()
        self.assertEqual(state.values, {})
        with self.assertRaisesRegex(RuntimeError, "closed"):
            state.commit(2, next_values)

    def test_gap_or_overlap_rejected(self):
        config = {"model_type": "qwen3_5", "num_hidden_layers": 1,
                  "layer_types": ["full_attention"]}
        for ranks in ((), (SimpleNamespace(rank=0, layer_start=0, layer_stop=1),
                           SimpleNamespace(rank=1, layer_start=0, layer_stop=1))):
            with self.assertRaisesRegex(ValueError, "one rank owner"):
                plan_hybrid_state_owners(config, ranks)


if __name__ == "__main__":
    unittest.main()
