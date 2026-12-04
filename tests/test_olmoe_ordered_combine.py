"""OLMoE-only combine follows Transformers 4.45.2 BF16 expert traversal."""

import unittest

import torch
import torch.nn.functional as F

from layer_streaming.moe.dispatch import ExpertDispatcher
from layer_streaming.moe.routing import RoutingResult


class OlmoeOrderedCombineTest(unittest.TestCase):
    def test_small_general_and_repeated_tokens(self):
        devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            for token_count in (1, 3, 5, 8):
                generator = torch.Generator().manual_seed(100 + token_count)
                ids = torch.tensor([[5, 1, 3], [3, 5, 1], [1, 3, 5],
                                    [5, 3, 1], [3, 1, 5], [1, 5, 3],
                                    [5, 1, 3], [3, 5, 1]][:token_count],
                                   dtype=torch.long, device=device)
                weights = torch.rand((token_count, 3), generator=generator).to(
                    device=device, dtype=torch.bfloat16)
                expert_outputs = torch.randn((token_count, 3, 32),
                                             generator=generator).to(
                    device=device, dtype=torch.bfloat16)
                routing = RoutingResult(ids, weights)
                mask = F.one_hot(ids, num_classes=6).permute(2, 1, 0)
                expected = torch.zeros((token_count, 32), dtype=torch.bfloat16,
                                       device=device)
                for expert_id in range(6):
                    slots, tokens = torch.where(mask[expert_id])
                    weighted = expert_outputs[tokens, slots] * weights[tokens, slots, None]
                    expected.index_add_(0, tokens, weighted.to(expected.dtype))
                dispatcher = ExpertDispatcher(6)
                for force_general in (False, True):
                    plan = dispatcher(routing, force_general=force_general)
                    assigned = expert_outputs[
                        plan.assignment_token_ids, plan.assignment_routing_slots]
                    for _ in range(2):
                        actual = dispatcher.combine_olmoe_ordered(
                            assigned, plan, ids.reshape(-1).tolist(),
                            output_dtype=torch.bfloat16)
                        self.assertTrue(torch.equal(actual, expected),
                                        (device, token_count, force_general))


if __name__ == "__main__":
    unittest.main()
