import unittest

import torch
import torch.nn.functional as F

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.expert_parallel import (
    dispatch_expert_parallel, execute_expert_parallel, expert_owners,
)
from layer_streaming.moe import RoutingResult
from layer_streaming.parallel_grid import plan_parallel_grid
from layer_streaming.tensor_parallel import (
    plan_tensor_parallel_shards, tensor_parallel_linear_cpu,
)
from tests.test_plan import tiny_config


class ParallelGridTest(unittest.TestCase):
    def setUp(self):
        self.plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=80), ExecutionPolicy(vocab_chunk_bytes=4096)
        )

    def test_uneven_pp_and_dp_ep_tp_coordinates(self):
        for dimensions in ((1, 3, 1, 1), (2, 2, 2, 1), (1, 2, 2, 2)):
            dp, pp, ep, tp = dimensions
            count = dp * pp * ep * tp
            with self.subTest(dimensions=dimensions):
                ranks = plan_parallel_grid(
                    self.plan, range(count), dp=dp, pp=pp, ep=ep, tp=tp,
                    num_experts=8,
                )
                self.assertEqual(len(ranks), count)
                self.assertEqual([rank.rank for rank in ranks], list(range(count)))
                for replica in range(dp):
                    for stage in range(pp):
                        members = [rank for rank in ranks
                                   if rank.dp == replica and rank.pp == stage]
                        self.assertEqual(len(members), ep * tp)
                        self.assertEqual(len({rank.layer_ids for rank in members}), 1)
                        for tensor_rank in range(tp):
                            experts = [rank.expert_ids for rank in members
                                       if rank.tp == tensor_rank]
                            self.assertEqual(sorted(item for group in experts for item in group),
                                             list(range(8)))
                if pp == 3:
                    self.assertEqual([len(rank.layer_ids) for rank in ranks],
                                     [27, 27, 26])

    def test_invalid_grid_rejected(self):
        with self.assertRaisesRegex(ValueError, "device count"):
            plan_parallel_grid(self.plan, range(2), pp=3)
        with self.assertRaisesRegex(ValueError, "requires num_experts"):
            plan_parallel_grid(self.plan, range(2), ep=2)
        with self.assertRaisesRegex(ValueError, "positive"):
            plan_parallel_grid(self.plan, (), dp=0)

    def test_two_stage_pp_tp_matches_dense_cpu(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=2), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        grid = plan_parallel_grid(plan, range(4), pp=2, tp=2)
        shards = plan_tensor_parallel_shards(plan, 2)
        torch.manual_seed(53)
        weights = {layer: torch.randn(64, 64) / 8 for layer in range(2)}
        hidden = torch.randn(2, 64)
        expected = hidden
        for layer in range(2):
            expected = F.linear(expected, weights[layer])
        actual = hidden
        for stage in range(2):
            members = [rank for rank in grid if rank.pp == stage]
            self.assertEqual([rank.tp for rank in members], [0, 1])
            name = f"model.layers.{stage}.self_attn.o_proj.weight"
            parts = tuple(next(item for item in shards[rank.tp]
                               if item.weight_name == name) for rank in members)
            actual = tensor_parallel_linear_cpu(actual, weights[stage], parts)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_two_stage_pp_ep_restores_tokens(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=2), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        grid = plan_parallel_grid(plan, range(4), pp=2, ep=2, num_experts=4)
        hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        routing = RoutingResult(
            torch.tensor([[0, 3], [1, 2]], dtype=torch.long),
            torch.tensor([[0.25, 0.75], [0.4, 0.6]]),
        )
        expected = hidden
        for _stage in range(2):
            next_hidden = torch.zeros_like(expected)
            for token in range(2):
                for slot in range(2):
                    expert = routing.expert_ids[token, slot]
                    next_hidden[token] += expected[token] * (expert + 1) * routing.expert_weights[token, slot]
            expected = next_hidden
        actual = hidden
        for stage in range(2):
            members = [rank for rank in grid if rank.pp == stage]
            self.assertEqual([rank.expert_ids for rank in members], [(0, 1), (2, 3)])
            work = dispatch_expert_parallel(routing, actual, expert_owners(4, 2))
            actual = execute_expert_parallel(
                work, lambda rank, values, experts: values * (experts[:, None] + 1),
            )
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
