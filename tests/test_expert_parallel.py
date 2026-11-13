import unittest

import torch

from layer_streaming.expert_parallel import (
    dispatch_expert_parallel, execute_expert_parallel, expert_owners,
)
from layer_streaming.moe import RoutingResult


class ExpertParallelTest(unittest.TestCase):
    def test_variable_splits_restore_token_order(self):
        hidden = torch.arange(30).reshape(10, 3).float()
        ids = torch.tensor([[index % 8, (index * 3 + 1) % 8]
                            for index in range(10)], dtype=torch.long)
        weights = torch.tensor([[0.25, 0.75]] * 10)
        routing = RoutingResult(ids, weights)
        expected = torch.zeros_like(hidden)
        for token in range(10):
            for slot in range(2):
                expected[token] += hidden[token] * (ids[token, slot] + 1) * weights[token, slot]
        for ranks in (1, 2, 4, 8):
            with self.subTest(ranks=ranks):
                work = dispatch_expert_parallel(routing, hidden, expert_owners(8, ranks))
                outputs = tuple(
                    values * (experts[:, None] + 1)
                    for values, experts in zip(work.hidden_by_rank, work.experts_by_rank)
                )
                torch.testing.assert_close(work.combine(outputs), expected)
                self.assertEqual(sum(work.split_sizes), 20)

    def test_hot_expert_empty_rank_and_zero_tokens(self):
        routing = RoutingResult(torch.zeros(3, 1, dtype=torch.long),
                                torch.ones(3, 1))
        hidden = torch.ones(3, 4)
        work = dispatch_expert_parallel(routing, hidden, expert_owners(8, 4))
        self.assertEqual(work.split_sizes, (3, 0, 0, 0))
        torch.testing.assert_close(work.combine(work.hidden_by_rank), hidden)
        empty = dispatch_expert_parallel(
            RoutingResult(torch.empty(0, 1, dtype=torch.long), torch.empty(0, 1)),
            torch.empty(0, 4), expert_owners(8, 4),
        )
        self.assertEqual(empty.split_sizes, (0, 0, 0, 0))
        self.assertEqual(empty.combine(empty.hidden_by_rank).shape, (0, 4))

    def test_bad_owners_and_outputs_rejected(self):
        with self.assertRaises(ValueError):
            expert_owners(2, 3)
        routing = RoutingResult(torch.tensor([[0]], dtype=torch.long),
                                torch.ones(1, 1))
        work = dispatch_expert_parallel(routing, torch.ones(1, 4), (0, 1))
        with self.assertRaisesRegex(ValueError, "output shape"):
            work.combine((torch.ones(2, 4), torch.empty(0, 4)))
        with self.assertRaisesRegex(ValueError, "unknown expert"):
            dispatch_expert_parallel(
                RoutingResult(torch.tensor([[2]], dtype=torch.long),
                              torch.ones(1, 1)), torch.ones(1, 4), (0, 1),
            )

    def test_rank_failure_unwinds_and_retry_preserves_assignments(self):
        routing = RoutingResult(torch.tensor([[0, 3]], dtype=torch.long),
                                torch.tensor([[0.5, 0.5]]))
        hidden = torch.tensor([[2.0, 4.0]])
        work = dispatch_expert_parallel(routing, hidden, expert_owners(4, 2))
        original = hidden.clone()
        cleaned = []

        def fail(rank, values, experts):
            if rank == 1:
                raise RuntimeError("EP rank failed")
            return values

        with self.assertRaisesRegex(RuntimeError, "EP rank failed"):
            execute_expert_parallel(work, fail, cleaned.append)
        self.assertEqual(cleaned, [1, 0])
        torch.testing.assert_close(hidden, original)
        actual = execute_expert_parallel(work, lambda rank, values, experts: values)
        torch.testing.assert_close(actual, hidden)


if __name__ == "__main__":
    unittest.main()
