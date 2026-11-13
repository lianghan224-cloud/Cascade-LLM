import unittest

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.parallel_grid import plan_parallel_grid
from test_plan import tiny_config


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


if __name__ == "__main__":
    unittest.main()
