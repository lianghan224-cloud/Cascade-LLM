import unittest

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.cross_node import plan_cross_node_edges
from layer_streaming.parallel_grid import plan_parallel_grid
from test_plan import tiny_config


class CrossNodeTest(unittest.TestCase):
    def setUp(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=2), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        self.grid = plan_parallel_grid(
            plan, range(4), pp=2, ep=2, num_experts=4,
        )

    def test_two_node_pp_and_ep_edges(self):
        pp_edges = plan_cross_node_edges(self.grid, ("node-a", "node-a",
                                                    "node-b", "node-b"))
        self.assertEqual([(edge.kind, edge.source_rank, edge.target_rank)
                          for edge in pp_edges], [("pp", 0, 2), ("pp", 1, 3)])
        ep_edges = plan_cross_node_edges(self.grid, ("node-a", "node-b",
                                                    "node-a", "node-b"))
        self.assertEqual({(edge.kind, edge.source_rank, edge.target_rank)
                          for edge in ep_edges}, {
            ("ep", 0, 1), ("ep", 1, 0), ("ep", 2, 3), ("ep", 3, 2),
        })
        self.assertEqual(plan_cross_node_edges(self.grid, ("same",) * 4), ())

    def test_data_parallel_replicas_have_no_inter_replica_edge(self):
        plan = LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=2), ExecutionPolicy(vocab_chunk_bytes=4096)
        )
        grid = plan_parallel_grid(plan, range(4), dp=2, pp=2)
        edges = plan_cross_node_edges(grid, ("a", "b", "a", "b"))
        self.assertEqual({(edge.source_rank, edge.target_rank) for edge in edges},
                         {(0, 1), (2, 3)})

    def test_bad_node_assignment_rejected(self):
        with self.assertRaisesRegex(ValueError, "node ID"):
            plan_cross_node_edges(self.grid, ("node-a",))


if __name__ == "__main__":
    unittest.main()
