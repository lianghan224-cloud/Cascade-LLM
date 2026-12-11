import unittest
from threading import Thread

import torch

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.cross_node import (
    ActivationMessage, CrossNodeEdge, MockCrossNodeTransport,
    plan_cross_node_edges,
)
from layer_streaming.parallel_grid import plan_parallel_grid
from tests.test_plan import tiny_config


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

    def test_mock_transport_order_shape_timeout_and_cleanup(self):
        edge = CrossNodeEdge("pp", 0, 1, "a", "b")
        transport = MockCrossNodeTransport((edge,))
        payload = torch.ones(1, 2, 4)
        with self.assertRaisesRegex(ValueError, "shape or request IDs"):
            transport.send(edge, 0, ActivationMessage(0, 0, 0, (), payload))
        with self.assertRaisesRegex(ValueError, "sender"):
            transport.send(edge, 1, ActivationMessage(0, 0, 0, (7,), payload))
        transport.send(edge, 0, ActivationMessage(0, 0, 0, (7,), payload))
        payload.zero_()
        with self.assertRaisesRegex(ValueError, "unexpected step"):
            transport.receive(edge, 1, 0, step=1)
        with self.assertRaisesRegex(TimeoutError, "send timed out"):
            transport.send(edge, 0, ActivationMessage(
                0, 1, 1, (7,), torch.ones(1, 2, 4),
            ), timeout_seconds=0.001)
        received = transport.receive(edge, 1, 0, step=0, microbatch=0)
        torch.testing.assert_close(received.payload, torch.ones(1, 2, 4))
        transport.send(edge, 0, ActivationMessage(
            0, 1, 1, (), torch.empty(0, 4),
        ))
        self.assertEqual(transport.receive(edge, 1, 1).payload.shape, (0, 4))
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            transport.send(edge, 0, ActivationMessage(0, 2, 1, (), torch.empty(0, 4)))
        with self.assertRaisesRegex(ValueError, "regressed"):
            transport.send(edge, 0, ActivationMessage(0, 0, 2, (), torch.empty(0, 4)))
        errors = []

        def wait():
            try:
                transport.receive(edge, 1, 2, timeout_seconds=1)
            except RuntimeError as error:
                errors.append(str(error))

        worker = Thread(target=wait)
        worker.start()
        transport.close()
        worker.join(timeout=1)
        self.assertEqual(errors, ["transport is closed"])


if __name__ == "__main__":
    unittest.main()
