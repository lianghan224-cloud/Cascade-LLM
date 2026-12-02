"""Middle PP rank reports a failed work item and releases admitted KV."""

from collections import defaultdict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.pipeline_n_runtime import (
    PipelineBatchRuntime, pipeline_edges, serve_pipeline_batch_rank,
)


class FakeKV:
    device = torch.device("cpu")

    def __init__(self):
        self.states = set()
        self.released = []
        self.quiesced = 0

    def create_request(self, capacity, request_id):
        assert capacity == 16
        self.states.add(request_id)
        return request_id

    def quiesce(self):
        self.quiesced += 1

    def release(self, state):
        self.states.remove(state)
        self.released.append(state)


class FakeTransport:
    device = torch.device("cpu")
    broken = False

    def __init__(self, control, commands):
        self.control = control
        self.commands = iter(commands)
        self.next_send = defaultdict(int)
        self.sent = []

    def receive(self, edge, **_):
        assert edge == self.control
        return SimpleNamespace(request_ids=(0,), payload=torch.tensor(
            [next(self.commands)], dtype=torch.long,
        ))

    def send(self, edge, message):
        self.sent.append((edge, message))
        self.next_send[edge] += 1


class PipelineNFailureTest(unittest.TestCase):
    def test_coordinator_exposes_transport_token_budget(self):
        controls, acks, forwards, result = pipeline_edges(3)
        transport = SimpleNamespace(device=torch.device("cpu"),
                                    max_payload_bytes=96, max_request_ids=4)
        runtime = PipelineBatchRuntime(
            transport, controls, acks, forwards, result,
            SimpleNamespace(rank=0), SimpleNamespace(
                geometry=SimpleNamespace(hidden_size=4)),
            executor=None, weights=None,
            kv_runtime=SimpleNamespace(device=torch.device("cpu")),
        )
        self.assertEqual(runtime.max_work_item_tokens, 6)
        self.assertEqual(runtime.max_work_item_requests, 4)

    def test_middle_rank_sends_failure_and_releases_kv(self):
        controls, acks, forwards, result = pipeline_edges(3)
        transport = FakeTransport(controls[0], [
            (1, 0, 7, 16),  # admit
            (3, 1, 0, 0),   # execute
            (4, 2, 0, 0),   # stop
        ])
        kv = FakeKV()
        rank = SimpleNamespace(rank=1)
        with patch("layer_streaming.pipeline_n_runtime.receive_pipeline_handoff",
                   side_effect=RuntimeError("injected middle-rank failure")):
            failures = serve_pipeline_batch_rank(
                transport, controls, acks, forwards, result, rank,
                plan=None, executor=None, weights=None, kv_runtime=kv,
            )
        self.assertEqual(len(failures), 1)
        self.assertIn("injected middle-rank failure", failures[0][2])
        self.assertEqual(transport.sent[0][0], acks[0])
        self.assertEqual(transport.sent[1][0], forwards[1])
        self.assertEqual(transport.sent[1][1].request_ids, ())
        self.assertEqual(kv.released, [7])
        self.assertEqual(kv.states, set())


if __name__ == "__main__":
    unittest.main()
