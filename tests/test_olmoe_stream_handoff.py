"""OLMoE dispatch stays on the stream that produced its routing tensors."""

from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.moe.dispatch import ExpertDispatcher
from layer_streaming.moe.hf_runtime import (
    MoEStageMetrics, StreamingOlmoeSparseMoeBlock,
)
from layer_streaming.moe.routing import RoutingResult


class FakeStream:
    def __init__(self):
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


class FakeEvent:
    def __init__(self, **_):
        self.recorded_on = None

    def record(self, stream):
        self.recorded_on = stream


class OlmoeStreamHandoffTest(unittest.TestCase):
    def test_dispatch_and_combine_follow_router_on_compute_stream(self):
        caller = FakeStream()
        compute = FakeStream()
        active = [caller]

        @contextmanager
        def use_stream(stream):
            before = active[0]
            active[0] = stream
            try:
                yield
            finally:
                active[0] = before

        class Dispatcher:
            def __init__(self):
                self.inner = ExpertDispatcher(1)
                self.dispatch_stream = None
                self.combine_stream = None

            def __call__(self, routing):
                self.dispatch_stream = active[0]
                return self.inner(routing)

            def dispatch_hidden(self, hidden, plan):
                self.dispatch_stream = active[0]
                return self.inner.dispatch_hidden(hidden, plan)

            def combine_olmoe_ordered(self, assignment_outputs, plan,
                                      selected_expert_ids, output_dtype,
                                      diagnostic_callback=None,
                                      expert_assignment_ids=None):
                del selected_expert_ids, diagnostic_callback, expert_assignment_ids
                self.combine_stream = active[0]
                return torch.zeros((plan.token_count, assignment_outputs.shape[-1]),
                                   dtype=output_dtype)

        dispatcher = Dispatcher()
        block = StreamingOlmoeSparseMoeBlock.__new__(StreamingOlmoeSparseMoeBlock)
        torch.nn.Module.__init__(block)
        block.compute_stream = compute
        block.transfer_engine = SimpleNamespace(compute_stream=compute,
                                                _compute_timing_pairs=[])
        block.router = lambda hidden: RoutingResult(
            torch.zeros((hidden.shape[0], 1), dtype=torch.long),
            torch.ones((hidden.shape[0], 1)),
            torch.zeros((hidden.shape[0], 1)),
        )
        block.dispatcher = dispatcher
        block.host_bridge = SimpleNamespace(copy=lambda _ids: (0,))
        block.scheduler = SimpleNamespace(build_schedule=lambda *_: object(),
                                          execute=lambda *_: None)
        block.layer_id = 0
        block.metrics = MoEStageMetrics()
        with (patch.object(torch.cuda, "current_stream", return_value=caller),
              patch.object(torch.cuda, "stream", side_effect=use_stream),
              patch.object(torch.cuda, "Event", side_effect=FakeEvent)):
            output, _ = block(torch.ones((1, 2), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (1, 2))
        self.assertIs(dispatcher.dispatch_stream, compute)
        self.assertIs(dispatcher.combine_stream, compute)
        self.assertEqual(len(compute.waited), 1)
        self.assertEqual(len(caller.waited), 1)


if __name__ == "__main__":
    unittest.main()
