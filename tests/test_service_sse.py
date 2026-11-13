import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig
from layer_streaming import batch_scheduler
from layer_streaming.service import StreamingBatchService
from test_batch_scheduler import FakeKVRuntime


class SSEServiceTest(unittest.TestCase):
    def service(self):
        kv = FakeKVRuntime()
        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=2, kv_cache=None),
            SimpleNamespace(device=torch.device("cpu")),
        )
        return StreamingBatchService(scheduler), kv

    def test_token_stream_and_disconnect_cancel(self):
        service, kv = self.service()
        service.submit(1, [1], sampling=SamplingConfig(top_k=1, max_new_tokens=2))

        def work(executor, runtime, request_ids, tokens, positions):
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                    for request_id in request_ids}

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            events = list(service.stream(1))
        self.assertEqual(len(events), 3)
        self.assertTrue(events[0].startswith(b"event: token\ndata: "))
        self.assertIn(b'"token_id":5', events[0])
        self.assertIn(b'"status":"finished"', events[-1])
        self.assertEqual(kv.released, [1])
        self.assertEqual(service.streams, {})

        service.submit(2, [2], sampling=SamplingConfig(top_k=1, max_new_tokens=3))
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            stream = service.stream(2)
            self.assertIn(b"event: token", next(stream))
            stream.close()
        self.assertEqual(service.scheduler.requests[2].status, "cancelled")
        self.assertEqual(kv.released, [1, 2])

    def test_model_error_emits_error_event_and_releases_request(self):
        service, kv = self.service()
        service.submit(3, [3], sampling=SamplingConfig(top_k=1, max_new_tokens=1))
        with patch.object(batch_scheduler, "run_batch_work_item",
                          side_effect=RuntimeError("model failed")):
            events = list(service.stream(3))
        self.assertEqual(len(events), 1)
        self.assertIn(b"event: error", events[0])
        self.assertIn(b"model failed", events[0])
        self.assertEqual(kv.released, [3])


if __name__ == "__main__":
    unittest.main()
