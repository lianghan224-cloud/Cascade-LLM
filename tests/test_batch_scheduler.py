"""Bounded admission, chunking, fairness, and cancellation on CPU."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig
from layer_streaming import batch_scheduler


class FakeKVRuntime:
    active_tier_enabled = False
    selection = SimpleNamespace(name="dense")

    def __init__(self, pages=8):
        self.page_size = 2
        self.page_pool = SimpleNamespace(
            page_count=pages, page_size=2, free_pages=pages,
            reserved_free_pages=0,
        )
        self.released = []

    def create_request(self, limit, request_id):
        return SimpleNamespace(
            request_id=request_id, sequence_length=0,
            block_table=SimpleNamespace(handles=[]),
        )

    def quiesce(self):
        return None

    def release(self, state):
        self.released.append(state.request_id)


class BatchSchedulerTest(unittest.TestCase):
    def scheduler(self, pages=8, **kwargs):
        kv = FakeKVRuntime(pages)
        executor = SimpleNamespace(top_k=2, kv_cache=None)
        runtime = SimpleNamespace(device=torch.device("cpu"))
        return ContinuousBatchScheduler(kv, executor, runtime, **kwargs), kv

    @staticmethod
    def fake_work(executor, runtime, request_ids, tokens, positions):
        for state, submitted in zip(executor.kv_cache.states, tokens):
            state.sequence_length += len(submitted)
        return {
            request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
            for request_id in request_ids
        }

    def test_page_reservations_and_bounded_queue(self):
        scheduler, kv = self.scheduler(pages=4, max_queued=2)
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        scheduler.submit(1, [1, 2], config)
        scheduler.submit(2, [3, 4], config)
        with self.assertRaisesRegex(RuntimeError, "queue is full"):
            scheduler.submit(3, [5], config)
        self.assertEqual(scheduler.admit(), [1, 2])
        scheduler.submit(3, [5], config)
        self.assertEqual(scheduler.admit(), [])
        scheduler.cancel(1)
        self.assertEqual(scheduler.admit(), [3])
        self.assertEqual(kv.released, [1])

    def test_chunked_prefill_and_decode_rotate_fairly(self):
        scheduler, kv = self.scheduler(
            pages=8, prefill_chunk_tokens=1, max_batch_size=1
        )
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        scheduler.submit(1, [1, 2, 3], config)
        scheduler.submit(2, [4], config)
        calls = []

        def work(executor, runtime, request_ids, tokens, positions):
            calls.append((tuple(request_ids), tuple(tokens), tuple(positions)))
            return self.fake_work(executor, runtime, request_ids, tokens, positions)

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            self.assertEqual(scheduler.step(), {1: None})
            self.assertEqual(scheduler.step(), {2: 5})
            scheduler.submit(3, [6], config)
            self.assertEqual(scheduler.step(), {1: None})
            self.assertEqual(scheduler.step(), {2: 5})
            while scheduler.requests[1].status != "finished":
                scheduler.step()
        self.assertEqual([call[0][0] for call in calls[:4]], [1, 2, 1, 2])
        self.assertIn(2, kv.released)
        self.assertIn(3, [call[0][0] for call in calls])

    def test_cancel_queued_and_active_requests(self):
        scheduler, kv = self.scheduler()
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        scheduler.submit(1, [1], config)
        scheduler.submit(2, [2], config)
        self.assertEqual(scheduler.cancel(2).status, "cancelled")
        scheduler.admit()
        self.assertEqual(scheduler.cancel(1).status, "cancelled")
        self.assertEqual(kv.released, [1])
        self.assertEqual(scheduler.step(), {})

    def test_model_failure_cancels_selected_request(self):
        scheduler, kv = self.scheduler()
        scheduler.submit(1, [1], SamplingConfig(top_k=1, max_new_tokens=2))
        with patch.object(
            batch_scheduler, "run_batch_work_item", side_effect=RuntimeError("model failed")
        ), self.assertRaisesRegex(RuntimeError, "model failed"):
            scheduler.step()
        self.assertEqual(scheduler.requests[1].status, "cancelled")
        self.assertEqual(kv.released, [1])


if __name__ == "__main__":
    unittest.main()
