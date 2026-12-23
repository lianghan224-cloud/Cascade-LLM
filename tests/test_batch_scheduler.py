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

    def test_prompt_snapshot_exact_ints_and_legacy_iterable_coercions(self):
        runtime = SimpleNamespace(device=torch.device("cpu"))
        sm = SamplingConfig(top_k=1,max_new_tokens=1)
        def new():
            return ContinuousBatchScheduler(FakeKVRuntime(pages=32),
                SimpleNamespace(top_k=1,kv_cache=None),runtime)
        source=[1,2,3]
        s=new();got=s.submit(1,source,sm)
        source[:] = [9]
        self.assertEqual(got.prompt,(1,2,3))
        for obj,want in ((tuple([4,5]),(4,5)),([True,"6"],(1,6)),((str(n) for n in [7,8]),(7,8)),
                         (torch.tensor([2,3],device="cpu"),(2,3)), (range(2,5),(2,3,4))):
            with self.subTest(want=want):
                self.assertEqual(new().submit(1,obj,sm).prompt,want)
        source=[]
        class MutatingInt:
            def __int__(self):source.append("9");return 8
        source.append(MutatingInt())
        self.assertEqual(new().submit(1,source,sm).prompt,(8,9))
        class InputList(list):
            def __iter__(self):
                yield "3"
                yield "2"
        self.assertEqual(new().submit(1,InputList([7]),sm).prompt,(3,2))
        for bad in ([],["x"],[None]):
            r=new()
            with self.assertRaises((ValueError,TypeError)):r.submit(1,bad,sm)
            self.assertFalse(r.requests);self.assertFalse(r.queued)

    def test_close_releases_active_and_queued_then_stops_runtime(self):
        events = []
        runtime = SimpleNamespace(
            device=torch.device("cpu"),
            release_request=lambda request_id: events.append(("release", request_id)),
            close=lambda: events.append(("close",)),
        )
        kv = FakeKVRuntime()
        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=2, kv_cache=None), runtime,
        )
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        scheduler.submit(1, [1], config)
        scheduler.admit()
        scheduler.submit(2, [2], config)
        scheduler.close()
        scheduler.close()
        self.assertEqual(events, [("release", 1), ("close",)])
        self.assertEqual(kv.released, [1])
        self.assertEqual(scheduler.requests[1].status, "cancelled")
        self.assertEqual(scheduler.requests[2].status, "cancelled")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            scheduler.submit(3, [3], config)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            scheduler.step()

    def test_distributed_runtime_hooks_cover_admit_work_release_and_rollback(self):
        events = []

        class DistributedRuntime:
            device = torch.device("cpu")
            fail_admit = False

            def admit_request(self, request_id, capacity):
                events.append(("admit", request_id, capacity))
                if self.fail_admit:
                    raise RuntimeError("remote admission failed")

            def release_request(self, request_id):
                events.append(("release", request_id))

            def run_batch_work_item(self, executor, request_ids, tokens, positions):
                events.append(("work", tuple(request_ids)))
                return BatchSchedulerTest.fake_work(
                    executor, self, request_ids, tokens, positions,
                )

        kv = FakeKVRuntime()
        runtime = DistributedRuntime()
        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=2, kv_cache=None), runtime,
        )
        scheduler.submit(1, [1], SamplingConfig(top_k=1, max_new_tokens=1))
        self.assertEqual(scheduler.step(), {1: 5})
        self.assertEqual(scheduler.requests[1].status, "finished")
        self.assertEqual(events, [
            ("admit", 1, 2), ("work", (1,)), ("release", 1),
        ])
        scheduler.submit(2, [2], SamplingConfig(top_k=1, max_new_tokens=2))
        runtime.fail_admit = True
        with self.assertRaisesRegex(RuntimeError, "remote admission failed"):
            scheduler.admit()
        self.assertEqual(scheduler.requests[2].status, "queued")
        self.assertEqual(kv.released, [1, 2])
        runtime.fail_admit = False
        self.assertEqual(scheduler.admit(), [2])
        scheduler.cancel(2)
        self.assertEqual(events[-2:], [("admit", 2, 3), ("release", 2)])
        self.assertEqual(kv.released, [1, 2, 2])

    def scheduler(self, pages=8, **kwargs):
        kv = FakeKVRuntime(pages)
        executor = SimpleNamespace(top_k=2, kv_cache=None)
        runtime = SimpleNamespace(device=torch.device("cpu"))
        return ContinuousBatchScheduler(kv, executor, runtime, **kwargs), kv

    def test_model_token_and_context_limits_fail_before_admission(self):
        scheduler, kv = self.scheduler()
        scheduler.executor.config = SimpleNamespace(vocab_size=8, max_position_embeddings=4)
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        for prompt in ([8], [-1], [1, 2, 3]):
            with self.assertRaises(ValueError):
                scheduler.submit(len(scheduler.requests) + 1, prompt, config)
        self.assertEqual(scheduler.requests, {})
        self.assertEqual(kv.released, [])
        scheduler.submit(1, [1, 2], config)
        self.assertEqual(len(scheduler.queued), 1)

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

    def test_sixteen_requests_share_one_work_item_when_budget_allows(self):
        scheduler, kv = self.scheduler(pages=32, max_active=16,
                                       max_batch_size=16)
        config = SamplingConfig(top_k=1, max_new_tokens=1)
        for request_id in range(1, 17):
            scheduler.submit(request_id, [1], config)
        calls = []

        def work(executor, runtime, request_ids, tokens, positions):
            calls.append((tuple(request_ids), sum(map(len, tokens))))
            return self.fake_work(executor, runtime, request_ids, tokens, positions)

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            emitted = scheduler.step()
        self.assertEqual(len(emitted), 16)
        self.assertEqual(calls, [(tuple(range(1, 17)), 16)])
        self.assertEqual(len(kv.released), 16)
        small, _ = self.scheduler(pages=1, max_active=16, max_batch_size=16)
        with self.assertRaisesRegex(ValueError, "total KV page budget"):
            small.submit(1, [1, 2, 3], config)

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

    def test_pp_token_budget_splits_legal_batch_without_cancelling_requests(self):
        kv = FakeKVRuntime(pages=16)
        calls = []

        class BudgetedRuntime:
            device = torch.device("cpu")
            max_work_item_tokens = 3
            max_work_item_requests = 2

            def run_batch_work_item(self, executor, request_ids, tokens, positions):
                calls.append((tuple(request_ids), tuple(map(len, tokens))))
                assert sum(map(len, tokens)) <= self.max_work_item_tokens
                assert len(request_ids) <= self.max_work_item_requests
                return BatchSchedulerTest.fake_work(
                    executor, self, request_ids, tokens, positions,
                )

        scheduler = ContinuousBatchScheduler(
            kv, SimpleNamespace(top_k=2, kv_cache=None), BudgetedRuntime(),
            max_active=3, max_batch_size=3, prefill_chunk_tokens=8,
        )
        config = SamplingConfig(top_k=1, max_new_tokens=1)
        scheduler.submit(1, [1, 2, 3, 4, 5], config)
        scheduler.submit(2, [6, 7], config)
        scheduler.submit(3, [8], config)
        for _ in range(8):
            scheduler.step()
            if all(item.status == "finished" for item in scheduler.requests.values()):
                break
        self.assertTrue(all(item.status == "finished"
                            for item in scheduler.requests.values()))
        self.assertEqual(set(kv.released), {1, 2, 3})
        self.assertGreater(len(calls), 2)
        self.assertTrue(any(lengths == (2, 1) for _ids, lengths in calls))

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

    def test_partial_cancel_keeps_other_request_running(self):
        scheduler, kv = self.scheduler()
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        scheduler.submit(1, [1], config)
        scheduler.submit(2, [2], config)
        self.assertEqual(scheduler.admit(), [1, 2])
        scheduler.cancel(1)
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=self.fake_work):
            self.assertEqual(scheduler.step(), {2: 5})
            self.assertEqual(scheduler.step(), {2: 5})
        self.assertEqual(scheduler.requests[1].status, "cancelled")
        self.assertEqual(scheduler.requests[2].status, "finished")
        self.assertEqual(kv.released, [1, 2])

    def test_sampling_failure_cancels_selected_request(self):
        scheduler, kv = self.scheduler()
        scheduler.submit(1, [1], SamplingConfig(top_k=1, max_new_tokens=2))
        with patch.object(
            batch_scheduler, "run_batch_work_item", side_effect=self.fake_work
        ), patch.object(
            batch_scheduler, "select_next_token", side_effect=RuntimeError("sample failed")
        ), self.assertRaisesRegex(RuntimeError, "sample failed"):
            scheduler.step()
        self.assertEqual(scheduler.requests[1].status, "cancelled")
        self.assertEqual(kv.released, [1])

    def test_eos_and_seed_are_per_request(self):
        scheduler, kv = self.scheduler()
        config = SamplingConfig(top_k=2, max_new_tokens=3)
        scheduler.submit(1, [1], config, eos_token_ids=(5,), seed=7)
        scheduler.submit(2, [2], config, eos_token_ids=(), seed=7)
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=self.fake_work):
            first = scheduler.step()
        self.assertEqual(first[1], first[2])
        self.assertEqual(first[1], 5)
        self.assertEqual(scheduler.requests[1].status, "finished")
        self.assertEqual(scheduler.requests[2].status, "active")
        self.assertEqual(scheduler.requests[1].generator.initial_seed(), 7)
        self.assertEqual(scheduler.requests[2].generator.initial_seed(), 7)

        random_scheduler, _ = self.scheduler()
        random_config = SamplingConfig(top_k=2, max_new_tokens=2, temperature=1.0)
        random_scheduler.submit(3, [3], random_config, seed=11)
        random_scheduler.submit(4, [4], random_config, seed=11)
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=self.fake_work):
            sampled = random_scheduler.step()
        self.assertEqual(sampled[3], sampled[4])


if __name__ == "__main__":
    unittest.main()
