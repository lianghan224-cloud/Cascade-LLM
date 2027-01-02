"""Independent Alpha service regressions using real scheduling and fake CPU work."""

from threading import Barrier, Event, Thread, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig, batch_scheduler
from layer_streaming.service import StreamingBatchService
from layer_streaming.timing import GenerationTiming
from tests import test_batch_scheduler as fixtures


def fixture(tokenizer=None, **service_options):
    kv = fixtures.FakeKVRuntime(pages=64)
    remote, closed, work = [], [], []
    runtime = SimpleNamespace(
        device=torch.device("cpu"), release_request=remote.append,
        close=lambda: closed.append(True),
    )
    scheduler = ContinuousBatchScheduler(kv, SimpleNamespace(top_k=2, kv_cache=None), runtime)
    service = StreamingBatchService(scheduler, tokenizer, **service_options)

    def execute(executor, runtime, ids, tokens, positions):
        work.append(tuple(ids))
        result = fixtures.BatchSchedulerTest.fake_work(executor, runtime, ids, tokens, positions)
        return {rid: (logits, candidates + rid) for rid, (logits, candidates) in result.items()}

    return service, kv, remote, closed, work, execute


def submit(service, rid, count=1):
    request = service.submit(rid, [1], sampling=SamplingConfig(top_k=1, max_new_tokens=count))
    return request, service.streams[rid]


def drain(queue):
    return [item[0] for item in list(queue.queue)]


class BrokenTokenizer:
    def decode(self, tokens, **kwargs):
        if tokens[0] == 6:
            raise RuntimeError("decode poison")
        return "healthy"


class AlphaServiceRegressionTest(unittest.TestCase):
    def test_waiting_cancellation_precedes_next_decode(self):
        for method in ("release_stream", "cancel"):
            with self.subTest(method=method):
                svc, kv, remote, _, work, execute = fixture()
                _, first = submit(svc, 1, 3)
                _, second = submit(svc, 2, 2)
                lock, waiting = svc.lock, Event()
                errors = []

                def disconnect():
                    try:
                        getattr(svc, method)(1)
                    except Exception as error:
                        errors.append(error)

                waiter = Thread(target=disconnect)

                class ObservedLock:
                    def __enter__(self):
                        if current_thread() is waiter:
                            waiting.set()
                        return lock.__enter__()

                    def __exit__(self, *args):
                        return lock.__exit__(*args)

                try:
                    with (patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute),
                          patch.object(svc, "lock", ObservedLock())):
                        # Force the legal RLock schedule where the pump owner
                        # repeatedly wins the lock ahead of a blocked consumer.
                        with lock:
                            svc.pump()
                            waiter.start()
                            self.assertTrue(waiting.wait(2))
                            svc.pump()
                            svc.pump()
                        waiter.join(timeout=2)
                        self.assertFalse(waiter.is_alive())
                        self.assertFalse(errors)
                        svc.pump()
                    self.assertEqual(work, [(1, 2), (2,)])
                    self.assertEqual(drain(first), ["token", "done"])
                    self.assertEqual(first.queue[-1][1]["status"], "cancelled")
                    self.assertEqual(drain(second), ["token", "token", "done"])
                    self.assertEqual(second.queue[-1][1]["status"], "finished")
                    svc.release_stream(1)
                    svc.release_stream(2, cancel=False)
                    self.assertCountEqual(svc.scheduler.recent, [(1, "cancelled"), (2, "finished")])
                    self.assertCountEqual(kv.released, [1, 2])
                    self.assertCountEqual(remote, [1, 2])
                    self.assertFalse(svc.streams)
                finally:
                    svc.close()

    def test_timing_callback_disconnect_retires_once(self):
        timing = GenerationTiming({})
        timing.ready()
        svc, kv, remote, _, work, execute = fixture(
            timing=timing, timing_sink=lambda rid, record: svc.release_stream(rid))
        _, queue = submit(svc, 1, 3)
        try:
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
                svc.pump()
                svc.release_stream(1)
            self.assertEqual(work, [(1,)])
            self.assertEqual(drain(queue), ["token", "done"])
            self.assertEqual(list(svc.scheduler.recent), [(1, "cancelled")])
            self.assertEqual(kv.released, [1])
            self.assertEqual(remote, [1])
            self.assertFalse(svc.streams)
            self.assertFalse(svc.completed)
            self.assertTrue(svc.is_ready())
        finally:
            svc.close()

    def test_timing_callback_detach_preserves_terminal_delivery(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                timing = GenerationTiming({})
                timing.ready()

                def sink(rid, record):
                    svc.release_stream(rid)
                    if fail:
                        raise RuntimeError("sink failed after detach")

                svc, kv, remote, _, work, execute = fixture(timing=timing, timing_sink=sink)
                _, queue = submit(svc, 1)
                try:
                    with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
                        svc.pump()
                    self.assertEqual(work, [(1,)])
                    self.assertEqual(drain(queue), ["token", "error" if fail else "done"])
                    if fail:
                        self.assertIn("sink failed after detach", queue.queue[-1][1]["error"])
                    else:
                        self.assertEqual(queue.queue[-1][1]["status"], "finished")
                    self.assertEqual(list(svc.scheduler.recent), [(1, "finished")])
                    self.assertEqual(kv.released, [1])
                    self.assertEqual(remote, [1])
                    self.assertFalse(svc.streams)
                    self.assertFalse(svc.completed)
                    self.assertEqual(svc.is_ready(), not fail)
                finally:
                    svc.close()

    def test_close_retries_only_unfinished_resource_stages(self):
        svc, kv, remote, closed, _, _ = fixture()
        submit(svc, 1)
        submit(svc, 2)
        scheduler = svc.scheduler
        scheduler.admit()
        with patch.object(kv, "quiesce", side_effect=[RuntimeError("quiesce fault"), None, None]):
            with self.assertRaises(RuntimeError):
                scheduler.close()
            self.assertNotIn(1, kv.released)
            self.assertIn(2, kv.released)
            with self.assertRaises(RuntimeError):
                submit(svc, 3)
            scheduler.close()
            scheduler.close()
        self.assertCountEqual(kv.released, [1, 2])
        self.assertCountEqual(remote, [1, 2])
        self.assertEqual(closed, [True])
        self.assertFalse(scheduler.active)

    def test_unproven_remote_release_never_replays_or_returns_pages(self):
        svc, kv, remote, closed, work, execute = fixture()
        submit(svc, 1)
        submit(svc, 2)
        scheduler = svc.scheduler
        scheduler.admit()

        def ambiguous(rid):
            remote.append(rid)
            raise RuntimeError("release acknowledgement lost")

        with patch.object(scheduler.model_runtime, "release_request", side_effect=ambiguous):
            with self.assertRaises(RuntimeError):
                scheduler.cancel(1)
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    scheduler.close()
        self.assertEqual(remote, [1])
        self.assertEqual(kv.released, [])
        self.assertEqual(closed, [])
        self.assertFalse(work)
        self.assertIsNotNone(scheduler.requests[1].state)
        self.assertIsNotNone(scheduler.requests[2].state)

    def test_disconnect_retains_retry_after_quiesce_failure(self):
        svc, kv, remote, _, work, execute = fixture()
        _, original = submit(svc, 1)
        _, healthy = submit(svc, 2)
        svc.scheduler.admit()
        with patch.object(kv, "quiesce", side_effect=RuntimeError("still unsafe")):
            for _ in range(2):
                try:
                    svc.release_stream(1)
                except RuntimeError:
                    pass
            self.assertNotIn(1, kv.released)
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
            svc.pump()
        svc.close()
        self.assertEqual(work, [(2,)])
        self.assertEqual(drain(healthy), ["token", "done"])
        self.assertLessEqual(len(drain(original)), 1)
        self.assertCountEqual(kv.released, [1, 2])
        self.assertCountEqual(remote, [1, 2])

    def test_background_retries_detached_cleanup_only_after_quiesce(self):
        svc, kv, remote, _, work, _ = fixture()
        submit(svc, 1)
        svc.scheduler.admit()
        done = Event()
        real_release = kv.release

        def release(state):
            real_release(state)
            done.set()

        try:
            with patch.object(kv, "release", side_effect=release), patch.object(
                kv, "quiesce", side_effect=[RuntimeError("unproven"), None],
            ):
                try:
                    svc.release_stream(1)
                except RuntimeError:
                    pass
                self.assertFalse(kv.released)
                self.assertFalse(remote)
                svc._start_background()
                self.assertTrue(done.wait(2))
            self.assertEqual(kv.released, [1])
            self.assertEqual(remote, [1])
            self.assertFalse(work)
        finally:
            svc.close()

    def test_parallel_cancel_releases_once(self):
        svc, kv, remote, _, _, _ = fixture()
        _, queue = submit(svc, 1)
        svc.scheduler.admit()
        start = Barrier(3)
        failures = []

        def cancel():
            try:
                start.wait(timeout=2)
                svc.cancel(1)
            except Exception as error:
                failures.append(error)

        threads = [Thread(target=cancel, daemon=True) for _ in range(2)]
        for thread in threads:
            thread.start()
        start.wait(timeout=2)
        for thread in threads:
            thread.join(2)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertFalse(failures)
        self.assertEqual(drain(queue), ["done"])
        self.assertEqual(kv.released, [1])
        self.assertEqual(remote, [1])
        svc.close()

    def test_decode_fault_does_not_discard_peer_tokens_or_replay_step(self):
        svc, kv, remote, _, work, execute = fixture(BrokenTokenizer())
        _, poisoned = submit(svc, 1, 2)
        _, healthy = submit(svc, 2, 2)
        try:
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
                svc.pump()
                svc.pump()
            self.assertEqual(drain(poisoned), ["error"])
            self.assertEqual(drain(healthy), ["token", "token", "done"])
            self.assertEqual(work, [(1, 2), (2,)])
            self.assertCountEqual(kv.released, [1, 2])
            self.assertCountEqual(remote, [1, 2])
        finally:
            svc.close()

    def test_timing_sink_fault_never_erases_or_repeats_committed_model_work(self):
        timing = GenerationTiming({})
        timing.ready()
        calls = []
        def sink(rid, record):
            calls.append(rid)
            if rid == 1:
                raise RuntimeError("sink poison")

        svc, kv, _, _, work, execute = fixture(timing=timing, timing_sink=sink)
        _, first = submit(svc, 1)
        _, second = submit(svc, 2)
        try:
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
                svc.pump()
                svc.pump()
            self.assertEqual(work, [(1, 2)])
            self.assertEqual(drain(first), ["token", "error"])
            self.assertEqual(drain(second), ["token", "error"])
            self.assertEqual(calls, [1])
            self.assertFalse(svc.is_ready())
            self.assertCountEqual(kv.released, [1, 2])
        finally:
            svc.close()

    def test_unexpected_background_failure_wakes_all_waiters(self):
        svc, kv, _, _, work, execute = fixture()
        _, first = submit(svc, 1, 2)
        _, second = submit(svc, 2, 2)
        try:
            # Inject outside pump's scheduler-step error handler.
            with patch.object(svc, "pump", side_effect=RuntimeError("pump poison")):
                svc._start_background()
                for queue in (first, second):
                    event, payload = queue.get(timeout=2)
                    self.assertEqual(event, "error")
                    self.assertIn("pump poison", payload["error"])
                    self.assertTrue(queue.empty())
            self.assertFalse(svc.is_ready())
            # _fail_pending_streams deliberately wakes readers before cancelling owners.
            # A terminal SSE error is not a completion barrier for scheduler cleanup.
            worker = svc._pump_thread
            if worker is not None:
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
            self.assertFalse(work)
            self.assertFalse(svc.scheduler.active)
            self.assertFalse(svc.scheduler.queued)
        finally:
            svc.close()


    def test_full_buffer_remote_failure_wakes_other_streams_without_replay(self):
        svc, kv, remote, _, work, execute = fixture(max_pending_events=2)
        _, first = submit(svc, 1, 4)
        _, second = submit(svc, 2, 4)

        def ambiguous(rid):
            remote.append(rid)
            raise RuntimeError("release acknowledgement lost")

        with patch.object(svc.scheduler.model_runtime, "release_request", side_effect=ambiguous):
            with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
                for _ in range(4):
                    svc.pump()
        self.assertEqual(work, [(1, 2)] * 3)
        self.assertEqual(drain(first), ["error"])
        self.assertEqual(drain(second), ["error"])
        self.assertFalse(svc.is_ready())
        self.assertEqual(remote, [1])
        self.assertFalse(kv.released)

    def test_rank_failure_cancels_unselected_requests_without_harming_other_replica(self):
        from tests.test_data_parallel import DataParallelTest

        pool, kv = DataParallelTest().replicas()
        pool.replicas[0].max_batch_size = 1
        pool.replicas[0].max_active = 2
        svc = StreamingBatchService(pool)
        queues = {rid: submit(svc, rid)[1] for rid in range(1, 6)}
        selected = []

        def execute(executor, runtime, ids, tokens, positions):
            selected.append(tuple(ids))
            if 1 in ids:
                raise RuntimeError("rank zero failure")
            return fixtures.BatchSchedulerTest.fake_work(executor, runtime, ids, tokens, positions)

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=execute):
            svc.pump()
        self.assertEqual(selected, [(1,), (2, 4)])
        for rid in (1, 3, 5):
            self.assertEqual(drain(queues[rid]), ["error"])
        for rid in (2, 4):
            self.assertEqual(drain(queues[rid]), ["token", "done"])
        self.assertTrue(svc.is_ready())
        self.assertCountEqual(kv[0].released, [1, 3])
        for rid in queues:
            svc.release_stream(rid)
        self.assertFalse(pool.owners)
