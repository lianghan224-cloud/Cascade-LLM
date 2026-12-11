import threading
import time
import unittest
from unittest import mock

import torch

from layer_streaming.kv.errors import KVCapacityError, KVLifecycleError
from layer_streaming.kv.fence import KVOperationFence
from layer_streaming.kv.page_pool import KVPagePoolV1
from layer_streaming.kv.stores import (
    ActiveTierCoordinator,
    GPUHotKVCache,
    PinnedCPUKVStore,
)


def _cpu_factory(shape, **kwargs):
    return torch.empty(shape, dtype=kwargs["dtype"], device="cpu")


class _ControlledEvent:
    def __init__(self):
        self.ready = threading.Event()
        self.started = threading.Event()

    def synchronize(self):
        self.started.set()
        if not self.ready.wait(2.0):
            raise TimeoutError("controlled Active Tier event timed out")


class _FailingEvent:
    def synchronize(self):
        raise RuntimeError("injected hot-cache execution event failure")


class ActiveTierCoordinatorTest(unittest.TestCase):
    def test_unsubmitted_wave_abort_requires_no_exposed_views(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "abort", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="abort")
        wave.abort_unsubmitted()
        wave.abort_unsubmitted()
        with self.assertRaisesRegex(KVLifecycleError, "cancelled"):
            wave.submit_close()
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        exposed = coordinator.acquire_wave((key,), request_id="exposed")
        exposed.layer_pages(0)
        with self.assertRaisesRegex(KVLifecycleError, "may have device work"):
            exposed.abort_unsubmitted()
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        exposed.close()
        coordinator.close()
        hot.close()
        cpu.close()

    def test_two_waves_close_same_page_concurrently(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "shared-close", handles[0], 1, 3)
        waves = tuple(coordinator.acquire_wave((key,), request_id=str(i)) for i in range(2))
        barrier = threading.Barrier(3)
        errors = []

        def close_wave(wave):
            try:
                barrier.wait(timeout=2)
                wave.close()
            except BaseException as error:
                errors.append(error)

        workers = tuple(threading.Thread(target=close_wave, args=(wave,)) for wave in waves)
        for worker in workers:
            worker.start()
        barrier.wait(timeout=2)
        for worker in workers:
            worker.join(2)
        self.assertTrue(all(not worker.is_alive() for worker in workers))
        self.assertEqual(errors, [])
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        self.assertEqual(hot._slots[0].selected_count, 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_one_failed_wave_does_not_release_another_waves_tokens(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "shared-failure", handles[0], 1, 3)
        failed = coordinator.acquire_wave((key,), request_id="failed")
        healthy = coordinator.acquire_wave((key,), request_id="healthy")
        failed_token = failed.pin_records[0].pool_token
        original = pool.release_compute_token

        def fail_one(token):
            if token is failed_token:
                raise RuntimeError("one wave release failed")
            return original(token)

        with mock.patch.object(pool, "release_compute_token", side_effect=fail_one):
            with self.assertRaisesRegex(RuntimeError, "one wave release failed"):
                failed.close()
            healthy.close()
            self.assertEqual(pool.compute_token_state(failed_token), "acquired")
            self.assertEqual(pool.compute_token_state(healthy.pin_records[0].pool_token),
                             "released")
            self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        coordinator.close()
        self.assertEqual(pool.compute_token_state(failed_token), "released")
        hot.close()
        cpu.close()

    def test_submit_failure_then_coordinator_close_retries_same_wave(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "retry", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="retry")
        with mock.patch.object(coordinator._executor, "submit",
                               side_effect=RuntimeError("enqueue failed")):
            with self.assertRaisesRegex(RuntimeError, "enqueue failed"):
                wave.submit_close()
        self.assertIn(id(wave), coordinator._waves)
        self.assertEqual(len(coordinator._operations), 0)
        coordinator.close()
        self.assertTrue(coordinator._closed)
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        hot.close()
        cpu.close()

    def test_submit_close_races_coordinator_close_without_duplicate_release(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "submit-race", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="submit-race")
        entered = threading.Event()
        proceed = threading.Event()
        errors = []
        original = coordinator._record_compute_event

        def pause_record():
            entered.set()
            if not proceed.wait(2):
                raise TimeoutError("record barrier")
            return original()

        def submit():
            try:
                wave.submit_close()
            except BaseException as error:
                errors.append(error)

        def close():
            try:
                coordinator.close()
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(coordinator, "_record_compute_event", side_effect=pause_record):
            submitter = threading.Thread(target=submit)
            submitter.start()
            self.assertTrue(entered.wait(1))
            closer = threading.Thread(target=close)
            closer.start()
            proceed.set()
            submitter.join(2)
            closer.join(2)
        self.assertFalse(submitter.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(coordinator._closed)
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        hot.close()
        cpu.close()

    def test_close_during_acquire_keeps_executor_and_rejects_new_wave(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "race", handles[0], 1, 3)
        entered = threading.Event()
        proceed = threading.Event()
        waves = []
        errors = []
        original = hot.acquire_compute_token

        def pause_hot(*args, **kwargs):
            entered.set()
            if not proceed.wait(2):
                raise TimeoutError("acquire barrier")
            return original(*args, **kwargs)

        def acquire():
            try:
                waves.append(coordinator.acquire_wave((key,), request_id="racing"))
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(hot, "acquire_compute_token", side_effect=pause_hot):
            worker = threading.Thread(target=acquire)
            worker.start()
            self.assertTrue(entered.wait(1))
            try:
                with self.assertRaisesRegex(KVLifecycleError, "acquisition"):
                    coordinator.close()
                self.assertFalse(coordinator._closed)
                with self.assertRaisesRegex(KVLifecycleError, "closing"):
                    coordinator.acquire_wave((), request_id="late")
            finally:
                proceed.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(waves), 1)
        waves[0].close()
        coordinator.close()
        self.assertTrue(coordinator._closed)
        hot.close()
        cpu.close()

    def test_lost_unexposed_wave_is_recovered_at_close(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "lost", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="lost")
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        del wave
        coordinator.close()
        self.assertTrue(coordinator._closed)
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        self.assertEqual(hot._slots[0].selected_count, 0)
        hot.close()
        cpu.close()

    def test_two_concurrent_close_calls_are_serialized(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "close", handles[0], 1, 3)
        entered = threading.Event()
        proceed = threading.Event()
        errors = []
        original = coordinator.unregister_page

        def pause_unregister(*args, **kwargs):
            entered.set()
            if not proceed.wait(2):
                raise TimeoutError("close barrier")
            return original(*args, **kwargs)

        def close_once():
            try:
                coordinator.close()
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(coordinator, "unregister_page", side_effect=pause_unregister):
            worker = threading.Thread(target=close_once)
            worker.start()
            self.assertTrue(entered.wait(1))
            try:
                with self.assertRaisesRegex(KVLifecycleError, "in progress"):
                    coordinator.close()
            finally:
                proceed.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(coordinator._closed)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_wave_submit_failure_before_enqueue_keeps_retryable_tokens(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "submit", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="before-submit")
        with mock.patch.object(coordinator._executor, "submit",
                               side_effect=RuntimeError("before enqueue")):
            with self.assertRaisesRegex(RuntimeError, "before enqueue"):
                wave.submit_close()
        self.assertEqual(len(coordinator._operations), 0)
        self.assertEqual(pool.compute_token_state(wave.pin_records[0].pool_token),
                         "acquired")
        wave.close()
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_wave_submit_post_enqueue_error_does_not_duplicate_worker(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "submit", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="after-submit")
        blocker = threading.Event()
        occupying = tuple(coordinator._executor.submit(blocker.wait) for _ in range(2))
        original_submit = coordinator._executor.submit
        original_finish = coordinator._finish_attention_release
        finished = []

        def submit_then_raise(*args, **kwargs):
            original_submit(*args, **kwargs)
            raise RuntimeError("after enqueue")

        def finish_once(*args):
            finished.append(1)
            return original_finish(*args)

        try:
            with mock.patch.object(coordinator, "_finish_attention_release",
                                   side_effect=finish_once):
                with mock.patch.object(coordinator._executor, "submit",
                                       side_effect=submit_then_raise):
                    with self.assertRaisesRegex(RuntimeError, "after enqueue"):
                        wave.submit_close()
                self.assertEqual(len(coordinator._operations), 0)
                self.assertEqual(pool.compute_token_state(
                    wave.pin_records[0].pool_token), "acquired")
                fence = wave.submit_close()
                self.assertEqual(len(coordinator._operations), 1)
                blocker.set()
                for item in occupying:
                    item.result(timeout=2)
                fence.wait(timeout_seconds=2)
            self.assertEqual(finished, [1])
            self.assertEqual(len(coordinator._operations), 0)
            self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
            coordinator.close()
            hot.close()
            cpu.close()
        finally:
            blocker.set()

    def test_page_pin_precedes_hot_acquire_and_blocks_release_and_eviction(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "ordered", handles[0], 1, 3)
        entered = threading.Event()
        proceed = threading.Event()
        wave_result = []
        errors = []
        original = hot.acquire_compute_token

        def pause_hot(*args, **kwargs):
            entered.set()
            if not proceed.wait(2):
                raise TimeoutError("hot acquire barrier")
            return original(*args, **kwargs)

        def acquire():
            try:
                wave_result.append(coordinator.acquire_wave((key,), request_id="ordered"))
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(hot, "acquire_compute_token", side_effect=pause_hot):
            worker = threading.Thread(target=acquire)
            worker.start()
            self.assertTrue(entered.wait(1))
            try:
                self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
                with self.assertRaisesRegex(KVLifecycleError, "pinned"):
                    pool.release(handles[0])
                with self.assertRaisesRegex(KVLifecycleError, "page_pinned"):
                    hot.release_gpu(key, require_cpu_replica=False)
            finally:
                proceed.set()
                worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(len(wave_result), 1)
        wave_result[0].close()
        coordinator.close()
        hot.close()
        cpu.close()

    def test_failed_hot_acquire_recovers_post_release_exception(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 3)
        original = pool.release_compute_token
        releases = []

        def release_then_raise(token):
            releases.append(token)
            original(token)
            raise RuntimeError("after pool release")

        with mock.patch.object(hot, "acquire_compute_token",
                               side_effect=RuntimeError("hot acquire failed")):
            with mock.patch.object(pool, "release_compute_token",
                                   side_effect=release_then_raise):
                with self.assertRaisesRegex(RuntimeError, "hot acquire failed"):
                    coordinator.acquire_wave((key,), request_id="post-release")
        self.assertEqual(len(releases), 1)
        self.assertEqual(pool.compute_token_state(releases[0]), "released")
        self.assertIn("post-release", coordinator._groups)
        coordinator.close()
        self.assertEqual(len(releases), 1)
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        hot.close()
        cpu.close()

    def test_two_waves_concurrently_acquire_one_page(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "shared", handles[0], 1, 3)
        start = threading.Barrier(3)
        waves = []
        errors = []

        def acquire(request_id):
            try:
                start.wait(timeout=2)
                waves.append(coordinator.acquire_wave((key,), request_id=request_id))
            except BaseException as error:
                errors.append(error)

        workers = [threading.Thread(target=acquire, args=(str(index),))
                   for index in range(2)]
        for worker in workers:
            worker.start()
        start.wait(timeout=2)
        for worker in workers:
            worker.join(2)
        self.assertFalse(any(worker.is_alive() for worker in workers))
        self.assertEqual(errors, [])
        self.assertEqual(len(waves), 2)
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 2)
        self.assertEqual(hot._slots[0].inflight_compute, 2)
        for wave in waves:
            wave.close()
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        coordinator.close()
        hot.close()
        cpu.close()


    def test_wave_tokens_are_independent_for_shared_page(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "shared", handles[0], 1, 3)
        first = coordinator.acquire_wave((key,), request_id="first")
        second = coordinator.acquire_wave((key,), request_id="second")
        a, b = first.pin_records[0], second.pin_records[0]
        self.assertIsNot(a.hot_token, b.hot_token)
        self.assertIsNot(a.pool_token, b.pool_token)
        first.close()
        self.assertEqual(pool.compute_token_state(a.pool_token), "released")
        self.assertEqual(pool.compute_token_state(b.pool_token), "acquired")
        self.assertEqual(hot.compute_token_state(a.hot_token), "released")
        self.assertEqual(hot.compute_token_state(b.hot_token), "acquired")
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        second.close()
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        self.assertEqual(hot._slots[b.hot_token.resource_id].selected_count, 0)
        first.close()
        second.close()
        coordinator.close()
        coordinator.close()
        hot.close()
        cpu.close()

    def test_compute_token_generation_mismatch_is_unknown(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 3)
        wave = coordinator.acquire_wave((key,), request_id="identity")
        record = wave.pin_records[0]
        for resource, token in ((pool, record.pool_token), (hot, record.hot_token)):
            original = token.generation
            token.generation += 1
            self.assertEqual(resource.compute_token_state(token), "unknown")
            with self.assertRaisesRegex(KVLifecycleError, "unknown"):
                resource.release_compute_token(token)
            token.generation = original
            self.assertEqual(resource.compute_token_state(token), "acquired")
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        self.assertEqual(hot._slots[0].selected_count, 1)
        wave.close()
        coordinator.close()
        hot.close()
        cpu.close()

    def test_released_token_cannot_unpin_reused_hot_slot(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=2, gpu_pages=1)
        first_key, _ = self.populate_gpu(coordinator, hot, "first", handles[0], 1, 2)
        wave = coordinator.acquire_wave((first_key,), request_id="first-wave")
        old_token = wave.pin_records[0].hot_token
        wave.close()
        coordinator.unregister_page(first_key)
        next_key, _ = self.populate_gpu(coordinator, hot, "second", handles[1], 2, 3)
        next_wave = coordinator.acquire_wave((next_key,), request_id="second-wave")
        self.assertGreater(next_wave.pin_records[0].hot_token.generation,
                           old_token.generation)
        self.assertEqual(hot.compute_token_state(old_token), "released")
        hot.release_compute_token(old_token)
        self.assertEqual(hot.compute_token_state(next_wave.pin_records[0].hot_token),
                         "acquired")
        self.assertEqual(hot._slots[0].inflight_compute, 1)
        next_wave.close()
        coordinator.close()
        hot.close()
        cpu.close()

    def test_three_page_wave_retries_only_failed_token(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=3, gpu_pages=3)
        keys = tuple(self.populate_gpu(coordinator, hot, str(i), handles[i], i + 1, i)[0]
                     for i in range(3))
        wave = coordinator.acquire_wave(keys, request_id="three")
        records = wave.pin_records
        original = pool.release_compute_token
        calls = []

        def fail_last(token):
            calls.append(token)
            if token is records[2].pool_token and calls.count(token) == 1:
                raise RuntimeError("third pin release")
            return original(token)

        with mock.patch.object(pool, "release_compute_token", side_effect=fail_last):
            with self.assertRaisesRegex(RuntimeError, "third pin release"):
                wave.close()
            self.assertEqual(pool.compute_token_state(records[2].pool_token), "acquired")
            for record in records[:2]:
                self.assertEqual(pool.compute_token_state(record.pool_token), "released")
            wave.close()
        self.assertEqual(calls.count(records[0].pool_token), 1)
        self.assertEqual(calls.count(records[1].pool_token), 1)
        self.assertEqual(calls.count(records[2].pool_token), 2)
        self.assertEqual(sum(item.inflight_compute for item in pool.descriptors), 0)
        self.assertEqual(sum(slot.selected_count for slot in hot._slots), 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_wave_partial_acquire_recovers_on_close(self):
        for rollback_fails in (False, True):
            with self.subTest(rollback_fails=rollback_fails):
                coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
                key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 4)
                original_release = pool.release_compute_token
                release_calls = []

                def fail_rollback(token):
                    release_calls.append(token)
                    if rollback_fails and len(release_calls) == 1:
                        raise RuntimeError("rollback failure")
                    return original_release(token)

                with mock.patch.object(hot, "acquire_compute_token",
                                       side_effect=RuntimeError("hot acquire failure")):
                    with mock.patch.object(pool, "release_compute_token",
                                           side_effect=fail_rollback):
                        with self.assertRaisesRegex(RuntimeError, "hot acquire failure"):
                            coordinator.acquire_wave((key,), request_id="failed")
                self.assertEqual(sum(item.inflight_compute for item in pool.descriptors),
                                 int(rollback_fails))
                if rollback_fails:
                    self.assertIn("failed", coordinator._groups)
                self.assertEqual(hot._slots[0].selected_count, 0)
                coordinator.close()
                self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
                hot.close()
                cpu.close()

    def test_wave_partial_acquire_after_pool_pin_can_roll_back(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 4)
        original = pool.acquire_compute_token

        def acquire_then_raise(*args):
            original(*args)
            raise RuntimeError("after pool pin")

        with mock.patch.object(pool, "acquire_compute_token", side_effect=acquire_then_raise):
            with self.assertRaisesRegex(RuntimeError, "after pool pin"):
                coordinator.acquire_wave((key,), request_id="failed")
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        self.assertEqual(hot._slots[0].inflight_compute, 0)
        self.assertEqual(hot._slots[0].selected_count, 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_coordinator_close_retries_wave_pin_cleanup(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 4)
        wave = coordinator.acquire_wave((key,), request_id="close-retry")
        token = wave.pin_records[0].pool_token
        original = pool.release_compute_token
        blocked = True

        def release(token_arg):
            if blocked:
                raise RuntimeError("pin cleanup blocked")
            return original(token_arg)

        with mock.patch.object(pool, "release_compute_token", side_effect=release):
            fence = wave.submit_close()
            with self.assertRaisesRegex(RuntimeError, "pin cleanup blocked"):
                fence.wait(timeout_seconds=2)
            with self.assertRaises(Exception):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertEqual(pool.compute_token_state(token), "acquired")
            self.assertIn(key, coordinator._registered)
            blocked = False
            coordinator.close()
        self.assertTrue(coordinator._closed)
        self.assertEqual(pool.compute_token_state(token), "released")
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        hot.close()
        cpu.close()

    def test_close_waits_for_unsubmitted_wave_without_stopping_executor(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
        key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 4)
        wave = coordinator.acquire_wave((key,), request_id="open-wave")
        wave.layer_pages(0)
        with self.assertRaisesRegex(KVLifecycleError, "unsubmitted attention wave"):
            coordinator.close()
        self.assertFalse(coordinator._closed)
        self.assertEqual(pool.compute_token_state(wave.pin_records[0].pool_token), "acquired")
        wave.close()
        coordinator.close()
        self.assertTrue(coordinator._closed)
        hot.close()
        cpu.close()

    def test_wave_release_faults_resume_each_resource_step(self):
        for target in ("pool", "hot_pin", "selected"):
            for after in (False, True):
                with self.subTest(target=target, after=after):
                    coordinator, hot, cpu, pool, handles = self.make_fixture(page_count=1, gpu_pages=1)
                    key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 5)
                    wave = coordinator.acquire_wave((key,), request_id="fault")
                    record = wave.pin_records[0]
                    obj, method = {
                        "pool": (pool, "release_compute_token"),
                        "hot_pin": (hot, "_release_token_pin"),
                        "selected": (hot, "_release_token_selection"),
                    }[target]
                    original = getattr(obj, method)
                    calls = []

                    def inject(*args):
                        calls.append(1)
                        if len(calls) == 1 and not after:
                            raise RuntimeError("release fault")
                        result = original(*args)
                        if len(calls) == 1 and after:
                            raise RuntimeError("release fault")
                        return result

                    with mock.patch.object(obj, method, side_effect=inject):
                        with self.assertRaisesRegex(RuntimeError, "release fault"):
                            wave.close()
                        wave.close()
                    self.assertEqual(pool.compute_token_state(record.pool_token), "released")
                    self.assertEqual(hot.compute_token_state(record.hot_token), "released")
                    self.assertEqual(sum(item.inflight_compute for item in pool.descriptors), 0)
                    self.assertEqual(hot._slots[0].selected_count, 0)
                    coordinator.close()
                    hot.close()
                    cpu.close()

    def test_failed_wave_group_cleanup_stays_registered_for_close_retry(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        group = coordinator.prefetch_group("wave")
        with mock.patch.object(coordinator, "prefetch_group", return_value=group):
            with mock.patch.object(group, "wait", side_effect=RuntimeError("wave failure")):
                with mock.patch.object(group, "cleanup",
                                       side_effect=RuntimeError("cleanup failure")):
                    with self.assertRaisesRegex(RuntimeError, "wave failure"):
                        coordinator.acquire_wave((), request_id="wave")
        self.assertIn("wave", coordinator._groups)
        self.assertFalse(group._released)
        coordinator.close()
        self.assertTrue(group._released)
        self.assertTrue(coordinator._closed)
        hot.close()
        cpu.close()

    def test_close_retries_guard_abort_before_and_after_release(self):
        for post_commit in (False, True):
            with self.subTest(post_commit=post_commit):
                coordinator, hot, cpu, pool, handles = self.make_fixture(
                    page_count=1, gpu_pages=1
                )
                guard = coordinator.begin_hot_cache_execution(request_id="guard")
                original = hot.end_execution_guard
                calls = []

                def fail_once(token):
                    calls.append(token)
                    if len(calls) == 1:
                        if post_commit:
                            original(token)
                        raise RuntimeError("guard cleanup failure")
                    return original(token)

                with mock.patch.object(hot, "end_execution_guard", side_effect=fail_once):
                    with self.assertRaisesRegex(RuntimeError, "guard cleanup failure"):
                        coordinator.close()
                    self.assertFalse(coordinator._closed)
                    self.assertEqual(hot.active_execution_guards, int(not post_commit))
                    coordinator.close()
                self.assertTrue(guard.closed)
                self.assertEqual(len(calls), 1 if post_commit else 2)
                self.assertEqual(hot.active_execution_guards, 0)
                coordinator.close()
                hot.close()
                cpu.close()

    def test_close_retries_failed_async_guard_cleanup(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        guard = coordinator.begin_hot_cache_execution(request_id="async")
        original = hot.end_execution_guard
        calls = []

        def fail_once(token):
            calls.append(token)
            if len(calls) == 1:
                raise RuntimeError("async guard cleanup failure")
            return original(token)

        with mock.patch.object(hot, "end_execution_guard", side_effect=fail_once):
            fence = guard.submit_close()
            with self.assertRaisesRegex(RuntimeError, "async guard cleanup failure"):
                fence.wait(timeout_seconds=2.0)
            self.assertEqual(hot.active_execution_guards, 1)
            self.assertIn(guard.token, coordinator._execution_guards)
            self.assertIn(fence.operation_id, coordinator._operations)
            with self.assertRaises(Exception):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertEqual(hot.active_execution_guards, 0)
            coordinator.close()
        self.assertTrue(guard.closed)
        self.assertEqual(coordinator.stats()["pending_tier_operations"], 0)
        hot.close()
        cpu.close()

    def test_close_retries_async_guard_post_release_error(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        guard = coordinator.begin_hot_cache_execution(request_id="async-post")
        original = hot.end_execution_guard
        calls = []

        def release_then_raise(token):
            calls.append(token)
            original(token)
            raise RuntimeError("guard post-release failure")

        with mock.patch.object(hot, "end_execution_guard",
                               side_effect=release_then_raise):
            fence = guard.submit_close()
            with self.assertRaisesRegex(RuntimeError, "guard post-release failure"):
                fence.wait(timeout_seconds=2.0)
            self.assertEqual(hot.active_execution_guards, 0)
            self.assertIn(fence.operation_id, coordinator._operations)
            with self.assertRaisesRegex(RuntimeError, "guard post-release failure"):
                coordinator.close()
            coordinator.close()
        self.assertEqual(len(calls), 1)
        self.assertTrue(guard.closed)
        self.assertEqual(coordinator.stats()["pending_tier_operations"], 0)
        hot.close()
        cpu.close()

    def test_close_recovers_guard_after_event_query_proves_completion(self):
        class Event:
            def synchronize(self):
                raise RuntimeError("event wait failure")

            def query(self):
                return True

        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1, compute_event_factory=Event
        )
        guard = coordinator.begin_hot_cache_execution(request_id="event")
        fence = guard.submit_close()
        with self.assertRaisesRegex(RuntimeError, "event wait failure"):
            fence.wait(timeout_seconds=2.0)
        self.assertEqual(hot.active_execution_guards, 1)
        with self.assertRaisesRegex(RuntimeError, "event wait failure"):
            coordinator.close()
        self.assertEqual(hot.active_execution_guards, 0)
        self.assertTrue(guard.closed)
        self.assertFalse(coordinator._closed)
        coordinator.close()
        self.assertTrue(coordinator._closed)
        hot.close()
        cpu.close()

    def test_close_keeps_page_when_fence_wait_times_out(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key = coordinator.register_page(
            "page", handles[0], valid_tokens=hot.page_size, data_epoch=1
        )
        fence = KVOperationFence("timeout", "request", "attention_wave")
        coordinator._operations[fence.operation_id] = fence
        with mock.patch.object(fence, "wait", side_effect=KVLifecycleError("wait timeout")):
            with self.assertRaisesRegex(KVLifecycleError, "wait timeout"):
                coordinator.close()
        self.assertFalse(coordinator._closed)
        self.assertIn(key, coordinator._registered)
        self.assertIn(fence.operation_id, coordinator._operations)
        coordinator.close()
        pool.release(handles[0])
        hot.close()
        cpu.close()

    def test_close_preserves_page_when_fence_query_fails_then_recovers(self):
        class Event:
            fail = True

            def query(self):
                if self.fail:
                    raise RuntimeError("query failure")
                return True

            def synchronize(self):
                return None

        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key = coordinator.register_page(
            "page", handles[0], valid_tokens=hot.page_size, data_epoch=1
        )
        event = Event()
        fence = KVOperationFence("query", "request", "attention_wave",
                                 cuda_event=event)
        coordinator._operations[fence.operation_id] = fence
        with self.assertRaisesRegex(RuntimeError, "query failure"):
            coordinator.close()
        self.assertFalse(coordinator._closed)
        self.assertIn(key, coordinator._registered)
        self.assertIs(fence.cuda_event, event)
        self.assertIsNotNone(fence.query_error)
        event.fail = False
        coordinator.close()
        self.assertTrue(coordinator._closed)
        self.assertNotIn(key, coordinator._registered)
        pool.release(handles[0])
        hot.close()
        cpu.close()

    def test_close_retries_cpu_slot_released_then_raised(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(coordinator, hot, "page", handles[0], 1, 7)
        coordinator.evict(key).wait(timeout_seconds=2.0)
        original = cpu.release
        released = []

        def release_then_raise(slot, **kwargs):
            released.append(slot)
            original(slot, **kwargs)
            if len(released) == 1:
                raise RuntimeError("CPU slot post-release failure")

        with mock.patch.object(cpu, "release", side_effect=release_then_raise):
            with self.assertRaisesRegex(RuntimeError, "CPU slot post-release failure"):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertEqual(len(coordinator._registered[key].cleanup_cpu_slots), 1)
            self.assertEqual(cpu.slot_release_state(released[0]), "released")
            coordinator.close()
            coordinator.close()
        self.assertEqual(len(released), 2)
        self.assertNotEqual(released[0], released[1])
        self.assertEqual(cpu.used_bytes, 0)
        self.assertEqual(coordinator._registered, {})
        pool.release(handles[0])
        hot.close()
        cpu.close()

    def make_fixture(
        self,
        page_count=16,
        gpu_pages=4,
        event_factory=None,
        compute_event_factory=None,
    ):
        layers = 2
        heads = 2
        page_size = 4
        head_dim = 3
        pool = KVPagePoolV1(
            page_count, store_id="active-tier", dtype="fp32"
        )
        handles = []
        for index in range(page_count):
            handle = pool.allocate(owner_hint="request")
            pool.activate(handle, page_size)
            pool.mark_data_updated(handle, version=index + 1)
            pool.seal(handle, page_size)
            handles.append(handle)
        hot = GPUHotKVCache(
            page_pool=pool,
            layer_count=layers,
            gpu_capacity_pages=gpu_pages,
            num_kv_heads=heads,
            page_size=page_size,
            head_dim=head_dim,
            dtype=torch.float32,
            device="cpu",
            high_watermark_pages=gpu_pages,
            low_watermark_pages=max(0, gpu_pages - 1),
            tensor_factory=_cpu_factory,
        )
        cpu = PinnedCPUKVStore(
            capacity_bytes=page_count * layers * hot.layer_page_bytes,
            num_kv_heads=heads,
            page_size=page_size,
            head_dim=head_dim,
            dtype=torch.float32,
            tensor_factory=_cpu_factory,
        )
        coordinator = ActiveTierCoordinator(
            hot,
            cpu,
            pool,
            event_factory=event_factory,
            compute_event_factory=compute_event_factory,
        )
        return coordinator, hot, cpu, pool, handles

    @staticmethod
    def populate_gpu(coordinator, hot, logical, handle, epoch, value):
        key = coordinator.register_page(
            logical,
            handle,
            valid_tokens=hot.page_size,
            data_epoch=epoch,
        )
        slot = hot.reserve_gpu(key)
        expected = {}
        for layer in range(hot.layer_count):
            key_tensor, value_tensor = hot.layer_write_target(
                key, layer, slot
            )
            key_tensor.fill_(float(value + layer))
            value_tensor.fill_(float(value + layer + 100))
            expected[layer] = (key_tensor.clone(), value_tensor.clone())
        hot.commit_gpu(key, slot)
        return key, expected

    def test_close_retries_one_failed_page_unregister(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key = coordinator.register_page(
            "page-0", handles[0], valid_tokens=hot.page_size, data_epoch=1
        )
        original = coordinator.unregister_page
        calls = 0

        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected unregister failure")
            return original(*args, **kwargs)

        with mock.patch.object(coordinator, "unregister_page", side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "injected unregister failure"):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertIn(key, coordinator._registered)
            coordinator.close()
            coordinator.close()
        self.assertEqual(calls, 2)
        self.assertEqual(coordinator._registered, {})
        for handle in handles:
            pool.release(handle)
        self.assertEqual(pool.allocated_pages, 0)
        hot.close()
        cpu.close()

    def test_close_retries_only_remaining_page_after_partial_success(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=2, gpu_pages=2
        )
        keys = [coordinator.register_page(
            f"page-{index}", handle, valid_tokens=hot.page_size,
            data_epoch=index + 1,
        ) for index, handle in enumerate(handles)]
        original = coordinator.unregister_page
        calls = {key: 0 for key in keys}

        def fail_second_once(key, **kwargs):
            calls[key] += 1
            if key == keys[1] and calls[key] == 1:
                raise RuntimeError("second page failure")
            return original(key, **kwargs)

        with mock.patch.object(coordinator, "unregister_page",
                               side_effect=fail_second_once):
            with self.assertRaisesRegex(RuntimeError, "second page failure"):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertEqual(set(coordinator._registered), {keys[1]})
            coordinator.close()
        self.assertEqual(calls, {keys[0]: 1, keys[1]: 2})
        self.assertEqual(coordinator._registered, {})
        for handle in handles:
            pool.release(handle)
        self.assertEqual(pool.allocated_pages, 0)
        hot.close()
        cpu.close()

    def test_close_retries_two_failures_then_succeeds(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key = coordinator.register_page(
            "page-0", handles[0], valid_tokens=hot.page_size, data_epoch=1
        )
        original = coordinator.unregister_page
        calls = 0

        def fail_twice(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise RuntimeError(f"unregister failure {calls}")
            return original(*args, **kwargs)

        with mock.patch.object(coordinator, "unregister_page", side_effect=fail_twice):
            for attempt in (1, 2):
                with self.assertRaisesRegex(RuntimeError, f"unregister failure {attempt}"):
                    coordinator.close()
                self.assertFalse(coordinator._closed)
                self.assertIn(key, coordinator._registered)
            coordinator.close()
        self.assertEqual(calls, 3)
        self.assertEqual(coordinator._registered, {})
        pool.release(handles[0])
        hot.close()
        cpu.close()

    def test_close_retries_cpu_release_after_hot_location_removed(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "page-0", handles[0], 1, 7
        )
        coordinator.evict(key).wait(timeout_seconds=2.0)
        self.assertGreater(cpu.used_bytes, 0)
        original = cpu.release
        calls = 0

        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected CPU slot release failure")
            return original(*args, **kwargs)

        with mock.patch.object(cpu, "release", side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "injected CPU slot release failure"):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertIn(key, coordinator._registered)
            coordinator.close()
        self.assertEqual(cpu.used_bytes, 0)
        self.assertEqual(coordinator._registered, {})
        pool.release(handles[0])
        hot.close()
        cpu.close()

    def test_close_retries_only_unreleased_cpu_layer_slot(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "page-0", handles[0], 1, 7
        )
        coordinator.evict(key).wait(timeout_seconds=2.0)
        original = cpu.release
        calls = []

        def fail_second_once(slot, **kwargs):
            calls.append(slot)
            if len(calls) == 2:
                raise RuntimeError("second CPU slot failure")
            return original(slot, **kwargs)

        with mock.patch.object(cpu, "release", side_effect=fail_second_once):
            with self.assertRaisesRegex(RuntimeError, "second CPU slot failure"):
                coordinator.close()
            self.assertFalse(coordinator._closed)
            self.assertEqual(len(coordinator._registered[key].cleanup_cpu_slots), 1)
            self.assertEqual(cpu.used_bytes, hot.layer_page_bytes)
            coordinator.close()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1], calls[2])
        self.assertEqual(cpu.used_bytes, 0)
        pool.release(handles[0])
        hot.close()
        cpu.close()

    def test_four_hot_pages_stream_sixteen_request_pages_bitwise(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture()
        keys = []
        expected = {}
        initial_refs = tuple(pool.descriptor(item).ref_count for item in handles)
        for index, handle in enumerate(handles):
            if hot.free_pages == 0:
                coordinator.evict(hot.lru_victims(limit=1)[0]).wait()
            key, payload = self.populate_gpu(
                coordinator,
                hot,
                "logical-{}".format(index),
                handle,
                index + 1,
                index * 10,
            )
            keys.append(key)
            expected[key] = payload

        self.assertEqual(hot.gpu_capacity_pages, 4)
        self.assertEqual(len(keys), 16)
        for wave_index in range(4):
            wave_keys = keys[wave_index * 4 : (wave_index + 1) * 4]
            with coordinator.acquire_wave(
                wave_keys,
                request_id="wave-{}".format(wave_index),
                timeout=2.0,
            ) as wave:
                for layer in range(hot.layer_count):
                    pages = wave.layer_pages(layer)
                    self.assertEqual(len(pages), 4)
                    for key, page in zip(wave_keys, pages):
                        expected_key, expected_value = expected[key][layer]
                        self.assertTrue(torch.equal(page.key, expected_key))
                        self.assertTrue(torch.equal(page.value, expected_value))
            pool.validate_invariants()

        stats = coordinator.stats()
        self.assertTrue(stats["tier_metrics_sampled"])
        self.assertGreater(stats["eviction_count"], 0)
        self.assertGreater(stats["prefetch_count"], 0)
        self.assertGreater(stats["h2d_kv_bytes"], 0)
        self.assertGreater(stats["d2h_kv_bytes"], 0)
        self.assertEqual(stats["thrash_window_operations"], 8)
        self.assertGreater(stats["eviction_bytes"], stats["d2h_kv_bytes"])
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(
            tuple(pool.descriptor(item).ref_count for item in handles),
            initial_refs,
        )
        coordinator.close()
        hot.close()
        cpu.close()

    def test_deduplicated_prefetch_survives_one_consumer_cancel(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 7
        )
        coordinator.evict(key).wait()
        coordinator._event_factory = lambda: event

        first = coordinator.prefetch_group("request-a")
        second = coordinator.prefetch_group("request-b")
        first_fence = first.add(
            coordinator.prefetch(key, request_id="request-a")
        )
        second_fence = second.add(
            coordinator.prefetch(key, request_id="request-b")
        )
        self.assertIs(first_fence, second_fence)
        first.cancel()
        event.ready.set()
        first.quiesce(timeout=2.0).release()
        second.wait(timeout=2.0)
        self.assertFalse(second_fence.cancelled)
        self.assertTrue(coordinator._gpu_resident(key))
        self.assertEqual(coordinator.stats()["prefetch_deduplicated"], 1)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_evict_then_immediate_prefetch_records_thrashing(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 29
        )
        coordinator.evict(key).wait(timeout_seconds=2.0)
        coordinator.prefetch(key, request_id="thrash").wait(
            timeout_seconds=2.0
        )
        stats = coordinator.stats()
        self.assertEqual(stats["thrashing_count"], 1)
        self.assertEqual(stats["thrash_window_operations"], 8)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_epoch_mismatch_aborts_loading_slot_and_unpins(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 3
        )
        coordinator.evict(key).wait()
        coordinator._event_factory = lambda: event
        fence = coordinator.prefetch(key, request_id="epoch")
        pool.mark_data_updated(handles[0], version=99)
        event.ready.set()
        with self.assertRaises(KVLifecycleError):
            fence.wait(timeout_seconds=2.0)
        self.assertEqual(hot.free_pages, 1)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        self.assertEqual(coordinator.stats()["migration_failures"], 1)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_prefetch_complete_then_epoch_change_rejects_old_attention_replica(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 23
        )
        coordinator.evict(key).wait(timeout_seconds=2.0)
        coordinator.prefetch(key, request_id="restore-old").wait(
            timeout_seconds=2.0
        )
        self.assertTrue(coordinator._gpu_resident(key))

        # Simulate authoritative payload publication racing after Prefetch but
        # before the stale selected view reaches Attention.  Runtime normally
        # follows with advance_data_epoch(); until then the old Location key
        # must be unreadable rather than silently serving its resident bytes.
        pool.mark_data_updated(handles[0], version=2)
        with self.assertRaisesRegex(KVLifecycleError, "data epoch mismatch"):
            coordinator.acquire_wave(
                (key,), request_id="stale-attention", timeout=2.0
            )
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        # close() is also the public hot-slot pin/inflight closure gate.
        self.assertEqual(coordinator.stats()["pending_tier_operations"], 0)
        self.assertEqual(coordinator.stats()["active_prefetch_groups"], 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_prefetch_timeout_cancels_and_quiesces_before_cleanup(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 5
        )
        coordinator.evict(key).wait()
        coordinator._event_factory = lambda: event
        timer = threading.Timer(0.02, event.ready.set)
        timer.start()
        try:
            with self.assertRaises(TimeoutError):
                coordinator.acquire_wave(
                    (key,), request_id="timeout", timeout=0.001
                )
        finally:
            timer.join(timeout=1.0)
        self.assertEqual(hot.free_pages, 1)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        stats = coordinator.stats()
        self.assertEqual(stats["prefetch_timeouts"], 1)
        self.assertEqual(stats["migration_cancellations"], 1)
        self.assertEqual(stats["pending_tier_operations"], 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_cancel_during_d2h_preserves_gpu_and_releases_cpu_targets(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1, event_factory=lambda: event
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 9
        )
        fence = coordinator.evict(key)
        fence.cancel()
        event.ready.set()
        with self.assertRaises(KVLifecycleError):
            fence.wait(timeout_seconds=2.0)
        self.assertTrue(coordinator._gpu_resident(key))
        self.assertEqual(cpu.used_bytes, 0)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        self.assertEqual(coordinator.stats()["migration_cancellations"], 1)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_d2h_target_allocation_failure_cancels_reservation(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 10
        )
        original_allocate = cpu.allocate

        def fail_allocate(*args, **kwargs):
            raise RuntimeError("injected CPU target allocation failure")

        cpu.allocate = fail_allocate
        try:
            fence = coordinator.evict(key)
            with self.assertRaisesRegex(RuntimeError, "target allocation"):
                fence.wait(timeout_seconds=2.0)
        finally:
            cpu.allocate = original_allocate
        self.assertTrue(coordinator._gpu_resident(key))
        self.assertEqual(cpu.used_bytes, 0)
        self.assertEqual(cpu.reserved_bytes, 0)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_h2d_submit_failure_releases_loading_slot_and_io_pin(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 31
        )
        coordinator.evict(key).wait(timeout_seconds=2.0)
        original_submit = coordinator._executor.submit

        def fail_submit(*args, **kwargs):
            raise RuntimeError("injected H2D submit failure")

        coordinator._executor.submit = fail_submit
        try:
            with self.assertRaisesRegex(RuntimeError, "H2D submit"):
                coordinator.prefetch(key, request_id="h2d-submit")
        finally:
            coordinator._executor.submit = original_submit
        self.assertFalse(coordinator._gpu_resident(key))
        self.assertTrue(coordinator._cpu_resident(key))
        self.assertEqual(hot.free_pages, 1)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        stats = coordinator.stats()
        self.assertEqual(stats["migration_failures"], 1)
        self.assertEqual(stats["pending_tier_operations"], 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_d2h_submit_failure_keeps_gpu_page_and_releases_io_pin(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 37
        )
        original_submit = coordinator._executor.submit

        def fail_submit(*args, **kwargs):
            raise RuntimeError("injected D2H submit failure")

        coordinator._executor.submit = fail_submit
        try:
            with self.assertRaisesRegex(RuntimeError, "D2H submit"):
                coordinator.evict(key)
        finally:
            coordinator._executor.submit = original_submit
        self.assertTrue(coordinator._gpu_resident(key))
        self.assertFalse(coordinator._cpu_resident(key))
        self.assertEqual(cpu.used_bytes, 0)
        descriptor = pool.descriptor(handles[0])
        self.assertEqual(descriptor.pin_count, 0)
        self.assertEqual(descriptor.inflight_io, 0)
        stats = coordinator.stats()
        self.assertEqual(stats["migration_failures"], 1)
        self.assertEqual(stats["pending_tier_operations"], 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_selected_wave_is_not_an_eviction_victim(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=2, gpu_pages=1
        )
        first, _ = self.populate_gpu(
            coordinator, hot, "first", handles[0], 1, 1
        )
        with coordinator.acquire_wave((first,), request_id="active"):
            second = coordinator.register_page(
                "second", handles[1], valid_tokens=4, data_epoch=2
            )
            reservations = []
            for layer in range(hot.layer_count):
                reservation = cpu.reserve()
                handle = cpu.allocate(
                    reservation,
                    logical_block_id="second",
                    layer=layer,
                    data_epoch=2,
                )
                cpu.write(
                    handle,
                    torch.ones(2, 4, 3),
                    torch.ones(2, 4, 3),
                    valid_tokens=4,
                    data_epoch=2,
                )
                reservations.append(handle)
            hot.attach_cpu_page(second, dict(enumerate(reservations)))
            with self.assertRaisesRegex(KVCapacityError, "no legal"):
                coordinator.prefetch(second, request_id="blocked")
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_compute_event_keeps_wave_pinned_until_fence_completion(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        coordinator._compute_event_factory = lambda: event
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 11
        )
        wave = coordinator.acquire_wave((key,), request_id="compute-fence")
        fence = wave.submit_close()
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        self.assertEqual(hot.lru_victims(), ())
        event.ready.set()
        fence.wait(timeout_seconds=2.0)
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 0)
        self.assertEqual(hot.lru_victims(), (key,))
        coordinator.close()
        hot.close()
        cpu.close()

    def test_advance_epoch_rekeys_and_releases_stale_cpu_replicas(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 13
        )
        coordinator.evict(key).wait()
        coordinator.prefetch(key, request_id="restore").wait()
        self.assertGreater(cpu.used_bytes, 0)
        original_ref = pool.descriptor(handles[0]).ref_count
        hot.begin_pending(key, "append")
        pool.mark_data_updated(handles[0], version=2)
        new_key = coordinator.advance_data_epoch(
            key, 2, valid_tokens=4
        )
        self.assertEqual(new_key.data_epoch, 2)
        self.assertEqual(cpu.used_bytes, 0)
        self.assertTrue(coordinator._gpu_resident(new_key))
        self.assertEqual(pool.descriptor(handles[0]).ref_count, original_ref)
        with self.assertRaises(KeyError):
            coordinator._registration(key)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_prepare_append_evicts_for_new_page_and_epoch_commit_rekeys(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=2, gpu_pages=1
        )
        first, _ = self.populate_gpu(
            coordinator, hot, "first", handles[0], 1, 1
        )
        second = coordinator.register_page(
            "second", handles[1], valid_tokens=4, data_epoch=2
        )
        slot, operation = coordinator.prepare_append(
            second, request_id="append", timeout=2.0
        )
        self.assertFalse(coordinator._gpu_resident(first))
        self.assertTrue(coordinator._cpu_resident(first))
        for layer in range(hot.layer_count):
            key_target, value_target = hot.layer_write_target(
                second, layer, slot
            )
            key_target.fill_(float(layer + 20))
            value_target.fill_(float(layer + 120))
            hot.commit_gpu_layer(second, layer, slot)
        pool.mark_data_updated(handles[1], version=3)
        committed = coordinator.advance_data_epoch(
            second, 3, valid_tokens=4, end_operation=operation
        )
        self.assertTrue(coordinator._gpu_resident(committed))
        self.assertEqual(hot.lru_victims(), (committed,))
        coordinator.close()
        hot.close()
        cpu.close()

    def test_current_append_layer_can_attend_while_slot_is_loading(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key = coordinator.register_page(
            "partial", handles[0], valid_tokens=4, data_epoch=1
        )
        slot, operation = coordinator.prepare_append(
            key, request_id="partial-append"
        )
        key_target, value_target = hot.layer_write_target(key, 0, slot)
        key_target.fill_(23.0)
        value_target.fill_(123.0)
        hot.commit_gpu_layer(key, 0, slot)

        with coordinator.acquire_wave(
            (key,), request_id="partial-layer-0", layer=0
        ) as wave:
            page = wave.layer_pages(0)[0]
            self.assertTrue(torch.equal(page.key, key_target))
            self.assertTrue(torch.equal(page.value, value_target))
            self.assertEqual(pool.descriptor(handles[0]).inflight_compute, 1)
        with self.assertRaisesRegex(
            KVLifecycleError, "every CPU layer replica"
        ):
            coordinator.acquire_wave(
                (key,), request_id="partial-layer-1", layer=1
            )
        coordinator.abort_append(key, slot, operation)
        coordinator.close()
        hot.close()
        cpu.close()

    def test_close_waits_for_pending_migration_then_releases_locations(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 17
        )
        coordinator.evict(key).wait()
        coordinator._event_factory = lambda: event
        coordinator.prefetch(key, request_id="close")
        errors = []

        def close_coordinator():
            try:
                coordinator.close()
            except BaseException as error:
                errors.append(error)

        worker = threading.Thread(target=close_coordinator)
        worker.start()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if pool.descriptor(handles[0]).inflight_io:
                break
            time.sleep(0.001)
        self.assertEqual(pool.descriptor(handles[0]).inflight_io, 1)
        self.assertTrue(worker.is_alive())
        event.ready.set()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        self.assertEqual(cpu.used_bytes, 0)
        self.assertEqual(hot.stats()["registered_logical_pages"], 0)
        hot.close()
        cpu.close()

    def test_close_does_not_cancel_queued_cleanup_worker_twenty_rounds(self):
        for iteration in range(20):
            with self.subTest(iteration=iteration):
                coordinator, hot, cpu, pool, handles = self.make_fixture(
                    page_count=1, gpu_pages=1
                )
                key, _ = self.populate_gpu(
                    coordinator, hot, "logical", handles[0], 1, iteration
                )
                coordinator.evict(key).wait()
                blocker = threading.Event()
                occupying = tuple(
                    coordinator._executor.submit(blocker.wait)
                    for _ in range(2)
                )
                fence = coordinator.prefetch(key, request_id="queued-close")
                errors = []

                def close_coordinator():
                    try:
                        coordinator.close()
                    except BaseException as error:
                        errors.append(error)

                worker = threading.Thread(target=close_coordinator)
                worker.start()
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline and not fence.cancelled:
                    time.sleep(0.001)
                self.assertTrue(fence.cancelled)
                self.assertFalse(fence.io_future.cancelled())
                self.assertEqual(
                    pool.descriptor(handles[0]).inflight_io, 1
                )
                blocker.set()
                for item in occupying:
                    item.result(timeout=1.0)
                worker.join(timeout=2.0)
                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
                self.assertEqual(hot.stats()["registered_logical_pages"], 0)
                hot.close()
                cpu.close()

    def test_direct_cancel_before_worker_start_runs_submitter_cleanup(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "logical", handles[0], 1, 19
        )
        coordinator.evict(key).wait()
        blocker = threading.Event()
        occupying = tuple(
            coordinator._executor.submit(blocker.wait) for _ in range(2)
        )
        fence = coordinator.prefetch(key, request_id="direct-cancel")
        fence.cancel()
        self.assertTrue(fence.io_future.cancelled())
        self.assertEqual(pool.descriptor(handles[0]).pin_count, 0)
        self.assertEqual(hot.free_pages, 1)
        self.assertTrue(coordinator._cpu_resident(key))
        blocker.set()
        for item in occupying:
            item.result(timeout=1.0)
        coordinator.close()
        hot.close()
        cpu.close()


    def test_hot_cache_execution_fence_blocks_slot_reuse_until_event(self):
        event = _ControlledEvent()
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=2,
            gpu_pages=2,
            compute_event_factory=lambda: event,
        )
        key, _ = self.populate_gpu(
            coordinator, hot, "guarded", handles[0], 1, 7
        )
        # Establish a same-epoch CPU replica so release/eviction would otherwise
        # be legal and the guard is the only blocking condition.
        coordinator.evict(key).wait()
        coordinator.prefetch(key).wait()
        ref_before = pool.descriptor(handles[0]).ref_count

        guard = coordinator.begin_hot_cache_execution(request_id="device-attn")
        fence = guard.submit_close()
        self.assertTrue(event.started.wait(timeout=1.0))
        self.assertEqual(hot.active_execution_guards, 1)
        self.assertEqual(hot.lru_victims(), ())
        with self.assertRaisesRegex(KVLifecycleError, "execution is inflight"):
            hot.release_gpu(key)
        with self.assertRaisesRegex(KVLifecycleError, "execution is inflight"):
            hot.reserve_gpu(key)
        with self.assertRaisesRegex(KVLifecycleError, "execution is inflight"):
            coordinator.evict(key)
        descriptor = pool.descriptor(handles[0])
        self.assertEqual(descriptor.ref_count, ref_before)
        self.assertEqual(descriptor.pin_count, 0)
        self.assertEqual(descriptor.inflight_compute, 0)

        event.ready.set()
        fence.wait(timeout_seconds=2.0)
        self.assertTrue(guard.closed)
        self.assertEqual(hot.active_execution_guards, 0)
        self.assertEqual(
            coordinator.stats()["active_hot_cache_execution_guards"], 0
        )
        hot.release_gpu(key)
        coordinator.close()

    def test_hot_cache_execution_guard_closes_on_abort_and_event_failure(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        guard = coordinator.begin_hot_cache_execution(request_id="abort")
        guard.abort()
        self.assertTrue(guard.closed)
        self.assertEqual(hot.active_execution_guards, 0)
        guarded_error = coordinator.begin_hot_cache_execution(
            request_id="context-error"
        )
        with self.assertRaisesRegex(RuntimeError, "provider launch failed"):
            with guarded_error:
                raise RuntimeError("provider launch failed")
        self.assertTrue(guarded_error.closed)
        self.assertEqual(hot.active_execution_guards, 0)
        coordinator.close()

        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1,
            gpu_pages=1,
            compute_event_factory=_FailingEvent,
        )
        guard = coordinator.begin_hot_cache_execution(request_id="failure")
        fence = guard.submit_close()
        with self.assertRaisesRegex(RuntimeError, "execution event failure"):
            fence.wait(timeout_seconds=2.0)
        self.assertFalse(guard.closed)
        self.assertEqual(hot.active_execution_guards, 1)
        self.assertEqual(coordinator.stats()["pending_tier_operations"], 1)
        with self.assertRaises(RuntimeError):
            coordinator.close()
        self.assertFalse(coordinator._closed)

    def test_coordinator_close_reclaims_unsubmitted_execution_guard(self):
        coordinator, hot, cpu, pool, handles = self.make_fixture(
            page_count=1, gpu_pages=1
        )
        guard = coordinator.begin_hot_cache_execution(request_id="close")
        self.assertEqual(hot.active_execution_guards, 1)
        coordinator.close()
        self.assertTrue(guard.closed)
        self.assertEqual(hot.active_execution_guards, 0)



class _GuardProofEvent:
    def __init__(self, ready=False):
        self.ready = threading.Event()
        if ready:
            self.ready.set()
        self.started = threading.Event()
        self.queries = self.waits = 0
        self.query_error = self.wait_error = None

    def query(self):
        self.queries += 1
        if self.query_error is not None:
            raise self.query_error
        return self.ready.is_set()

    def synchronize(self):
        self.waits += 1
        self.started.set()
        if self.wait_error is not None:
            raise self.wait_error
        if not self.ready.wait(5):
            raise TimeoutError("test did not release completion Event")


class _GuardSubmitControl:
    def __init__(self, mode="queue"):
        self.mode = mode
        self.calls = self.runs = 0
        self.jobs = []
        self.thread = None

    def submit(self, fn, *args):
        from concurrent.futures import Future
        self.calls += 1
        future = Future()
        self.jobs.append((future, fn, args))
        if self.mode == "start_raise":
            self.thread = threading.Thread(target=self.run)
            self.thread.start()
            if not args[1].started.wait(3):
                raise AssertionError("worker did not reach original Event")
        if self.mode in {"queue_raise", "start_raise"}:
            raise RuntimeError("submit failed after enqueue")
        return future

    def run(self):
        future, fn, args = self.jobs[0]
        if not future.set_running_or_notify_cancel():
            return
        self.runs += 1
        try:
            value = fn(*args)
        except BaseException as error:
            future.set_exception(error)
        else:
            future.set_result(value)


class SharedGuardRecoveryTest(unittest.TestCase):
    """R5.9-B T1-T5, T7-T17, T19-T20; no device work."""

    def setUp(self):
        import os
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        self.event = _GuardProofEvent()
        fixture = ActiveTierCoordinatorTest().make_fixture(
            page_count=1, gpu_pages=1, compute_event_factory=lambda: self.event)
        self.tier, self.hot, self.cpu, self.pool, self.handles = fixture
        self.addCleanup(self.tier._executor.shutdown, wait=True)
        self.guard = self.tier.begin_hot_cache_execution("request")
        self.end = mock.patch.object(self.hot, "end_execution_guard",
                                     wraps=self.hot.end_execution_guard).start()
        self.addCleanup(mock.patch.stopall)

    def reject(self):
        with mock.patch.object(self.tier._executor, "submit",
                               side_effect=RuntimeError("submit rejected")) as submit:
            with self.assertRaisesRegex(RuntimeError, "submit rejected"):
                self.guard.submit_close()
        self.assertEqual(submit.call_count, 1)
        self.fence = self.guard.completion_fence
        self.assertEqual(self.fence.status, "failed")
        return self.fence

    def active(self, hot=1, operations=1):
        self.assertEqual(self.hot.active_execution_guards, hot)
        self.assertIs(self.tier._execution_guards[self.guard.token], self.guard)
        self.assertEqual(len(self.tier._operations), operations)
        if operations:
            self.assertIs(self.tier._operations[self.guard.completion_fence.operation_id],
                          self.guard.completion_fence)
        self.assertFalse(self.guard.closed)
        self.assertEqual(self.pool.descriptor(self.handles[0]).pin_count, 0)

    def recovered(self):
        self.event.ready.set()
        self.tier.quiesce(timeout=0.1)
        self.tier.close()
        self.assertTrue(self.guard.closed)
        self.assertTrue(self.guard.event_completed)
        self.assertEqual(self.hot.active_execution_guards, 0)
        self.assertEqual(self.tier._execution_guards, {})
        self.assertEqual(self.tier._operations, {})
        self.assertEqual(self.guard.completion_fence.status, "failed")

    def test_T01_submit_failure_retains_unfinished_guard(self):
        self.reject()
        self.active()
        self.assertIs(self.guard.completion_event, self.event)
        self.assertFalse(self.guard.event_completed)
        self.assertEqual((self.event.waits, self.event.queries), (0, 0))
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.active()
        self.assertEqual(self.end.call_count, 0)
        self.recovered()

    def test_T02_submit_failure_with_completed_event(self):
        self.event.ready.set()
        self.reject()
        self.active()
        self.recovered()
        self.assertEqual(self.end.call_count, 1)
        self.assertEqual(self.event.waits, 0)

    def test_T03_query_false_is_not_proof(self):
        self.reject()
        self.assertFalse(self.tier._recover_hot_cache_execution(self.guard))
        self.active()
        self.assertFalse(self.guard.event_completed)
        self.recovered()

    def test_T04_query_exception_keeps_original_error_and_event(self):
        fence = self.reject()
        original = fence.error
        self.event.query_error = RuntimeError("query unavailable")
        with self.assertRaisesRegex(RuntimeError, "query unavailable"):
            self.tier.quiesce(timeout=0)
        self.active()
        self.assertIs(fence.error, original)
        self.assertIs(fence.query_error, self.event.query_error)
        self.assertFalse(self.guard.event_completed)
        self.event.query_error = None
        self.recovered()

    def test_T05_worker_wait_failure_requires_new_proof(self):
        control = _GuardSubmitControl()
        self.event.wait_error = RuntimeError("wait failed")
        with mock.patch.object(self.tier._executor, "submit", side_effect=control.submit):
            fence = self.guard.submit_close()
        control.run()
        with self.assertRaisesRegex(RuntimeError, "wait failed"):
            fence.wait()
        self.active()
        self.assertFalse(self.guard.event_completed)
        self.assertFalse(self.tier._recover_hot_cache_execution(self.guard))
        self.recovered()
        self.assertEqual(control.calls, 1)

    def test_T07_repeated_close_does_not_release_twice(self):
        self.reject()
        self.recovered()
        self.tier.close()
        with self.assertRaises(KVLifecycleError):
            self.guard.close()
        self.guard.abort()
        self.assertEqual(self.end.call_count, 1)

    def test_T08_normal_worker_preserves_fence_contract(self):
        control = _GuardSubmitControl()
        self.event.ready.set()
        with mock.patch.object(self.tier._executor, "submit", side_effect=control.submit):
            fence = self.guard.submit_close()
        self.assertIs(self.guard.submit_close(), fence)
        self.assertFalse(self.tier._recover_hot_cache_execution(self.guard))
        control.run()
        fence.wait()
        self.assertEqual(fence.status, "completed")
        self.assertTrue(self.guard.event_completed)
        self.assertTrue(self.guard.closed)
        self.assertEqual((control.calls, control.runs, self.end.call_count), (1, 1, 1))
        self.tier.close()

    def test_T09_recovery_does_not_need_live_executor(self):
        self.reject()
        self.tier._executor.shutdown(wait=True)
        with mock.patch.object(self.tier._executor, "submit",
                               side_effect=AssertionError("must not resubmit")):
            self.recovered()

    def test_T10_one_failed_guard_does_not_close_the_other(self):
        self.reject()
        other_event = _GuardProofEvent(True)
        self.tier._compute_event_factory = lambda: other_event
        other = self.tier.begin_hot_cache_execution("other")
        fence = other.submit_close()
        fence.wait()
        self.assertTrue(other.closed)
        self.assertTrue(other.event_completed)
        self.assertIs(other.completion_event, other_event)
        self.active()
        self.assertIs(self.guard.completion_event, self.event)
        self.recovered()
        self.assertEqual(self.end.call_count, 2)

    def test_T11_lost_future_late_worker_cannot_reanimate_guard(self):
        control = _GuardSubmitControl("queue_raise")
        with mock.patch.object(self.tier._executor, "submit", side_effect=control.submit):
            with self.assertRaisesRegex(RuntimeError, "after enqueue"):
                self.guard.submit_close()
        self.active()
        self.assertIsNone(self.guard.completion_fence.io_future)
        self.recovered()
        control.run()
        self.assertEqual((control.calls, control.runs, self.end.call_count), (1, 1, 1))
        self.assertEqual(self.event.waits, 0)
        self.assertEqual(self.tier._operations, {})
        self.assertTrue(self.guard.closed)
        self.assertEqual(self.guard.completion_fence.status, "failed")

    def test_T12_running_unknown_worker_is_not_preempted(self):
        control = _GuardSubmitControl("start_raise")
        self.addCleanup(self.event.ready.set)
        with mock.patch.object(self.tier._executor, "submit", side_effect=control.submit):
            with self.assertRaisesRegex(RuntimeError, "after enqueue"):
                self.guard.submit_close()
        self.assertTrue(self.guard._worker_running)
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.active()
        self.assertEqual(self.end.call_count, 0)
        self.event.ready.set()
        control.thread.join(3)
        self.assertFalse(control.thread.is_alive())
        self.assertTrue(self.guard.closed)
        self.assertTrue(self.guard.event_completed)
        self.assertEqual(self.guard.completion_fence.status, "failed")
        self.assertEqual((control.calls, control.runs, self.end.call_count), (1, 1, 1))
        self.tier.close()

    def test_T13_end_failure_before_side_effect_retains_proof(self):
        self.reject()
        self.event.ready.set()
        original = self.end._mock_wraps
        with mock.patch.object(self.hot, "end_execution_guard",
                               side_effect=RuntimeError("end unavailable")):
            with self.assertRaisesRegex(RuntimeError, "end unavailable"):
                self.tier.quiesce(timeout=0)
        self.active()
        self.assertTrue(self.guard.event_completed)
        self.recovered()
        self.assertEqual(self.end.call_count, 1)

    def test_T14_end_post_error_never_repeats_side_effect(self):
        self.reject()
        self.event.ready.set()
        effects = []
        original = self.end._mock_wraps

        def end_then_raise(token):
            original(token)
            effects.append(token)
            raise RuntimeError("end post error")

        with mock.patch.object(self.hot, "end_execution_guard", side_effect=end_then_raise) as end:
            with self.assertRaisesRegex(RuntimeError, "end post error"):
                self.tier.quiesce(timeout=0)
            self.active(hot=0)
            self.assertTrue(self.guard.event_completed)
            self.recovered()
            self.assertEqual(end.call_count, 1)
        self.assertEqual(effects, [self.guard.token])

    def test_T15_cancel_callback_holds_guard_until_original_event(self):
        control = _GuardSubmitControl()
        with mock.patch.object(self.tier._executor, "submit", side_effect=control.submit):
            fence = self.guard.submit_close()
        thread = threading.Thread(target=fence.io_future.cancel)
        self.addCleanup(self.event.ready.set)
        thread.start()
        self.assertTrue(self.event.started.wait(3))
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.active()
        self.assertEqual(self.end.call_count, 0)
        self.event.ready.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        control.run()
        self.tier.close()
        self.assertTrue(self.guard.event_completed)
        self.assertTrue(self.guard.closed)
        self.assertEqual(self.end.call_count, 1)
        self.assertEqual(control.calls, 1)
        self.assertEqual(control.runs, 0)
        self.assertEqual(fence.status, "cancelled")

    def test_T16_record_failure_cannot_be_aborted_or_closed(self):
        with mock.patch.object(self.tier, "_record_compute_event",
                               side_effect=RuntimeError("record failed")):
            with self.assertRaisesRegex(RuntimeError, "record failed"):
                self.guard.submit_close()
        self.assertTrue(self.guard.submitted)
        self.assertIsNone(self.guard.completion_event)
        self.assertFalse(self.guard.event_completed)
        with self.assertRaises(KVLifecycleError):
            self.guard.abort()
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        with self.assertRaises(KVLifecycleError):
            self.tier.close()
        self.assertFalse(self.tier._closed)
        self.active()
        self.assertEqual(self.end.call_count, 0)
        self.assertEqual(self.guard.completion_fence.status, "failed")

    def test_T17_proven_unsubmitted_abort_is_idempotent(self):
        self.guard.abort()
        self.guard.abort()
        self.assertTrue(self.guard.closed)
        self.assertIsNone(self.guard.completion_event)
        self.assertEqual(self.end.call_count, 1)
        self.tier.close()

    def test_T19_failed_fence_query_true_is_not_event_proof(self):
        fence = self.reject()
        self.assertTrue(fence.query())
        self.assertFalse(self.event.query())
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.active()
        self.assertEqual(self.end.call_count, 0)
        self.recovered()

    def test_T20_missing_operation_does_not_hide_submitted_guard(self):
        fence = self.reject()
        self.tier._operations.pop(fence.operation_id)
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.active(operations=0)
        self.recovered()
        self.assertEqual(self.end.call_count, 1)


    def test_T12_completed_event_does_not_preempt_running_worker(self):
        control = _GuardSubmitControl("start_raise")
        leave_wait = threading.Event()
        self.addCleanup(leave_wait.set)

        def wait_for_worker_exit():
            self.event.waits += 1
            self.event.started.set()
            if not leave_wait.wait(5):
                raise TimeoutError("test did not release completion worker")

        self.event.synchronize = wait_for_worker_exit
        self.event.ready.set()
        with mock.patch.object(self.tier._executor, "submit", side_effect=control.submit):
            with self.assertRaisesRegex(RuntimeError, "after enqueue"):
                self.guard.submit_close()
        self.assertTrue(self.event.query())
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.active()
        self.assertFalse(self.guard.event_completed)
        self.assertEqual(self.end.call_count, 0)
        leave_wait.set()
        control.thread.join(3)
        self.assertFalse(control.thread.is_alive())
        self.tier.close()
        self.assertEqual(self.end.call_count, 1)
        self.assertEqual(control.calls, 1)

    def test_T15_immediate_callback_registration_is_outside_lock(self):
        from concurrent.futures import Future
        future = Future()
        future.cancel()
        errors = []

        def submit_close():
            try:
                self.guard.submit_close()
            except BaseException as error:
                errors.append(error)

        with mock.patch.object(self.tier._executor, "submit", return_value=future) as submit:
            thread = threading.Thread(target=submit_close)
            self.addCleanup(self.event.ready.set)
            thread.start()
            self.assertTrue(self.event.started.wait(3))
            # This takes the Coordinator lock while add_done_callback executes.
            with self.assertRaises(KVLifecycleError):
                self.tier.quiesce(timeout=0)
            self.active()
            self.assertEqual(self.end.call_count, 0)
            self.event.ready.set()
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(submit.call_count, 1)
        self.assertEqual(errors, [])
        self.assertTrue(self.guard.event_completed)
        self.assertTrue(self.guard.closed)
        self.assertEqual(self.end.call_count, 1)
        self.tier.close()



class _SubmissionPublicationGate:
    """Keep the exact Future-unpublished window open until the test releases it."""
    def __init__(self, error=None):
        from concurrent.futures import Future
        self.future = Future()
        self.error = error
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = self.runs = 0
        self.fn = self.args = None

    def submit(self, fn, *args):
        self.calls += 1
        self.fn, self.args = fn, args
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError("test did not release submit publication")
        if self.error is not None:
            raise self.error
        return self.future

    def run(self):
        if not self.future.set_running_or_notify_cancel():
            return
        self.runs += 1
        try:
            result = self.fn(*self.args)
        except BaseException as error:
            self.future.set_exception(error)
        else:
            self.future.set_result(result)


def _publication_actor(actors, fn):
    result = {"done": threading.Event()}

    def call():
        try:
            result["value"] = fn()
        except BaseException as error:
            result["error"] = error
        finally:
            result["done"].set()

    thread = threading.Thread(target=call)
    actors.append(thread)
    thread.start()
    return thread, result


class GuardPublicationTest(unittest.TestCase):
    def setUp(self):
        import os
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        self.event = _GuardProofEvent()
        self.tier, self.hot, self.cpu, self.pool, self.handles = (
            ActiveTierCoordinatorTest().make_fixture(
                page_count=1, gpu_pages=1, compute_event_factory=lambda: self.event))
        self.guard = self.tier.begin_hot_cache_execution("publication")
        self.control = _SubmissionPublicationGate()
        self.actors = []
        self.gates = [self.control.release]
        self.addCleanup(self.tier._executor.shutdown, wait=True)
        self.addCleanup(self.cleanup_actors)
        end = mock.patch.object(self.hot, "end_execution_guard",
                                wraps=self.hot.end_execution_guard)
        self.end = end.start()
        self.addCleanup(end.stop)

    def cleanup_actors(self):
        for gate in self.gates:
            gate.set()
        self.event.ready.set()
        for actor in self.actors:
            actor.join(3)
        self.assertTrue(all(not actor.is_alive() for actor in self.actors))

    def actor(self, fn):
        return _publication_actor(self.actors, fn)

    def joined(self, actor, *, error=None):
        thread, result = actor
        thread.join(3)
        self.assertFalse(thread.is_alive())
        if error is None:
            self.assertNotIn("error", result)
        else:
            self.assertIsInstance(result.get("error"), error)
        return result

    def begin(self, error=None):
        self.control.error = error
        patch = mock.patch.object(self.tier._executor, "submit", side_effect=self.control.submit)
        patch.start()
        self.addCleanup(patch.stop)
        self.first = self.actor(self.guard.submit_close)
        self.assertTrue(self.control.entered.wait(3))
        self.fence = self.guard.completion_fence
        self.pending()

    def pending(self, *, event_available=True, submits=1):
        fence = self.guard.completion_fence
        self.assertTrue(self.guard.submitted)
        self.assertIs(self.tier._execution_guards[self.guard.token], self.guard)
        self.assertIs(self.tier._operations[fence.operation_id], fence)
        self.assertIs(self.guard.completion_event, self.event if event_available else None)
        self.assertEqual(fence.submission_state, "SUBMITTING")
        self.assertEqual(fence.status, "submitted")
        self.assertIsNone(fence.io_future)
        self.assertFalse(fence.query())
        self.assertFalse(self.guard.event_completed)
        self.assertFalse(self.guard.closed)
        self.assertEqual(self.hot.active_execution_guards, 1)
        self.assertEqual(self.end.call_count, 0)
        self.assertEqual(self.control.calls, submits)

    def observe_waits(self, count=1):
        condition = self.guard.completion_fence._submission_condition
        original = condition.wait
        all_waiting = threading.Event()
        entered = set()

        def wait(*args, **kwargs):
            # Condition.wait is entered while holding this Condition's lock.
            entered.add(threading.get_ident())
            if len(entered) >= count:
                all_waiting.set()
            return original(*args, **kwargs)

        patch = mock.patch.object(condition, "wait", side_effect=wait)
        patch.start()
        self.addCleanup(patch.stop)
        return all_waiting

    def publish_success(self):
        self.control.release.set()
        result = self.joined(self.first)
        self.assertIs(result["value"], self.fence)
        self.assertEqual(self.fence.submission_state, "SUBMITTED")
        self.assertIs(self.fence.io_future, self.control.future)
        self.assertFalse(self.fence.query())
        self.assertFalse(self.guard.event_completed)
        self.assertEqual(self.end.call_count, 0)
        self.event.ready.set()
        self.control.run()

    def succeeded(self):
        self.fence.wait()
        self.assertEqual(self.fence.status, "completed")
        self.assertIs(self.guard.completion_event, self.event)
        self.assertIs(self.fence.io_future, self.control.future)
        self.assertTrue(self.guard.event_completed)
        self.assertTrue(self.guard.closed)
        self.assertEqual(self.end.call_count, 1)
        self.assertEqual(self.control.calls, 1)
        self.assertEqual(self.tier._operations, {})
        self.assertEqual(self.tier._execution_guards, {})
        self.tier.close()

    def publish_failure(self):
        self.control.release.set()
        result = self.joined(self.first, error=RuntimeError)
        self.assertIs(result["error"], self.control.error)
        self.assertEqual(self.fence.submission_state, "SUBMIT_FAILED")
        self.assertEqual(self.fence.status, "failed")
        self.assertIs(self.fence.error, self.control.error)
        self.assertIsNone(self.fence.io_future)
        self.assertIs(self.guard.completion_event, self.event)
        self.assertIs(self.tier._execution_guards[self.guard.token], self.guard)
        self.assertIs(self.tier._operations[self.fence.operation_id], self.fence)
        self.assertFalse(self.guard.event_completed)
        self.assertFalse(self.guard.closed)
        self.assertEqual(self.end.call_count, 0)
        self.assertEqual(self.control.calls, 1)

    def recovered(self):
        self.event.ready.set()
        self.tier.quiesce(timeout=0)
        self.tier.close()
        self.assertEqual(self.fence.status, "failed")
        self.assertEqual(self.fence.submission_state, "SUBMIT_FAILED")
        self.assertIsNone(self.fence.io_future)
        self.assertIs(self.guard.completion_event, self.event)
        self.assertTrue(self.guard.event_completed)
        self.assertTrue(self.guard.closed)
        self.assertEqual(self.end.call_count, 1)
        self.assertEqual(self.control.calls, 1)
        self.assertEqual(self.tier._operations, {})
        self.assertEqual(self.tier._execution_guards, {})

    def test_T01_close_before_future_publication_times_out(self):
        self.begin()
        with self.assertRaisesRegex(KVLifecycleError, "publication timed out"):
            self.guard.close(timeout=0)
        self.pending()
        self.publish_success()
        self.succeeded()

    def test_T02_query_before_future_publication_is_false(self):
        self.begin()
        self.assertFalse(self.fence.query())
        with self.assertRaises(KVLifecycleError):
            self.fence.mark_completed()
        self.pending()
        self.publish_success()
        self.succeeded()

    def test_T03_wait_before_future_publication_cannot_complete(self):
        self.begin()
        with self.assertRaisesRegex(KVLifecycleError, "publication timed out"):
            self.fence.wait(timeout_seconds=0)
        self.pending()
        self.assertFalse(self.fence.wait_succeeded)
        self.publish_success()
        self.succeeded()

    def test_T04_close_waits_for_successful_future_publication(self):
        self.begin()
        waiting = self.observe_waits()
        second = self.actor(lambda: self.guard.close(timeout=3))
        self.assertTrue(waiting.wait(3))
        self.assertFalse(second[1]["done"].is_set())
        self.pending()
        self.publish_success()
        self.assertIs(self.joined(second)["value"], self.fence)
        self.succeeded()

    def test_T05_close_receives_submit_failure(self):
        self.begin(RuntimeError("publication submit failed"))
        waiting = self.observe_waits()
        second = self.actor(lambda: self.guard.close(timeout=3))
        self.assertTrue(waiting.wait(3))
        self.pending()
        self.publish_failure()
        result = self.joined(second, error=KVLifecycleError)
        self.assertIs(result["error"].__cause__, self.control.error)
        self.recovered()

    def test_T06_wait_cannot_overwrite_concurrent_submit_failure(self):
        self.begin(RuntimeError("failure after waiter entered"))
        waiting = self.observe_waits()
        second = self.actor(lambda: self.fence.wait(timeout_seconds=3))
        self.assertTrue(waiting.wait(3))
        self.pending()
        self.publish_failure()
        self.joined(second, error=KVLifecycleError)
        self.assertFalse(self.fence.wait_succeeded)
        with self.assertRaises(KVLifecycleError):
            self.fence.mark_completed()
        self.fence.mark_cancelled()
        self.assertEqual(self.fence.status, "failed")
        self.recovered()

    def test_T07_lost_future_and_late_worker_do_not_repeat_cleanup(self):
        self.begin(RuntimeError("enqueued but Future lost"))
        self.publish_failure()
        self.recovered()
        self.control.run()
        self.assertEqual(self.control.runs, 1)
        self.assertEqual(self.event.waits, 0)
        self.assertEqual(self.end.call_count, 1)
        self.assertEqual(self.fence.status, "failed")
        self.assertEqual(self.tier._operations, {})

    def test_T08_multiple_closers_share_one_submission(self):
        self.begin()
        count = 4
        barrier = threading.Barrier(count + 1)
        waiting = self.observe_waits(count)

        def close():
            barrier.wait(timeout=3)
            return self.guard.close(timeout=3)

        closers = [self.actor(close) for _ in range(count)]
        barrier.wait(timeout=3)
        self.assertTrue(waiting.wait(3))
        self.pending()
        self.publish_success()
        for closer in closers:
            self.assertIs(self.joined(closer)["value"], self.fence)
        self.succeeded()

    def test_T09_failed_publication_keeps_unfinished_event_protected(self):
        self.begin(RuntimeError("submit rejected"))
        self.publish_failure()
        self.assertTrue(self.fence.query())  # Failure is observable, not GPU proof.
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        self.assertFalse(self.guard.event_completed)
        self.assertIs(self.guard.completion_event, self.event)
        self.assertIs(self.tier._operations[self.fence.operation_id], self.fence)
        self.assertEqual(self.end.call_count, 0)
        self.recovered()

    def test_T10_failed_submission_recovers_completed_event_once(self):
        self.begin(RuntimeError("submit rejected"))
        self.event.ready.set()
        self.assertFalse(self.tier._recover_hot_cache_execution(self.guard))
        self.pending()
        self.publish_failure()
        self.recovered()
        self.tier.close()
        with self.assertRaises(KVLifecycleError):
            self.guard.close(timeout=0)
        self.assertEqual(self.end.call_count, 1)

    def test_T11_query_wait_close_concurrently_do_not_deadlock(self):
        self.begin()
        barrier = threading.Barrier(4)
        waiting = self.observe_waits(2)

        def invoke(fn):
            barrier.wait(timeout=3)
            return fn()

        query = self.actor(lambda: invoke(self.fence.query))
        waiter = self.actor(lambda: invoke(lambda: self.fence.wait(timeout_seconds=3)))
        closer = self.actor(lambda: invoke(lambda: self.guard.close(timeout=3)))
        barrier.wait(timeout=3)
        self.assertTrue(waiting.wait(3))
        self.assertIs(self.joined(query)["value"], False)
        self.pending()
        self.publish_success()
        self.joined(waiter)
        self.joined(closer)
        self.succeeded()

    def test_T12_normal_worker_and_ordinary_fence_remain_compatible(self):
        self.begin()
        self.publish_success()
        self.succeeded()
        self.assertIs(self.guard.close(), self.fence)
        ordinary = KVOperationFence("ordinary", "request", "test")
        self.assertIsNone(ordinary.submission_state)
        self.assertIsNone(ordinary._submission_condition)
        self.assertTrue(ordinary.query())
        self.assertIs(ordinary.wait(), ordinary)
        self.assertEqual(ordinary.status, "completed")

    def test_T13_record_failure_wakes_concurrent_close_without_releasing(self):
        record_entered = threading.Event()
        record_release = threading.Event()
        self.gates.append(record_release)
        error = RuntimeError("record failed during publication")

        def record():
            record_entered.set()
            if not record_release.wait(5):
                raise TimeoutError("test did not release Event recording")
            raise error

        with mock.patch.object(self.tier, "_record_compute_event", side_effect=record):
            with mock.patch.object(self.tier._executor, "submit") as submit:
                self.first = self.actor(self.guard.submit_close)
                self.assertTrue(record_entered.wait(3))
                self.fence = self.guard.completion_fence
                self.pending(event_available=False, submits=0)
                waiting = self.observe_waits()
                second = self.actor(lambda: self.guard.close(timeout=3))
                self.assertTrue(waiting.wait(3))
                self.assertTrue(self.tier._lock.acquire(timeout=1))
                self.tier._lock.release()
                record_release.set()
                self.assertIs(self.joined(self.first, error=RuntimeError)["error"], error)
                result = self.joined(second, error=KVLifecycleError)
                self.assertIs(result["error"].__cause__, error)
                self.assertEqual(submit.call_count, 0)
        self.assertEqual(self.fence.submission_state, "SUBMIT_FAILED")
        self.assertEqual(self.fence.status, "failed")
        self.assertIsNone(self.guard.completion_event)
        self.assertIsNone(self.fence.io_future)
        self.assertIs(self.tier._execution_guards[self.guard.token], self.guard)
        self.assertIs(self.tier._operations[self.fence.operation_id], self.fence)
        self.assertFalse(self.guard.event_completed)
        with self.assertRaises(KVLifecycleError):
            self.guard.abort()
        with self.assertRaises(KVLifecycleError):
            self.tier.close()
        self.assertFalse(self.tier._closed)
        self.assertEqual(self.end.call_count, 0)


    def test_T06_late_worker_error_cannot_overwrite_submit_error(self):
        self.begin(RuntimeError("canonical submit failure"))
        self.event.wait_error = RuntimeError("late worker wait failed")
        failure_written = threading.Event()
        finish_publication = threading.Event()
        worker_recording = threading.Event()
        self.gates.append(finish_publication)
        original_failed = self.fence.mark_failed
        original_record = self.fence.record_error

        def mark_failed(error, *args, **kwargs):
            value = original_failed(error, *args, **kwargs)
            failure_written.set()
            if not finish_publication.wait(5):
                raise TimeoutError("test did not finish failure publication")
            return value

        def record_error(error):
            worker_recording.set()
            return original_record(error)

        with mock.patch.object(self.fence, "mark_failed", side_effect=mark_failed):
            with mock.patch.object(self.fence, "record_error", side_effect=record_error):
                self.control.release.set()
                self.assertTrue(failure_written.wait(3))
                worker = self.actor(self.control.run)
                self.assertTrue(worker_recording.wait(3))
                self.assertFalse(worker[1]["done"].is_set())
                self.assertIs(self.fence.error, self.control.error)
                self.assertFalse(self.guard.event_completed)
                self.assertEqual(self.end.call_count, 0)
                finish_publication.set()
                self.joined(self.first, error=RuntimeError)
                self.joined(worker)
        self.assertIs(self.control.future.exception(), self.event.wait_error)
        self.assertIs(self.fence.error, self.control.error)
        self.assertEqual(self.fence.submission_state, "SUBMIT_FAILED")
        self.assertEqual(self.fence.status, "failed")
        self.assertIsNone(self.fence.io_future)
        self.assertEqual(self.control.calls, 1)
        self.recovered()


class GuardSubmissionErrorTest(unittest.TestCase):
    """R5.9-E: submission outcome is separate from mutable diagnostics."""

    def setUp(self):
        SharedGuardRecoveryTest.setUp(self)
        self.original = RuntimeError("original submission failure")
        self.secondary = RuntimeError("later diagnostic failure")
        self.addCleanup(self.finish_fixture)

    def finish_fixture(self):
        self.event.ready.set()
        if not self.guard.submitted:
            self.guard.abort()
        self.tier.quiesce(timeout=0.1)
        self.tier.close()

    def reject(self):
        with mock.patch.object(self.tier._executor, "submit",
                               side_effect=self.original) as submit:
            with self.assertRaises(RuntimeError) as caught:
                self.guard.submit_close()
        self.assertIs(caught.exception, self.original)
        self.assertEqual(submit.call_count, 1)
        self.fence = self.guard.completion_fence
        self.assertIs(self.fence._submission_error, self.original)

    def stable_close(self):
        with self.assertRaises(KVLifecycleError) as caught:
            self.guard.close(timeout=0)
        self.assertIs(caught.exception.__cause__, self.original)
        self.assertIs(self.guard.completion_fence, self.fence)
        self.assertIs(self.fence._submission_error, self.original)
        self.assertEqual(self.fence.submission_state, "SUBMIT_FAILED")
        self.assertEqual(self.fence.status, "failed")
        self.assertFalse(self.fence.wait_succeeded)

    def test_T01_first_close_preserves_submit_exception_identity(self):
        self.reject()
        self.stable_close()

    def test_T02_mark_failed_changes_diagnostic_not_close_cause(self):
        self.reject()
        self.stable_close()
        self.fence.mark_failed(self.secondary)
        self.assertIs(self.fence.error, self.secondary)
        self.stable_close()

    def test_T03_record_error_keeps_submission_payload(self):
        self.reject()
        self.fence.record_error(self.secondary)
        self.assertIs(self.fence.error, self.original)
        self.stable_close()

    def test_T04_cancel_and_complete_cannot_replace_failed_outcome(self):
        self.reject()
        self.fence.mark_cancelled()
        with self.assertRaises(KVLifecycleError):
            self.fence.mark_completed()
        self.stable_close()

    def test_T05_concurrent_updates_and_close_observers(self):
        self.reject()
        barrier = threading.Barrier(5)
        actors = []

        def update():
            barrier.wait(timeout=3)
            for _ in range(10):
                self.fence.mark_failed(self.secondary)
                self.fence.record_error(self.secondary)
                self.fence.mark_cancelled()
                with self.assertRaises(KVLifecycleError):
                    self.fence.mark_completed()

        def observe():
            barrier.wait(timeout=3)
            for _ in range(10):
                self.stable_close()

        results = [_publication_actor(actors, fn)
                   for fn in (update, observe, observe, observe)]
        barrier.wait(timeout=3)
        for thread, result in results:
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertNotIn("error", result)
        self.stable_close()
        self.assertEqual(self.end.call_count, 0)

    def test_T06_ordinary_fence_keeps_last_mark_failed_error(self):
        fence = KVOperationFence("ordinary", "request", "test")
        fence.mark_failed(self.original, 1)
        fence.mark_failed(self.secondary, 2)
        self.assertIsNone(fence._submission_error)
        self.assertIsNone(fence.submission_state)
        self.assertIs(fence.error, self.secondary)
        self.assertEqual(fence.completion_epoch, 2)
        with self.assertRaises(KVLifecycleError) as caught:
            fence.wait(timeout_seconds=0)
        self.assertIs(caught.exception.__cause__, self.secondary)

    def test_T07_failure_without_event_proof_preserves_resources(self):
        self.reject()
        self.fence.mark_failed(self.secondary)
        self.stable_close()
        with self.assertRaises(KVLifecycleError):
            self.tier.quiesce(timeout=0)
        SharedGuardRecoveryTest.active(self)
        self.assertIs(self.guard.completion_event, self.event)
        self.assertIsNone(self.fence.io_future)
        self.assertFalse(self.guard.event_completed)
        self.assertEqual(self.end.call_count, 0)

    def test_T08_original_event_proof_allows_existing_recovery_once(self):
        self.reject()
        self.fence.mark_failed(self.secondary)
        SharedGuardRecoveryTest.recovered(self)
        self.assertIs(self.guard.completion_event, self.event)
        self.assertEqual(self.end.call_count, 1)
        self.stable_close()
        self.tier.close()
        self.assertEqual(self.end.call_count, 1)

    def test_T09_duplicate_publication_cannot_replace_result(self):
        from concurrent.futures import Future

        self.reject()
        future = Future()
        for kwargs in ({"error": self.secondary}, {"future": future}):
            with self.assertRaises(KVLifecycleError):
                self.fence.publish_submission(**kwargs)
            self.assertIsNone(self.fence.io_future)
            self.stable_close()


if __name__ == "__main__":
    unittest.main()
