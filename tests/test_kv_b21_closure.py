"""B2.1 close retries and per-call Attention observation races."""

import threading
import unittest
from unittest import mock

import torch

from layer_streaming.kv.errors import KVLifecycleError
from layer_streaming.kv.fence import KVOperationFence
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


class Event:
    def __init__(self, *outcomes, synchronize_error=None):
        self.outcomes = list(outcomes)
        self.synchronize_error = synchronize_error

    def query(self):
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def synchronize(self):
        if self.synchronize_error is not None:
            raise self.synchronize_error


class TrackingFence(KVOperationFence):
    def __setattr__(self, name, value):
        if (name == "cuda_event" and value is None
                and getattr(self, "cuda_event", None) is not None):
            self.release_count = getattr(self, "release_count", 0) + 1
        super().__setattr__(name, value)


class BlockingQueryEvent:
    def __init__(self):
        self.query_entered = threading.Event()
        self.allow_query_return = threading.Event()
        self.second_query_entered = threading.Event()
        self.query_count = 0
        self.lock = threading.Lock()

    def query(self):
        with self.lock:
            self.query_count += 1
            count = self.query_count
        if count == 1:
            self.query_entered.set()
            if not self.allow_query_return.wait(timeout=2):
                raise TimeoutError("query gate timed out")
        else:
            self.second_query_entered.set()
        return True


class B21ClosureTest(unittest.TestCase):
    def runtime(self, *, tiered=False):
        page_bytes = 2 * 1 * 1 * 16 * 4 * 2
        policy = KVPolicy(
            storage="gpu_cpu" if tiered else "gpu", dtype="fp16",
            selection="none", reuse="request_only",
            attention_backend="reference_paged_exact", page_size=16,
            gpu_hot_budget_bytes=page_bytes if tiered else 0,
            cpu_budget_bytes=page_bytes if tiered else 0,
            gpu_high_watermark_bytes=page_bytes if tiered else 0,
        )
        return PagedKVRuntime(
            layer_count=1, num_query_heads=2, num_kv_heads=1,
            head_dim=4, page_count=1, page_size=16, dtype=torch.float16,
            device="cpu", policy=policy, allow_reference=True,
            tier_tensor_factory=(lambda shape, **kwargs: torch.empty(
                shape, dtype=kwargs["dtype"], device="cpu"
            )) if tiered else None,
        )

    @staticmethod
    def observe(runtime, event):
        fence = runtime.ownership._fence("attention_call", cuda_event=event)
        runtime.ownership._remember_fence(fence)
        runtime._metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        return fence

    def race(self, left, right):
        barrier = threading.Barrier(3)
        results = []
        errors = []

        def run(action):
            try:
                barrier.wait(timeout=2)
                results.append(action())
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=run, args=(action,))
                   for action in (left, right)]
        for thread in threads:
            thread.start()
        barrier.wait(timeout=2)
        for thread in threads:
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive(), "Runtime operation deadlocked")
        self.assertEqual(errors, [])
        return results

    def test_store_close_failure_retries_after_ownership_closed(self):
        runtime = self.runtime()
        original = runtime.store.close
        calls = 0

        def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("store close failed")
            original()

        with mock.patch.object(runtime.store, "close", side_effect=flaky):
            with self.assertRaisesRegex(RuntimeError, "store close failed"):
                runtime.close()
            self.assertFalse(runtime._closed)
            self.assertEqual(runtime.ownership.attention_pins, [])
            runtime.close()
            runtime.close()
        self.assertEqual(calls, 2)
        self.assertTrue(runtime._closed)

    def test_cpu_store_close_failure_retries_without_reclosing_gpu_store(self):
        runtime = self.runtime(tiered=True)
        original = runtime.cpu_store.close
        calls = 0

        def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("CPU store close failed")
            original()

        with mock.patch.object(runtime.cpu_store, "close", side_effect=flaky):
            with self.assertRaisesRegex(RuntimeError, "CPU store close failed"):
                runtime.close()
            self.assertFalse(runtime._closed)
            self.assertTrue(runtime.store._closed)
            runtime.close()
        self.assertEqual(calls, 2)
        self.assertTrue(runtime._closed)

    def test_two_store_close_errors_preserve_primary_and_cleanup_error(self):
        runtime = self.runtime(tiered=True)
        original_gpu = runtime.store.close
        original_cpu = runtime.cpu_store.close
        gpu_calls = cpu_calls = 0

        def gpu_close():
            nonlocal gpu_calls
            gpu_calls += 1
            if gpu_calls == 1:
                raise RuntimeError("GPU store failure")
            original_gpu()

        def cpu_close():
            nonlocal cpu_calls
            cpu_calls += 1
            if cpu_calls == 1:
                raise RuntimeError("CPU store failure")
            original_cpu()

        with mock.patch.object(runtime.store, "close", side_effect=gpu_close), \
                mock.patch.object(runtime.cpu_store, "close", side_effect=cpu_close):
            with self.assertRaisesRegex(RuntimeError, "GPU store failure") as caught:
                runtime.close()
            self.assertIn("CPU store failure", str(caught.exception.kv_cleanup_errors[0]))
            self.assertFalse(runtime._closed)
            runtime.close()
        self.assertTrue(runtime._closed)

    def test_quiesce_failure_retries_without_premature_close(self):
        runtime = self.runtime()
        with mock.patch.object(runtime.ownership, "quiesce",
                               side_effect=RuntimeError("quiesce failed")):
            with self.assertRaisesRegex(RuntimeError, "quiesce failed"):
                runtime.close()
        self.assertFalse(runtime._closed)
        self.assertFalse(runtime.store._closed)
        runtime.close()
        self.assertTrue(runtime._closed)

    def test_unfinished_event_survives_close_then_reap(self):
        runtime = self.runtime()
        event = Event(False)
        fence = self.observe(runtime, event)
        runtime.close()
        self.assertIs(fence.cuda_event, event)
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["pending_calls"], 1)
        event.outcomes[:] = [True]
        runtime.close()
        self.assertIsNone(fence.cuda_event)
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["pending_calls"], 0)

    def test_query_error_then_success_keeps_diagnostic(self):
        runtime = self.runtime()
        fence = self.observe(runtime, Event(RuntimeError("query failed"), True))
        self.assertFalse(runtime.confirm_attention_execution(fence.operation_id))
        self.assertIsInstance(fence.query_error, RuntimeError)
        self.assertIsNone(fence.error)
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["pending_calls"], 0)
        self.assertIsNone(fence.cuda_event)
        self.assertFalse(runtime.confirm_attention_execution(fence.operation_id))
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["total_calls"], 1)
        runtime.close()

    def test_query_error_then_successful_wait_confirms_same_fence(self):
        runtime = self.runtime()
        fence = self.observe(runtime, Event(RuntimeError("query failed"), True))
        self.assertFalse(runtime.confirm_attention_execution(fence.operation_id))
        self.assertIs(runtime.wait_attention_fence(fence.operation_id), fence)
        self.assertTrue(fence.wait_succeeded)
        self.assertIsNone(fence.cuda_event)
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["pending_calls"], 0)
        self.assertEqual(summary["executions"][0]["status"], "completed")
        runtime.close()

    def test_query_and_wait_fail_keep_error_and_event(self):
        runtime = self.runtime()
        fence = self.observe(runtime, Event(RuntimeError("query failed")))
        self.assertFalse(runtime.confirm_attention_execution(fence.operation_id))
        with self.assertRaises(KVLifecycleError):
            runtime.wait_attention_fence(fence.operation_id)
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["pending_calls"], 1)
        self.assertEqual(summary["failed_calls"], 1)
        self.assertIsNotNone(fence.cuda_event)
        self.assertIsNotNone(fence.query_error)
        self.assertIsNotNone(fence.error)
        runtime.close()

    def test_actual_wait_failure_is_failed_not_completed(self):
        runtime = self.runtime()
        fence = self.observe(runtime, Event(True, synchronize_error=RuntimeError(
            "GPU execution failed")))
        with self.assertRaises(KVLifecycleError):
            runtime.wait_attention_fence(fence.operation_id)
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["failed_calls"], 1)
        self.assertEqual(summary["pending_calls"], 1)
        self.assertIsNotNone(fence.cuda_event)
        runtime.close()

    def test_two_confirmers_and_reap_profile_close_races(self):
        for other in ("confirm", "reap", "profile", "close"):
            with self.subTest(other=other):
                runtime = self.runtime()
                fence = self.observe(runtime, Event(True))
                actions = {
                    "confirm": lambda: runtime.confirm_attention_execution(
                        fence.operation_id),
                    "reap": lambda: runtime.confirm_attention_execution(),
                    "profile": runtime.profile_stats,
                    "close": runtime.close,
                }
                self.race(lambda: runtime.confirm_attention_execution(
                    fence.operation_id), actions[other])
                summary = runtime.profile_stats()["actual_attention_execution_summary"]
                self.assertEqual(summary["total_calls"], 1)
                self.assertEqual(summary["pending_calls"], 0)
                self.assertEqual(summary["executions"][0]["status"], "completed")
                self.assertIsNone(fence.cuda_event)
                runtime.close()

    def test_query_window_serializes_confirm_reap_profile_and_close(self):
        for other in ("confirm", "reap", "profile", "close"):
            with self.subTest(other=other):
                runtime = self.runtime()
                event = BlockingQueryEvent()
                fence = TrackingFence(
                    operation_id=f"query-window-{other}", request_id=1,
                    kind="attention_call", cuda_event=event,
                )
                runtime.ownership._remember_fence(fence)
                runtime._metrics.record_attention_execution(
                    engine="generic_cuda", workload="decode",
                    execution_path="paged_dispatcher", status="submitted",
                    completion_fence=fence,
                )
                errors = []
                second_started = threading.Event()
                second_done = threading.Event()
                actions = {
                    "confirm": lambda: runtime.confirm_attention_execution(
                        fence.operation_id),
                    "reap": lambda: runtime.confirm_attention_execution(),
                    "profile": runtime.profile_stats,
                    "close": runtime.close,
                }

                def first():
                    try:
                        runtime.confirm_attention_execution(fence.operation_id)
                    except BaseException as error:
                        errors.append(error)

                def second():
                    second_started.set()
                    try:
                        actions[other]()
                    except BaseException as error:
                        errors.append(error)
                    second_done.set()

                thread_a = threading.Thread(target=first)
                thread_b = threading.Thread(target=second)
                thread_a.start()
                try:
                    self.assertTrue(event.query_entered.wait(timeout=2))
                    thread_b.start()
                    self.assertTrue(second_started.wait(timeout=2))
                    self.assertFalse(second_done.wait(timeout=0.05))
                    self.assertFalse(event.second_query_entered.is_set())
                    self.assertEqual(event.query_count, 1)
                finally:
                    event.allow_query_return.set()
                    thread_a.join(timeout=2)
                    if thread_b.ident is not None:
                        thread_b.join(timeout=2)
                self.assertFalse(thread_a.is_alive())
                self.assertFalse(thread_b.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(event.query_count, 1)
                self.assertEqual(fence.release_count, 1)
                summary = runtime.profile_stats()["actual_attention_execution_summary"]
                self.assertEqual(summary["pending_calls"], 0)
                self.assertEqual(summary["total_calls"], 1)
                self.assertEqual(summary["executions"][0]["status"], "completed")
                runtime.close()

    def test_commit_and_profile_stats_share_runtime_lock(self):
        runtime = self.runtime()
        state = runtime.create_request(1)
        entered = threading.Event()
        resume = threading.Event()
        profile_done = threading.Event()
        errors = []

        def blocked_commit(_):
            entered.set()
            if not resume.wait(timeout=2):
                raise TimeoutError("commit gate timed out")
            return state

        def commit():
            try:
                runtime.commit(state)
            except BaseException as error:
                errors.append(error)

        def profile():
            try:
                runtime.profile_stats()
            except BaseException as error:
                errors.append(error)
            profile_done.set()

        with mock.patch.object(runtime.ownership, "commit", side_effect=blocked_commit):
            first = threading.Thread(target=commit)
            second = threading.Thread(target=profile)
            first.start()
            try:
                self.assertTrue(entered.wait(timeout=2))
                second.start()
                self.assertFalse(profile_done.wait(timeout=0.05))
            finally:
                resume.set()
                first.join(timeout=2)
                if second.ident is not None:
                    second.join(timeout=2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        runtime.close()

    def test_attend_and_close_serialize(self):
        runtime = self.runtime()
        state = runtime.create_request(1)
        entered = threading.Event()
        resume = threading.Event()
        close_attempted = threading.Event()
        close_done = threading.Event()
        errors = []

        def attend():
            try:
                runtime.attend((state,), 0, torch.zeros(1, 2, 4), (1,))
            except BaseException as error:
                errors.append(error)

        def close():
            close_attempted.set()
            try:
                runtime.close()
            except BaseException as error:
                errors.append(error)
            close_done.set()

        def blocked_attend(**kwargs):
            entered.set()
            self.assertTrue(resume.wait(timeout=2))
            return object()

        with mock.patch.object(runtime.execution, "attend", side_effect=blocked_attend):
            first = threading.Thread(target=attend)
            first.start()
            self.assertTrue(entered.wait(timeout=2))
            second = threading.Thread(target=close)
            second.start()
            self.assertTrue(close_attempted.wait(timeout=2))
            self.assertFalse(close_done.is_set())
            resume.set()
            first.join(timeout=2)
            second.join(timeout=2)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(runtime._closed)


if __name__ == "__main__":
    unittest.main()
