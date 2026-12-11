"""R6.4: actual Dense adapter with CPU tensors and Fake device boundaries."""
import inspect
import threading
import types
import unittest
from contextlib import nullcontext
from concurrent.futures import Future, CancelledError
from unittest import mock

import torch

import tests.test_active_tier_runtime as fixtures
from tests.test_active_tier_coordinator import _GuardProofEvent
from layer_streaming.attention.paged import PagedAttentionOutput
from layer_streaming.kv.errors import KVLifecycleError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.providers.generic_cuda.paged_attention import GenericCUDAPagedAttentionBackend


class DenseDecodeExecutionTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ActiveTierRuntimeTest()
        self.runtime = self.fixture.make_runtime(True, logical_pages=4, hot_pages=4, experimental_dense=True)
        self.state = self.runtime.create_request(64)
        for layer in range(self.fixture.layers):
            key, value = self.fixture.payload(layer, 0, 20)
            self.runtime.append((self.state,), layer, key, value, (20,))
        self.query = torch.ones(1, 2, 4, dtype=torch.float16)
        self.batch = self.runtime.prepare_batch((self.state,), (1,), 0)
        self.execution = self.runtime.execution
        self.events = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        if getattr(self, "unrecoverable_event", False):
            with self.assertRaises(KVLifecycleError):
                self.runtime.close()
            self.assertFalse(self.runtime._closed)
            self.assertEqual(self.runtime.store.active_execution_guards, 1)
            self.runtime.active_tier._executor.shutdown(wait=True)
            return
        for event in self.events:
            event.ready.set()
        self.runtime.active_tier.quiesce(timeout=2)
        self.runtime.close()
        self.runtime.close()
        self.assertEqual(self.runtime.page_pool.allocated_pages, 0)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertFalse(self.runtime.active_tier._operations)

    def event(self):
        event = _GuardProofEvent()
        self.events.append(event)
        self.runtime.active_tier._compute_event_factory = lambda: event
        return event

    def provider(self, request, *, phase):
        self.assertEqual(phase, "decode")
        request.validate()  # Existing real ABI, CPU tensors; no CUDA provider launch.
        self.assertEqual(request.selected_pages.selection_name, "dense")
        self.assertEqual(request.selected_pages.page_valid_tokens.tolist(), [16, 4])
        self.assertEqual(request.batch_view.sequence_lengths.tolist(), [20])
        self.assertEqual(request.batch_view.query_positions.tolist(), [19])
        self.assertIs(request.batch_view.flat_block_table, request.selected_pages.flat_page_ids)
        self.runtime.dispatcher._engine_invoked = True
        self.runtime.dispatcher.last_decision = {
            "selected": "generic_cuda", "attention_backend": "cpu_fake_generic",
            "workload": "decode", "fallback_reason": None}
        return PagedAttentionOutput(
            torch.ones_like(request.query),
            torch.zeros((1, 2)) if request.return_logsumexp else None,
            {"workspace_bytes": 0})

    def execute(self, **kwargs):
        return self.execution._attend_dense_device(
            self.state, 0, self.query, **kwargs)

    def test_success_uses_real_snapshot_ABI_and_single_guard_cleanup(self):
        with mock.patch.object(self.runtime.dispatcher, "execute_device",
                               side_effect=self.provider) as provider:
            with mock.patch.object(self.runtime.store, "end_execution_guard",
                                   wraps=self.runtime.store.end_execution_guard) as end:
                result = self.execute(causal=False, return_logsumexp=True)
        self.assertEqual(provider.call_count, 1)
        self.assertFalse(provider.call_args.args[0].causal)
        self.assertIsNotNone(result.logsumexp)
        self.assertEqual(end.call_count, 1)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(result.provider_metrics["explicit_sync_count"], 1)
        self.assertEqual(result.provider_metrics["dense_guard_close_calls"], 1)
        self.assertEqual(result.provider_metrics["python_attention_wave_count"], 0)
        self.assertEqual(result.provider_metrics["dense_metadata_h2d_bytes"], 0)
        metrics = self.runtime._metrics
        self.assertEqual(metrics.dense_required_pages, 2)
        self.assertEqual(metrics.dense_resident_pages, 2)
        self.assertEqual(sum(metrics._attention_executions.values()), 1)
        self.assertEqual(metrics._last_attention_execution[3], "completed")
        self.assertFalse(metrics._pending_attention)
        # Following append is possible only after this actual adapter's guard drained.
        key, value = self.fixture.payload(0, 20, 1)
        self.runtime.append((self.state,), 0, key, value, (1,))

    def test_CPU_public_route_is_never_dense_and_never_queries_CUDA(self):
        self.assertEqual(self.execution._dense_scope_reason(
            (self.state,), self.query, (1,), "decode"), "device")
        with mock.patch.object(self.execution, "_attend_dense_device",
                               side_effect=AssertionError("CPU entered Dense")):
            result = self.runtime.attend((self.state,), 0, self.query, (1,), phase="decode")
        self.assertEqual(result.provider_metrics["tiered_selected_pages"], 2)

    def test_scope_predicate_with_fake_device_boundary(self):
        runtime = types.SimpleNamespace(
            active_tier_enabled=True, selection=types.SimpleNamespace(name="dense"),
            device=torch.device("cuda:0"), dtype=torch.float16,
            policy=self.runtime.policy, num_query_heads=2, num_kv_heads=1,
            page_size=16, head_dim=4, attention_backend=GenericCUDAPagedAttentionBackend())
        query = types.SimpleNamespace(device=runtime.device, dtype=torch.float16)
        execution = KVExecutionCoordinator(runtime)
        with mock.patch.object(execution, "_dense_device_environment", return_value=None) as env:
            self.assertIsNone(execution._dense_scope_reason((object(),), query, (1,), "decode"))
            self.assertEqual(env.call_count, 1)
            for phase in (None, "prefill", "short_suffix"):
                self.assertEqual(execution._dense_scope_reason(
                    (object(),), query, (1,), phase), "workload")
            for heads in (0, 3):
                runtime.num_kv_heads = heads
                self.assertEqual(execution._dense_scope_reason(
                    (object(),), query, (1,), "decode"), "geometry")
            runtime.num_kv_heads = 1
            for query_heads, kv_heads in ((1, 1), (4, 1), (4, 2), (4, 4)):
                runtime.num_query_heads, runtime.num_kv_heads = query_heads, kv_heads
                for size in (16, 32):
                    runtime.page_size = size
                    for dimension in (1, 256):
                        runtime.head_dim = dimension
                        self.assertIsNone(execution._dense_scope_reason(
                            (object(),), query, (1,), "decode"))
            for field, value in (("head_dim", 0), ("head_dim", 257), ("page_size", 8),
                                 ("page_size", 1),
                                 ("num_query_heads", 0)):
                with mock.patch.object(runtime, field, value):
                    self.assertEqual(execution._dense_scope_reason(
                        (object(),), query, (1,), "decode"), "geometry")
            calls_before_rejection = env.call_count
            class ThirdParty(GenericCUDAPagedAttentionBackend):
                pass
            runtime.attention_backend = ThirdParty()
            self.assertEqual(execution._dense_scope_reason(
                (object(),), query, (1,), "decode"), "provider")
            self.assertEqual(env.call_count, calls_before_rejection)

    def test_CUDA_environment_boundary_is_faked_not_probed(self):
        device = torch.device("cuda:0")
        default = object()
        side = object()
        with mock.patch.object(torch.cuda, "get_allocator_backend", return_value="other"):
            self.assertEqual(self.execution._dense_device_environment(device), "allocator")
        with mock.patch.object(torch.cuda, "get_allocator_backend", return_value="native"):
            with mock.patch.object(torch.cuda, "device", return_value=nullcontext()) as context:
                with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
                    with mock.patch.object(torch.cuda, "current_stream", return_value=side):
                        # R6.7: both the default stream and a side stream are
                        # qualified; only a changed bound stream is rejected.
                        self.assertIsNone(self.execution._dense_device_environment(device))
                        self.assertIsNone(self.execution._dense_device_environment(
                            device, expected_stream=side))
                        self.assertEqual(
                            self.execution._dense_device_environment(
                                device, expected_stream=default), "stream")
                with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                    self.assertEqual(self.execution._dense_device_environment(device), "capture")
                self.assertEqual(context.call_args.args, (device,))
        with mock.patch.object(torch.cuda, "get_allocator_backend", return_value="native"), \
                mock.patch.object(torch.cuda, "device", return_value=nullcontext()), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
                mock.patch.object(torch.cuda, "current_stream", return_value=default), \
                mock.patch.object(
                    torch.cuda, "default_stream",
                    side_effect=AssertionError("default stream queried")):
            self.assertIsNone(self.execution._dense_device_environment(device))

    def test_cold_miss_aborts_once_and_never_submits_device_work(self):
        key = self.runtime._tier_registered_key(self.state.block_table.handles[0])
        self.runtime.active_tier.evict(key).wait()
        with mock.patch.object(self.runtime.dispatcher, "execute_device") as provider:
            with mock.patch.object(self.runtime.active_tier._executor, "submit") as submit:
                self.assertIsNone(self.execute())
        provider.assert_not_called()
        submit.assert_not_called()
        self.assertEqual(self.runtime._metrics.dense_ineligible_calls, 1)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        result = self.runtime.attend((self.state,), 0, self.query, (1,), phase="decode")
        self.assertEqual(result.provider_metrics["tiered_selected_pages"], 2)

    def test_corrupt_coverage_never_replays_provider(self):
        with mock.patch.object(self.state, "layer_lengths", [32, 20]):
            with mock.patch.object(self.runtime.dispatcher, "execute_device") as provider:
                with self.assertRaisesRegex(KVLifecycleError, "CORRUPT Dense"):
                    self.execute()
        provider.assert_not_called()
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics.dense_corrupt_calls, 1)

    def test_failed_abort_is_not_retried_and_cannot_fall_back(self):
        key = self.runtime._tier_registered_key(self.state.block_table.handles[0])
        self.runtime.active_tier.evict(key).wait()
        original_begin = self.runtime.active_tier.begin_hot_cache_execution
        guards = []
        def begin(request_id):
            guard = original_begin(request_id)
            guards.append(guard)
            guard.abort = mock.Mock(side_effect=RuntimeError("abort failed"))
            return guard
        with mock.patch.object(self.runtime.active_tier, "begin_hot_cache_execution", side_effect=begin):
            with mock.patch.object(self.runtime.dispatcher, "execute_device") as provider:
                with self.assertRaisesRegex(RuntimeError, "abort failed"):
                    self.execute()
        provider.assert_not_called()
        self.assertEqual(guards[0].abort.call_count, 1)
        self.assertFalse(guards[0].submitted)
        self.assertFalse(guards[0].closed)
        # Restore the real pre-submission abort only for explicit test cleanup.
        del guards[0].abort
        guards[0].abort()

    def test_guard_acquisition_failure_does_not_build_metadata_or_replay(self):
        with mock.patch.object(self.runtime.active_tier, "begin_hot_cache_execution",
                               side_effect=KVLifecycleError("guard unavailable")):
            with mock.patch.object(self.execution, "_build_dense_device_view") as metadata:
                with self.assertRaisesRegex(KVLifecycleError, "guard unavailable"):
                    self.execute()
        metadata.assert_not_called()
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_host_validator_rejects_inflight_and_orphan_writes(self):
        handle = self.state.block_table.handles[0]
        descriptor = self.runtime.page_pool.descriptor(handle)
        key = self.runtime._tier_registered_key(handle)
        location = self.runtime.store._record(key).locations[0]
        slot = self.runtime.store._slot_record(location.gpu_slot, page_key=key)
        for target, field, value in (
                (descriptor, "inflight_io", 1),
                (slot, "inflight_io", 1),
                (slot, "single_page_write", True),
                (slot, "pending_operations", {"orphan-write"})):
            with self.subTest(field=field):
                with mock.patch.object(target, field, value):
                    with self.assertRaisesRegex(KVLifecycleError, "CORRUPT Dense"):
                        self.execute()
                self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_real_dense_guard_prevents_slot_reuse_during_provider(self):
        key = self.runtime._tier_registered_key(self.state.block_table.handles[0])
        def provider(request, *, phase):
            self.assertEqual(self.runtime.store.active_execution_guards, 1)
            self.assertEqual(self.runtime.store.lru_victims(), ())
            for operation in (
                    lambda: self.runtime.store.release_gpu(key),
                    lambda: self.runtime.store.begin_pending(key, "new-append"),
                    self.runtime.store.close):
                with self.assertRaises(KVLifecycleError):
                    operation()
            return self.provider(request, phase=phase)
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=provider):
            self.execute()

    def test_staged_transaction_and_fence_proofs_are_checked_on_host(self):
        key, value = self.fixture.payload(0, 20, 1)
        self.runtime.append((self.state,), 0, key, value, (1,))
        transaction = self.state.pending_append
        fence = transaction.layer_fences[0]
        entry = self.runtime._tier_pending_appends[self.state.request_id][0]
        for target, field, value in (
                (transaction, "token_count", 2), (transaction, "start", 19),
                (transaction, "completed_layers", set()),
                (fence, "wait_succeeded", False), (fence, "kind", "other"),
                (fence, "error", RuntimeError("append error")),
                (fence, "status", "failed")):
            with self.subTest(field=field):
                with mock.patch.object(target, field, value):
                    with self.assertRaisesRegex(KVLifecycleError, "CORRUPT Dense"):
                        self.execute()
        for field, value in (("operation", "wrong-transaction"), ("write_inflight", True)):
            with mock.patch.dict(entry, {field: value}):
                with self.assertRaisesRegex(KVLifecycleError, "CORRUPT Dense"):
                    self.execute()
        guard = self.runtime.active_tier.begin_hot_cache_execution(self.state.request_id)
        try:
            # CPU fixture does not waive the real CUDA fence-handle contract.
            with mock.patch.object(self.runtime, "device", torch.device("cuda:0")):
                with self.assertRaisesRegex(KVLifecycleError, "staged Fence handle"):
                    self.execution._dense_validate_and_snapshot(self.state, 0, guard=guard)
                with mock.patch.object(fence, "source_handles", (entry["handle"],)):
                    snapshot = self.execution._dense_validate_and_snapshot(self.state, 0, guard=guard)
                    self.assertTrue(snapshot["eligible"])
                    self.assertEqual(snapshot["valid_tokens"], (16, 5))
        finally:
            guard.abort()

    def test_staged_single_page_and_cross_page_boundaries(self):
        for length in (1, 15, 16, 31, 32):
            with self.subTest(length=length):
                runtime = self.fixture.make_runtime(True, logical_pages=4, hot_pages=4, experimental_dense=True)
                try:
                    state = runtime.create_request(64)
                    for layer in range(self.fixture.layers):
                        key, value = self.fixture.payload(layer, 0, length)
                        runtime.append((state,), layer, key, value, (length,))
                    key, value = self.fixture.payload(0, length, 1)
                    runtime.append((state,), 0, key, value, (1,))
                    guard = runtime.active_tier.begin_hot_cache_execution(state.request_id)
                    try:
                        snapshot = runtime.execution._dense_validate_and_snapshot(state, 0, guard=guard)
                        self.assertTrue(snapshot["eligible"])
                        self.assertEqual(sum(snapshot["valid_tokens"]), length + 1)
                        self.assertEqual(snapshot["staged_rows"], 1)
                        self.assertEqual(snapshot["staged_mask"][-1], True)
                    finally:
                        guard.abort()
                    key, value = self.fixture.payload(1, length, 1)
                    runtime.append((state,), 1, key, value, (1,))
                    self.assertIsNone(state.pending_append)
                    self.assertEqual(state.sequence_length, length + 1)
                finally:
                    runtime.close()
                    self.assertEqual(runtime.store.active_execution_guards, 0)
                    self.assertEqual(runtime.page_pool.allocated_pages, 0)

    def test_committed_cold_pages_after_cross_page_growth_are_safe_misses(self):
        runtime = self.fixture.make_runtime(True, logical_pages=4, hot_pages=2)
        try:
            state = runtime.create_request(64)
            for start, count in ((0, 32), (32, 1)):
                for layer in range(self.fixture.layers):
                    key, value = self.fixture.payload(layer, start, count)
                    runtime.append((state,), layer, key, value, (count,))
            guard = runtime.active_tier.begin_hot_cache_execution(state.request_id)
            try:
                snapshot = runtime.execution._dense_validate_and_snapshot(state, 1, guard=guard)
                self.assertFalse(snapshot["eligible"])
                self.assertEqual(snapshot["reason"], "capacity")
                self.assertEqual(snapshot["valid_tokens"], (16, 16, 1))
                self.assertEqual(snapshot["staged_rows"], 0)
                self.assertIsNone(state.pending_append)
            finally:
                guard.abort()
        finally:
            runtime.close()
            self.assertEqual(runtime.page_pool.allocated_pages, 0)

    def test_session_close_after_dense_failure_keeps_request_until_event_proof(self):
        from layer_streaming.generation_session import GenerationSession, GenerationSessionState
        from layer_streaming.kv.api import RequestKVCacheV1
        event = self.event()
        executor = types.SimpleNamespace(
            kv_cache=RequestKVCacheV1(self.runtime, self.state), finish=lambda: None)
        session = GenerationSession(executor, object(), input_device="cpu")
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with mock.patch.object(self.runtime.active_tier._executor, "submit",
                                   side_effect=RuntimeError("submit failed")):
                with self.assertRaisesRegex(RuntimeError, "submit failed"):
                    self.execute()
        real_quiesce = self.runtime.quiesce
        self.runtime.prefetch_timeout_seconds = 0
        with mock.patch.object(self.runtime, "quiesce", side_effect=lambda: real_quiesce(timeout_seconds=0)):
            with self.assertRaises(KVLifecycleError):
                session.close()
        self.assertEqual(session.state, GenerationSessionState.CLOSED)
        self.assertFalse(self.runtime._closed)
        self.assertTrue(self.runtime.request_table.owns(self.state))
        self.assertEqual(self.runtime.page_pool.allocated_pages, 2)
        self.assertEqual(self.runtime.store.active_execution_guards, 1)
        event.ready.set()
        self.runtime.prefetch_timeout_seconds = 2
        self.runtime.close()
        self.assertTrue(self.runtime._closed)
        self.assertIs(session.close(), session)

    def test_metadata_creation_partial_failure_uses_close_not_abort(self):
        original = torch.tensor
        calls = []
        def fail_second(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("partial metadata upload")
            return original(*args, **kwargs)
        with mock.patch.object(torch, "tensor", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "partial metadata upload"):
                self.execute()
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.runtime._metrics.dense_guard_close_calls, 1)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")

    def test_provider_error_primary_worker_error_secondary_and_recoverable(self):
        event = self.event()
        event.wait_error = RuntimeError("worker Event failure")
        original = RuntimeError("provider partially submitted")
        diagnostic = RuntimeError("diagnostic sink failed too")
        sink = mock.Mock()
        sink.record.side_effect = diagnostic
        def fail(request, *, phase):
            self.provider(request, phase=phase)
            raise original
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=fail), mock.patch.object(
                self.runtime._metrics, "_route_event_sink", sink):
            with self.assertRaises(RuntimeError) as caught:
                self.execute()
        self.assertIs(caught.exception, original)
        self.assertTrue(original.kv_cleanup_errors)
        self.assertIs(original.kv_cleanup_errors[0], event.wait_error)
        self.assertIs(original.kv_cleanup_errors[-1], diagnostic)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertIs(guard.completion_event, event)
        self.assertFalse(guard.event_completed)
        self.assertFalse(guard.closed)
        self.assertEqual(len(self.runtime.active_tier._operations), 1)
        self.assertEqual(sum(self.runtime._metrics._attention_executions.values()), 1)
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")

    def test_proven_event_cleanup_failure_recovers_without_duplicate_release(self):
        original_end = self.runtime.store.end_execution_guard
        attempts, effects = [], []
        def end(token):
            attempts.append(token)
            original_end(token)
            effects.append(token)
            raise RuntimeError("post-release cleanup error")
        with mock.patch.object(self.runtime.store, "end_execution_guard", side_effect=end):
            with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
                with self.assertRaisesRegex(RuntimeError, "post-release cleanup error"):
                    self.execute()
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.event_completed)
        self.assertFalse(guard.closed)
        self.assertFalse(self.runtime.store.has_execution_guard(guard.token))
        with mock.patch.object(self.runtime.store, "end_execution_guard", wraps=original_end) as retry_end:
            self.runtime.active_tier.quiesce(timeout=2)
        retry_end.assert_not_called()
        self.assertEqual(attempts, [guard.token])
        self.assertEqual(effects, [guard.token])
        self.assertTrue(guard.closed)
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")

    def test_close_timeout_does_not_release_or_report_success(self):
        event = self.event()
        self.runtime.prefetch_timeout_seconds = 0
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with self.assertRaises(KVLifecycleError):
                self.execute()
        self.assertTrue(event.started.wait(2))
        self.assertEqual(self.runtime.store.active_execution_guards, 1)
        self.assertEqual(self.runtime._metrics.dense_guard_close_calls, 1)
        self.assertFalse(self.runtime._metrics._pending_attention)
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")
        self.runtime.prefetch_timeout_seconds = 2

    def test_submit_failure_never_retries_worker_or_releases_without_proof(self):
        event = self.event()
        original = RuntimeError("Executor submit failed")
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with mock.patch.object(self.runtime.active_tier._executor, "submit",
                                   side_effect=original) as submit:
                with self.assertRaises(RuntimeError) as caught:
                    self.execute()
        self.assertIs(caught.exception, original)
        self.assertEqual(submit.call_count, 1)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertFalse(guard.event_completed)
        self.assertIs(guard.completion_event, event)
        self.assertEqual(guard.completion_fence.status, "failed")
        self.assertIs(guard.completion_fence._submission_error, original)
        event.query_error = RuntimeError("query failed")
        with self.assertRaisesRegex(RuntimeError, "query failed"):
            self.runtime.active_tier.quiesce(timeout=0)
        self.assertFalse(guard.event_completed)
        self.assertIs(guard.completion_event, event)
        self.assertIs(guard.completion_fence._submission_error, original)
        event.query_error = None

    def test_lost_future_late_worker_cannot_duplicate_cleanup(self):
        event = self.event()
        queued = []
        original = RuntimeError("enqueued but submit raised")
        def submit(function, *args):
            queued.append((function, args))
            raise original
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with mock.patch.object(self.runtime.active_tier._executor, "submit", side_effect=submit) as submissions:
                with self.assertRaises(RuntimeError) as caught:
                    self.execute()
        self.assertIs(caught.exception, original)
        self.assertEqual(submissions.call_count, 1)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertIs(guard.completion_event, event)
        self.assertFalse(guard.event_completed)
        self.assertFalse(guard.closed)
        event.ready.set()
        function, args = queued[0]
        with mock.patch.object(self.runtime.store, "end_execution_guard",
                               wraps=self.runtime.store.end_execution_guard) as end:
            function(*args)
            function(*args)
            self.runtime.active_tier.quiesce(timeout=2)
        self.assertEqual(end.call_count, 1)
        self.assertTrue(guard.closed)
        self.assertTrue(guard.event_completed)
        self.assertIs(guard.completion_fence._submission_error, original)
        self.assertEqual(guard.completion_fence.status, "failed")

    def test_cancelled_future_callback_waits_for_original_event(self):
        event = self.event()
        future = Future()
        future.cancel()
        errors = []
        def run():
            try:
                self.execute()
            except BaseException as error:
                errors.append(error)
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with mock.patch.object(self.runtime.active_tier._executor, "submit", return_value=future) as submit:
                with mock.patch.object(self.runtime.store, "end_execution_guard",
                                       wraps=self.runtime.store.end_execution_guard) as end:
                    thread = threading.Thread(target=run)
                    thread.start()
                    try:
                        self.assertTrue(event.started.wait(2))
                        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
                        self.assertIs(guard.completion_event, event)
                        self.assertIs(guard.completion_fence.io_future, future)
                        self.assertFalse(guard.event_completed)
                        self.assertFalse(guard.closed)
                        self.assertEqual(self.runtime.store.active_execution_guards, 1)
                        self.assertEqual(end.call_count, 0)
                    finally:
                        event.ready.set()
                        thread.join(2)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual(end.call_count, 1)
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], CancelledError)
        self.assertTrue(guard.event_completed)
        self.assertTrue(guard.closed)
        # Existing Fence.wait records the CancelledError as failed after the
        # callback's cancellation cleanup; neither terminal status is proof.
        self.assertEqual(guard.completion_fence.status, "failed")
        self.assertIs(guard.completion_fence.error, errors[0])
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")

    def test_Event_record_failure_is_retained_without_new_proof(self):
        original = RuntimeError("record failed")
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with mock.patch.object(self.runtime.active_tier, "_record_compute_event",
                                   side_effect=original):
                with self.assertRaises(RuntimeError) as caught:
                    self.execute()
        self.assertIs(caught.exception, original)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertIsNone(guard.completion_event)
        self.assertFalse(guard.closed)
        # No valid Event can be manufactured for recovery. Isolate this fixture
        # from ordinary cleanup; retain its records as the fail-closed assertion.
        self.unrecoverable_event = True

    def test_metrics_sink_failure_is_one_failed_call_after_safe_guard_release(self):
        sink = mock.Mock()
        sink.record.side_effect = RuntimeError("route sink failed")
        self.runtime._metrics._route_event_sink = sink
        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=self.provider):
            with self.assertRaisesRegex(RuntimeError, "route sink failed"):
                self.execute()
        self.runtime._metrics._route_event_sink = None
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(sum(self.runtime._metrics._attention_executions.values()), 1)
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")
        self.assertFalse(self.runtime._metrics._pending_attention)

    def test_host_helper_source_has_no_direct_device_operations(self):
        source = inspect.getsource(KVExecutionCoordinator._dense_validate_and_snapshot)
        for forbidden in ("torch.tensor", ".tolist(", ".item(", ".cpu(", "torch.cuda"):
            self.assertNotIn(forbidden, source)

    def test_metadata_upload_counter_excludes_device_fill_allocations(self):
        guard = self.runtime.active_tier.begin_hot_cache_execution(self.state.request_id)
        try:
            snapshot = self.execution._dense_validate_and_snapshot(self.state, 0, guard=guard)
            tensor, ones, zeros = torch.tensor, torch.ones, torch.zeros
            uploaded, filled = [], []
            # Only allocation boundaries are Fake: the actual production
            # snapshot, metadata builder, batch builder and counter all run.
            def upload(values, *, dtype, device):
                self.assertEqual(torch.device(device).type, "cuda")
                result = tensor(values, dtype=dtype, device="cpu")
                uploaded.append(result.numel() * result.element_size())
                return result
            def fill(factory, count, *, dtype, device):
                self.assertEqual(torch.device(device).type, "cuda")
                result = factory(count, dtype=dtype, device="cpu")
                filled.append(result.numel() * result.element_size())
                return result
            with mock.patch.object(torch, "tensor", side_effect=upload):
                with mock.patch.object(torch, "ones", side_effect=lambda *a, **kw: fill(ones, *a, **kw)):
                    with mock.patch.object(torch, "zeros", side_effect=lambda *a, **kw: fill(zeros, *a, **kw)):
                        selected = self.execution._build_dense_device_view(snapshot, device="cuda:0")
                        batch = self.execution._dense_batch_from_snapshot(
                            self.state, 0, snapshot, selected, "cuda:0")
            self.assertEqual(batch.sequence_lengths.tolist(), [20])
            self.assertEqual(sum(uploaded), 53 * snapshot["required_pages"] + 32)
            self.assertEqual(self.runtime._metrics.dense_metadata_h2d_bytes, sum(uploaded))
            self.assertEqual(sum(filled), 5 * snapshot["required_pages"])
        finally:
            guard.abort()


if __name__ == "__main__":
    unittest.main()
