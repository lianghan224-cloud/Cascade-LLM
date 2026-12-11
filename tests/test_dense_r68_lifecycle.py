"""R6.8 v2: Dense caller-stream lifecycle closure (CPU/Fake only; no CUDA).

Covers U-1 readiness admission/forwarding, U-2 provider admission + escaped-stream
join, U-10/G05/G08 retention and close/wait invariants.  The stream/queue model is
the existing deterministic one in ``tests.test_dense_side_stream_contract``; the
module is imported under an alias so unittest does not rediscover its TestCase.
"""

import contextlib
import gc
import threading
import types
import unittest
import weakref
from unittest import mock

import torch

import tests.test_active_tier_runtime as fixtures
import tests.test_dense_side_stream_contract as _stream_mod
from tests.test_active_tier_coordinator import _GuardProofEvent
from layer_streaming.attention.paged import PagedAttentionOutput
from layer_streaming.kv.api import FixedBatchKVCache, RequestKVCacheV1
from layer_streaming.kv.errors import KVLifecycleError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.kv.ready import (
    QueryReadyDeclaration,
    capture_query_readiness,
    validate_query_readiness,
)
from layer_streaming.providers.generic_cuda.paged_attention import (
    GenericCUDAPagedAttentionBackend,
)
from layer_streaming.providers.sm86.paged_attention import SM86PagedAttentionBackend

_FakeCuda = _stream_mod._FakeCuda
_FakeStream = _stream_mod._FakeStream
_CudaQuery = _stream_mod._CudaQuery


def _install_dense_fixture(case, add_cleanup=True):
    source = fixtures.ActiveTierRuntimeTest()
    case.fixture = source
    case.runtime = source.make_runtime(True, logical_pages=4, hot_pages=4, experimental_dense=True)
    case.state = case.runtime.create_request(64)
    for layer in range(source.layers):
        key, value = source.payload(layer, 0, 20)
        case.runtime.append((case.state,), layer, key, value, (20,))
    case.execution = case.runtime.execution
    case.query = torch.ones(1, 2, 4, dtype=torch.float16)
    case.provider_requests = []
    case._query = _stream_mod.DenseStreamBindingTest._query.__get__(case, type(case))
    case._guard_event = _stream_mod.DenseStreamBindingTest._guard_event.__get__(case, type(case))
    if add_cleanup:
        case.addCleanup(lambda: _stream_mod.DenseStreamBindingTest.cleanup(case))


def _decision(case):
    case.runtime.dispatcher._engine_invoked = True
    case.runtime.dispatcher.last_decision = {
        "selected": "generic_cuda", "attention_backend": "cpu_fake_generic",
        "workload": "decode", "fallback_reason": None}


class _DenseRunMixin:
    """Fake-CUDA run helpers shared by plain and retention TestCases."""

    def _run(self, fake, *, provider=None, tensor_side_effect=None):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(self.runtime, "device", fake.device))
        stack.enter_context(mock.patch.object(self.runtime.store, "device", fake.device))
        stack.enter_context(mock.patch.object(
            self.runtime.dispatcher, "execute_device",
            side_effect=provider if provider is not None else self._provider(fake)))
        stack.enter_context(fake)
        if tensor_side_effect is not None:
            stack.enter_context(mock.patch.object(
                torch, "tensor", side_effect=tensor_side_effect))
        return stack

    def _provider(self, fake):
        def execute(request, *, phase):
            self.assertEqual(phase, "decode")
            self.provider_requests.append(request)
            fake.enqueue("launch")
            _decision(self)
            return PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0})
        return execute

    def _capture(self, fake, producer, query):
        fake.set_current(producer)
        try:
            return capture_query_readiness(query)
        finally:
            fake.set_current(fake.side)

    def _same_ticket(self, fake, query):
        return self._capture(fake, fake.side, query)


class _FakeDenseCase(_DenseRunMixin, unittest.TestCase):
    """Shared fake-Dense setup; never collected as a production TestCase."""

    def setUp(self):
        _install_dense_fixture(self)


class DenseReadinessAdmissionTest(_FakeDenseCase):
    """U-1: only a validated, producer-site ready-Q declaration is admitted."""

    def test_same_stream_ticket_runs_dense(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        with self._run(fake):
            ticket = self._capture(fake, fake.side, query)
            result = self.execution._attend_dense_device(
                self.state, 0, query, query_ready=ticket)
        self.assertIsNotNone(result)
        self.assertEqual(result.provider_metrics["dense_query_ready"], "same_stream")
        self.assertEqual(len(self.provider_requests), 1)
        self.assertEqual(fake.side.waits, [])
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_cross_stream_ticket_is_ordered_before_kernel(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        producer = _FakeStream("cuda:0", 91)
        with self._run(fake):
            ticket = self._capture(fake, producer, query)
            result = self.execution._attend_dense_device(
                self.state, 0, query, query_ready=ticket)
        self.assertIsNotNone(result)
        self.assertEqual(result.provider_metrics["dense_query_ready"], "producer_stream")
        dependency = [event for event in fake.events
                      if event.recorded_stream is producer]
        self.assertEqual(len(dependency), 1)
        self.assertIn(dependency[0], fake.side.waits)
        launch = [op for op in fake.ops if op.tag == "launch"][0]
        guard = self._guard_event(fake, fake.side)
        self.assertIn(launch, guard.covered)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_unrecorded_caller_event_is_rejected_before_kernel(self):
        # codex-ready-event-repro.py: an unrecorded Event must not be accepted
        # as readiness; Q-producer work would remain unfinished.
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        producer = _FakeStream("cuda:0", 92)
        fake.enqueue("Q_producer_not_ready", stream=producer)
        unrecorded = fake._event()
        with self._run(fake):
            with self.assertRaisesRegex(
                    KVLifecycleError, "invalid query readiness declaration"):
                self.execution._attend_dense_device(
                    self.state, 0, query, query_ready=unrecorded)
        self.assertEqual(self.provider_requests, [])
        self.assertEqual(fake.ops_on(fake.side), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics.dense_corrupt_calls, 1)

    def test_foreign_device_ticket_is_rejected_before_kernel(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        other = _CudaQuery(torch.ones(1, 2, 4, dtype=torch.float16), fake, "cuda:1")
        with self._run(fake):
            ticket = capture_query_readiness(other)
            with self.assertRaisesRegex(
                    KVLifecycleError, "query readiness device mismatch"):
                self.execution._attend_dense_device(
                    self.state, 0, query, query_ready=ticket)
        self.assertEqual(self.provider_requests, [])
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_direct_ticket_construction_is_not_allowed(self):
        # Supply the complete constructor signature: a missing-argument
        # TypeError would never execute the token gate under test (C4).
        query = torch.ones(1, dtype=torch.float16)
        with self.assertRaisesRegex(TypeError, "must be created by capture_query_readiness"):
            QueryReadyDeclaration(
                _FakeStream("cuda:0", 1), "cuda:0", query.data_ptr(),
                tuple(query.shape), query.dtype, tuple(query.stride()),
                query.storage_offset(), weakref.ref(query))

    def test_invalid_readiness_is_rejected_before_cold_miss_path(self):
        # A cold/ineligible return must not run before readiness validation:
        # otherwise an invalid declaration would be laundered into Tiered.
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_validate_and_snapshot",
                side_effect=AssertionError("cold path reached first")):
            with self.assertRaisesRegex(
                    KVLifecycleError, "invalid query readiness declaration"):
                self.execution._attend_dense_device(
                    self.state, 0, query, query_ready=fake._event())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics.dense_corrupt_calls, 1)

    def test_post_capture_mutation_is_rejected(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        with fake:
            ticket = capture_query_readiness(query)
        with self.assertRaises(AttributeError):
            ticket.stream = fake.default
        with self.assertRaises(AttributeError):
            ticket._data_ptr = 0

    def test_unrelated_query_replay_is_rejected(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        other = _CudaQuery(
            torch.ones(1, 2, 4, dtype=torch.float16) * 2, fake)
        with self._run(fake):
            ticket = self._same_ticket(fake, query)
            with self.assertRaisesRegex(
                    KVLifecycleError, "belongs to another query"):
                self.execution._attend_dense_device(
                    self.state, 0, other, query_ready=ticket)
        self.assertEqual(self.provider_requests, [])
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_untrusted_ticket_without_token_is_rejected(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        forged = object.__new__(QueryReadyDeclaration)
        object.__setattr__(forged, "_stream", fake.side)
        object.__setattr__(forged, "_device", torch.device("cuda:0"))
        object.__setattr__(forged, "_data_ptr", query.data_ptr())
        object.__setattr__(forged, "_shape", tuple(query.shape))
        object.__setattr__(forged, "_dtype", query.dtype)
        object.__setattr__(forged, "_token", None)
        object.__setattr__(forged, "_frozen", True)
        with self._run(fake):
            with self.assertRaisesRegex(
                    KVLifecycleError, "untrusted query readiness"):
                self.execution._attend_dense_device(
                    self.state, 0, query, query_ready=forged)
        self.assertEqual(self.provider_requests, [])

    def test_non_contiguous_public_read_requires_readiness_edge_first(self):
        # Codex B: a non-contiguous Fake Q queues a copy/read; the producer
        # dependency must be ordered before that read, not after it.
        fake = _FakeCuda(start="side")
        fake.require_readiness_before_read = True
        producer = _FakeStream("cuda:0", 95)
        base = torch.ones(1, 4, 2, dtype=torch.float16).transpose(1, 2)
        query = _CudaQuery(base, fake)
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_scope_reason", return_value=None):
            ticket = self._capture(fake, producer, query)
            result = self.execution.attend(
                (self.state,), 0, query, (1,), phase="decode",
                query_ready=ticket)
        self.assertIsNotNone(result)
        self.assertEqual(len(self.provider_requests), 1)
        self.assertEqual(
            result.provider_metrics["dense_query_ready"], "producer_stream")

    def test_invalid_readiness_fails_even_when_scope_reason_is_other(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_scope_reason",
                return_value="provider"):
            with self.assertRaisesRegex(
                    KVLifecycleError, "invalid query readiness declaration"):
                self.execution.attend(
                    (self.state,), 0, query, (1,), phase="decode",
                    query_ready=fake._event())
        self.assertEqual(self.runtime._metrics.dense_corrupt_calls, 1)

    def test_cold_miss_with_no_device_work_aborts_guard(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        cold = {"eligible": False, "reason": "cold_prefix",
                "required_pages": 2, "resident_pages": 0, "staged_rows": 0,
                "valid_tokens": [16, 4]}
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_validate_and_snapshot",
                return_value=cold):
            result = self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._same_ticket(fake, query))
        self.assertIsNone(result)
        self.assertEqual(fake.ops, [])  # a no-work abort really queued no reads
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(
            self.runtime._metrics.dense_ineligible_reasons.get("cold_prefix"), 1)

    def test_cross_stream_public_path_registers_source_storage(self):
        fake = _FakeCuda(start="side")
        fake.require_readiness_before_read = True
        producer = _FakeStream("cuda:0", 96)
        base = torch.ones(1, 4, 2, dtype=torch.float16).transpose(1, 2)
        query = _CudaQuery(base, fake)
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_scope_reason", return_value=None):
            ticket = self._capture(fake, producer, query)
            result = self.execution.attend(
                (self.state,), 0, query, (1,), phase="decode",
                query_ready=ticket)
        self.assertIsNotNone(result)
        self.assertIn(fake.side, fake.record_stream_calls)
        self.assertLessEqual(
            fake.record_stream_calls.index(fake.side) + 1, len(fake.record_stream_calls))
        self.assertEqual(len(self.provider_requests), 1)

    def test_registration_failure_rejects_before_consumer_read(self):
        fake = _FakeCuda(start="side")
        fake.fail_record_stream = True
        fake.require_readiness_before_read = True
        producer = _FakeStream("cuda:0", 97)
        query = _CudaQuery(torch.ones(1, 2, 4, dtype=torch.float16), fake)
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_scope_reason", return_value=None):
            ticket = self._capture(fake, producer, query)
            with self.assertRaisesRegex(
                    KVLifecycleError, "storage registration failed"):
                self.execution.attend(
                    (self.state,), 0, query, (1,), phase="decode",
                    query_ready=ticket)
        self.assertEqual(self.provider_requests, [])
        self.assertFalse([op for op in fake.ops if op.tag in {"copy", "h2d", "launch"}])
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_valid_ticket_orders_for_documented_tiered_fallback(self):
        fake = _FakeCuda(start="side")
        producer = _FakeStream("cuda:0", 98)
        query = self._query(fake)
        with self._run(fake), mock.patch.object(
                self.execution, "_dense_scope_reason", return_value="provider"):
            ticket = self._capture(fake, producer, query)
            result = self.execution.attend(
                (self.state,), 0, query, (1,), phase="decode",
                query_ready=ticket)
        self.assertIsNotNone(result)
        self.assertIn(fake.side, fake.record_stream_calls)
        self.assertEqual(len(self.provider_requests), 0)
        self.assertEqual(
            self.runtime._metrics.dense_ineligible_reasons.get("provider"), 1)

    def test_dead_ticket_cannot_certify_a_reused_allocation(self):
        fake = _FakeCuda(start="side")
        with fake:
            query = self._query(fake)
            ticket = capture_query_readiness(query)
        reference = weakref.ref(query)
        del query
        gc.collect()
        self.assertIsNone(reference())
        other = self._query(fake)
        with self.assertRaisesRegex(
                KVLifecycleError, "belongs to another query"):
            validate_query_readiness(ticket, other)

    def test_batched_adapter_registers_before_flatten(self):
        cache = FixedBatchKVCache(self.runtime, (self.state,))
        fake = _FakeCuda(start="side")
        fake.fail_record_stream = True
        producer = _FakeStream("cuda:0", 99)
        query = _CudaQuery(torch.ones(1, 2, 1, 4, dtype=torch.float16), fake)
        calls = []
        with fake, mock.patch.object(
                cache, "_flatten",
                side_effect=lambda *a: calls.append("flatten")):
            ticket = self._capture(fake, producer, query)
            with self.assertRaisesRegex(
                    KVLifecycleError, "storage registration failed"):
                cache.attend(0, query, kv_groups=2, query_ready=ticket)
        self.assertEqual(calls, [])

    def test_missing_readiness_public_entry_is_dense_ineligible(self):
        self.runtime._metrics.dense_ineligible_reasons.clear()
        with mock.patch.object(self.execution, "_dense_scope_reason",
                               return_value=None), \
                mock.patch.object(self.execution, "_attend_dense_device",
                                  side_effect=AssertionError("Dense admitted")):
            self.execution.attend(
                (self.state,), 0, self.query, (1,), phase="decode")
        self.assertEqual(
            self.runtime._metrics.dense_ineligible_reasons.get("readiness"), 1)


class DenseProviderAdmissionTest(unittest.TestCase):
    """U-2: the actual admitted provider/dispatcher callable must be verified."""

    def setUp(self):
        _install_dense_fixture(self)

    def _scope(self, *, provider, dispatcher=None):
        runtime = types.SimpleNamespace(
            active_tier_enabled=True,
            selection=types.SimpleNamespace(name="dense"),
            device=torch.device("cuda:0"), dtype=torch.float16,
            policy=self.runtime.policy, num_query_heads=2, num_kv_heads=1,
            page_size=16, head_dim=4, attention_backend=provider,
            dispatcher=dispatcher)
        query = _CudaQuery(torch.ones(1, 2, 4, dtype=torch.float16), _FakeCuda())
        execution = KVExecutionCoordinator(runtime)
        with mock.patch.object(execution, "_dense_device_environment",
                               return_value=None):
            return execution._dense_scope_reason(
                (object(),), query, (1,), "decode")

    def test_admitted_provider_without_dispatcher_passes_identity(self):
        self.assertIsNone(self._scope(
            provider=GenericCUDAPagedAttentionBackend()))

    def test_instance_mutated_dispatcher_is_ineligible(self):
        provider = GenericCUDAPagedAttentionBackend()
        dispatcher = types.SimpleNamespace(
            attention_backend=provider,
            execute_device=mock.Mock(return_value=None))
        self.assertEqual(self._scope(provider=provider, dispatcher=dispatcher),
                         "provider")

    def test_foreign_provider_subclass_is_ineligible(self):
        class ForeignProvider(GenericCUDAPagedAttentionBackend):
            supports_device_selected_view = True

        self.assertEqual(self._scope(provider=ForeignProvider()), "provider")

    def test_real_sm86_inherited_decode_is_admitted(self):
        runtime = types.SimpleNamespace(
            attention_backend=SM86PagedAttentionBackend(), dispatcher=None)
        self.assertIsNone(
            KVExecutionCoordinator._dense_provider_identity_reason(runtime))

    def test_instance_mutated_generic_decode_is_ineligible(self):
        provider = GenericCUDAPagedAttentionBackend()
        provider.decode_device = types.MethodType(lambda self, request: None,
                                                  provider)
        self.assertEqual(self._scope(provider=provider), "provider")

    def test_spoofed_module_string_is_ineligible(self):
        class SpoofedProvider(GenericCUDAPagedAttentionBackend):
            pass

        SpoofedProvider.__module__ = (
            "layer_streaming.providers.generic_cuda.paged_attention")
        self.assertEqual(self._scope(provider=SpoofedProvider()), "provider")

    def test_class_level_replacement_is_ineligible(self):
        original = GenericCUDAPagedAttentionBackend.decode_device
        try:
            GenericCUDAPagedAttentionBackend.decode_device = (
                lambda self, request: None)
            self.assertEqual(
                self._scope(provider=GenericCUDAPagedAttentionBackend()),
                "provider")
        finally:
            GenericCUDAPagedAttentionBackend.decode_device = original

    def test_launch_helper_instance_override_is_ineligible(self):
        provider = GenericCUDAPagedAttentionBackend()
        provider._launch_attention = types.MethodType(
            lambda self, *a, **k: None, provider)
        self.assertEqual(self._scope(provider=provider), "provider")

    def test_launch_helper_class_replacement_is_ineligible(self):
        original = GenericCUDAPagedAttentionBackend._launch_attention
        try:
            GenericCUDAPagedAttentionBackend._launch_attention = (
                lambda self, *a, **k: None)
            self.assertEqual(
                self._scope(provider=GenericCUDAPagedAttentionBackend()),
                "provider")
        finally:
            GenericCUDAPagedAttentionBackend._launch_attention = original

    def test_first_use_class_mutation_cannot_poison_identity(self):
        from layer_streaming.kv import execution as execution_module
        original = GenericCUDAPagedAttentionBackend.decode_device
        replacement = lambda self, request: None
        replacement.__module__ = original.__module__
        try:
            GenericCUDAPagedAttentionBackend.decode_device = replacement
            self.assertNotIn(replacement,
                             execution_module._AUDITED_DECODE_FUNCTIONS)
            self.assertEqual(
                self._scope(provider=GenericCUDAPagedAttentionBackend()),
                "provider")
        finally:
            GenericCUDAPagedAttentionBackend.decode_device = original

    def test_switch_and_restore_is_not_admitted_via_mutated_provider(self):
        # A switch-and-restore cannot be detected after the fact; the contract
        # is admission by actual callable identity.  A mutated dispatcher method
        # is exactly the unverified-provider case and must be ineligible.
        provider = GenericCUDAPagedAttentionBackend()
        dispatcher = types.SimpleNamespace(attention_backend=provider)
        dispatcher.execute_device = lambda request, *, phase: None
        self.assertEqual(self._scope(provider=provider, dispatcher=dispatcher),
                         "provider")


class DenseProviderJoinTest(_FakeDenseCase):
    """U-2: escaped provider work is joined onto bound before the Guard Event."""

    def test_launch_on_bound_then_switch_still_covers_bound_kernel(self):
        # codex-provider-order-repro.py shape: real kernel queued on bound, then
        # current switches to an empty escaped stream.  The Guard Event must
        # cover the bound kernel before arena release.
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 818)

        def provider(request, *, phase):
            fake.enqueue("actual_kernel_on_bound")
            fake.set_current(escaped)
            _decision(self)
            return PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0})

        with self._run(fake, provider=provider):
            with self.assertRaisesRegex(
                    KVLifecycleError, "provider changed the admitted Dense"):
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        unfinished = [op.tag for op in fake.uncompleted()]
        self.assertNotIn("actual_kernel_on_bound", unfinished)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_switch_then_launch_joins_escaped_work(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 819)

        def provider(request, *, phase):
            fake.set_current(escaped)
            fake.enqueue("actual_kernel_on_escaped")
            _decision(self)
            return PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0})

        with self._run(fake, provider=provider):
            with self.assertRaisesRegex(
                    KVLifecycleError, "provider changed the admitted Dense"):
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        launch = [op for op in fake.ops if op.tag == "actual_kernel_on_escaped"][0]
        self.assertTrue(any(launch in event.covered for event in fake.events))
        self.assertTrue(launch.completed)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)



    def test_bound_launch_switch_and_raise_is_covered(self):
        # codex-v2-provider-exception-repro shape: bound kernel then switch then
        # raise. The outer Dense cleanup submits on bound, so the kernel completes.
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 912)
        original = RuntimeError("provider launched on bound then switched and raised")

        def provider(request, *, phase):
            fake.enqueue("kernel_pending_on_bound")
            fake.set_current(escaped)
            _decision(self)
            raise original

        with self._run(fake, provider=provider):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        self.assertIs(caught.exception, original)
        unfinished = [op.tag for op in fake.uncompleted()]
        self.assertNotIn("kernel_pending_on_bound", unfinished)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_switch_launch_and_raise_is_covered(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 913)
        original = RuntimeError("provider switched then launched and raised")

        def provider(request, *, phase):
            fake.set_current(escaped)
            fake.enqueue("kernel_pending_on_escaped")
            _decision(self)
            raise original

        with self._run(fake, provider=provider):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        self.assertIs(caught.exception, original)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_both_stream_work_is_joined_before_release(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 914)
        original = RuntimeError("provider left work on both streams")

        def provider(request, *, phase):
            fake.enqueue("bound_work")
            fake.set_current(escaped)
            fake.enqueue("escaped_work")
            _decision(self)
            raise original

        with self._run(fake, provider=provider):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        self.assertIs(caught.exception, original)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

class DenseProviderJoinFailureTest(_DenseRunMixin, unittest.TestCase):
    """U-2: a failed escaped->bound join must retain, never release."""

    def cleanup(self):
        guard = next(iter(self.runtime.active_tier._execution_guards.values()), None)
        if guard is not None and not guard.closed:
            with self.assertRaises(KVLifecycleError):
                self.runtime.active_tier.close()
            self.assertFalse(self.runtime._closed)
            self.assertEqual(self.runtime.store.active_execution_guards, 1)
        self.runtime.active_tier._executor.shutdown(wait=True)

    def test_join_failure_retains_unproven_guard_and_tensors(self):
        fake = _FakeCuda(start="side")
        fake.side.fail_wait = True  # bound.wait_event fails
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 820)
        output_refs = []

        def provider(request, *, phase):
            fake.set_current(escaped)
            fake.enqueue("actual_kernel_on_escaped")
            _decision(self)
            result = PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0})
            output_refs.append(weakref.ref(result))
            output_refs.append(weakref.ref(result.output))
            return result

        with self._run(fake, provider=provider):
            with self.assertRaises(KVLifecycleError) as caught:
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        self.assertIn("simulated dependency wait failure",
                      {str(item) for item in
                       getattr(caught.exception, "kv_cleanup_errors", ())})
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.unproven)
        self.assertTrue(guard.submitted)
        self.assertFalse(guard.closed)
        self.assertTrue(guard.retained_refs)
        self.assertEqual(self.runtime.store.active_execution_guards, 1)
        with self.assertRaises(KVLifecycleError):
            guard.abort()
        with self.assertRaisesRegex(KVLifecycleError, "unproven"):
            guard.release_retained_refs()
        # A different completed Event must not clear/release the unproven guard.
        other = fake._event()
        other.record(fake.side)
        other.synchronize()
        with self.assertRaisesRegex(KVLifecycleError, "unproven"):
            self.runtime.active_tier._recover_hot_cache_execution(guard)
        self.assertTrue(guard.retained_refs)
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in output_refs))

    def test_record_stream_and_event_record_failures_retain_borrowed_query(self):
        # Borrowed-Q registration failure combined with an unproven completion
        # window: the primary error survives and the borrowed Q stays retained.
        fake = _FakeCuda(start="side")
        fake.fail_record_stream = True
        escaped = _FakeStream("cuda:0", 822)
        query = self._query(fake)
        query_ref = weakref.ref(query)
        original = RuntimeError("provider escaped then failed")

        def provider(request, *, phase):
            fake.set_current(escaped)
            fake.enqueue("d2d")
            raise original

        with self._run(fake, provider=provider), mock.patch.object(
                self.runtime.active_tier, "_record_compute_event",
                side_effect=RuntimeError("record failed")):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        self.assertIs(caught.exception, original)
        messages = {str(item) for item in
                    getattr(caught.exception, "kv_cleanup_errors", ())}
        self.assertIn("simulated record_stream failure", messages)
        self.assertIn("record failed", messages)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.retained_refs)
        self.assertFalse(guard.closed)
        del query
        gc.collect()
        self.assertIsNotNone(query_ref())

    def test_join_failure_close_is_prohibited(self):
        fake = _FakeCuda(start="side")
        fake.side.fail_wait = True
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 821)

        def provider(request, *, phase):
            fake.set_current(escaped)
            fake.enqueue("actual_kernel_on_escaped")
            _decision(self)
            return PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0})

        with self._run(fake, provider=provider):
            with self.assertRaises(KVLifecycleError):
                self.execution._attend_dense_device(
                    self.state, 0, query,
                    query_ready=self._same_ticket(fake, query))
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.unproven)
        with self.assertRaisesRegex(KVLifecycleError, "unproven"):
            guard.close(timeout=0)
        with self.assertRaises(KVLifecycleError):
            self.runtime.active_tier.close()
        self.assertFalse(guard.closed)

    def setUp(self):
        _install_dense_fixture(self, add_cleanup=False)
        self.addCleanup(self.cleanup)


class DensePublicForwardingTest(_FakeDenseCase):
    """U-1 plumbing: optional keyword forwarding through the public entries."""

    def setUp(self):
        _install_dense_fixture(self)

    def test_request_adapter_forwards_query_ready(self):
        cache = RequestKVCacheV1(self.runtime, self.state)
        captured = {}

        def fake_attend(*args, **kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(output=torch.ones(1, 1, 2, 4))

        with mock.patch.object(self.runtime, "attend", side_effect=fake_attend):
            cache.attend(0, torch.ones(1, 2, 1, 4), kv_groups=2,
                         query_ready="ticket-sentinel")
        self.assertEqual(captured.get("query_ready"), "ticket-sentinel")

    def test_fixed_batch_orders_before_flatten_and_does_not_forward(self):
        # Batched adapters order the producer dependency before their flatten
        # copy, then do not forward a ticket bound to the original 4D query
        # (a flattened view would fail the binding check). Dense stays Tiered.
        cache = FixedBatchKVCache(self.runtime, (self.state,))
        fake = _FakeCuda(start="side")
        query = _CudaQuery(torch.ones(1, 2, 1, 4, dtype=torch.float16), fake)
        calls = []
        captured = {}
        with fake, mock.patch(
                "layer_streaming.kv.ready.order_query_readiness",
                side_effect=lambda *a, **k: calls.append("order")) as order, \
                mock.patch.object(
                    cache, "_flatten",
                    side_effect=lambda tensor, batch_size, heads: calls.append("flatten")
                    or tensor), mock.patch.object(
                        self.runtime, "attend",
                        side_effect=lambda *a, **k: (
                            captured.update(k), types.SimpleNamespace(
                                output=torch.ones(1, 2, 1, 4)))[1]):
            ticket = capture_query_readiness(query)
            cache.attend(0, query, kv_groups=2, query_ready=ticket)
        self.assertEqual(order.call_count, 1)
        self.assertLess(calls.index("order"), calls.index("flatten"))
        self.assertIsNone(captured.get("query_ready"))

    def test_active_runtime_forwards_query_ready(self):
        captured = {}

        def fake_attend(*args, **kwargs):
            captured.update(kwargs)
            return "sentinel"

        with mock.patch.object(self.runtime.execution, "attend",
                               side_effect=fake_attend):
            result = self.runtime.attend(
                (self.state,), 0, self.query, (1,), phase="decode",
                query_ready="ticket-sentinel")
        self.assertEqual(result, "sentinel")
        self.assertEqual(captured.get("query_ready"), "ticket-sentinel")

    def test_legacy_signature_without_query_ready_still_works(self):
        cache = RequestKVCacheV1(self.runtime, self.state)
        captured = {}
        with mock.patch.object(
                self.runtime, "attend",
                side_effect=lambda *a, **k: (
                    captured.update(k),
                    types.SimpleNamespace(output=torch.ones(1, 1, 2, 4)))[1]):
            cache.attend(0, torch.ones(1, 2, 1, 4), kv_groups=2)
        self.assertIsNone(captured.get("query_ready"))

    def test_producer_capture_uses_the_producing_stream(self):
        fake = _FakeCuda(start="side")
        producer = _FakeStream("cuda:0", 94)
        query = self._query(fake)
        with fake:
            declaration = self._capture(fake, producer, query)
        self.assertIsInstance(declaration, QueryReadyDeclaration)
        self.assertIs(declaration.stream, producer)
        self.assertEqual(declaration.device, torch.device("cuda:0"))


class DenseOutputRetentionTest(unittest.TestCase):
    """G05/U-10/G08: complete-unproven windows retain refs; proof releases."""

    def setUp(self):
        self.fixture = fixtures.ActiveTierRuntimeTest()
        self.runtime = self.fixture.make_runtime(True, logical_pages=4, hot_pages=4, experimental_dense=True)
        self.state = self.runtime.create_request(64)
        for layer in range(self.fixture.layers):
            key, value = self.fixture.payload(layer, 0, 20)
            self.runtime.append((self.state,), layer, key, value, (20,))
        self.query = torch.ones(1, 2, 4, dtype=torch.float16)
        self.execution = self.runtime.execution
        self.output_refs = []
        self.unrecoverable = False
        self.events = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        if self.unrecoverable:
            with self.assertRaises(KVLifecycleError):
                self.runtime.close()
            self.assertFalse(self.runtime._closed)
            self.assertEqual(self.runtime.store.active_execution_guards, 1)
            self.runtime.active_tier._executor.shutdown(wait=True)
            return
        for event in self.events:
            event.ready.set()
        if self.unrecoverable:
            with self.assertRaises(KVLifecycleError):
                self.runtime.close()
            self.assertFalse(self.runtime._closed)
            self.assertEqual(self.runtime.store.active_execution_guards, 1)
            self.runtime.active_tier._executor.shutdown(wait=True)
            return
        self.runtime.active_tier.quiesce(timeout=2)
        self.runtime.close()
        self.runtime.close()
        self.assertEqual(self.runtime.page_pool.allocated_pages, 0)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def event(self, ready=False):
        event = _GuardProofEvent(ready=ready)
        self.events.append(event)
        self.runtime.active_tier._compute_event_factory = lambda: event
        return event

    def provider(self, request, *, phase):
        self.runtime.dispatcher._engine_invoked = True
        self.runtime.dispatcher.last_decision = {
            "selected": "generic_cuda", "attention_backend": "cpu_fake_generic",
            "workload": "decode", "fallback_reason": None}
        output = PagedAttentionOutput(
            torch.ones_like(request.query), None, {"workspace_bytes": 0})
        self.output_refs.append(weakref.ref(output))
        self.output_refs.append(weakref.ref(output.output))
        return output

    def _run(self):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(
            self.runtime.dispatcher, "execute_device", side_effect=self.provider))
        return stack

    def _alive(self):
        return [ref() is not None for ref in self.output_refs]

    def test_timeout_retains_borrowed_query_and_result_refs(self):
        event = self.event(ready=False)
        self.runtime.prefetch_timeout_seconds = 0
        query = torch.ones(1, 2, 4, dtype=torch.float16)
        query_ref = weakref.ref(query)
        with self._run():
            with self.assertRaises(KVLifecycleError):
                self.execution._attend_dense_device(self.state, 0, query)
        del query
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.retained_refs)
        self.assertGreaterEqual(len(guard.retained_refs), 5)
        self.assertTrue(event.started.wait(2))
        gc.collect()
        self.assertTrue(query_ref() is not None)
        self.assertEqual(self._alive(), [True, True])
        with self.assertRaisesRegex(KVLifecycleError, "no completed device event"):
            guard.release_retained_refs()
        self.assertTrue(guard.retained_refs)
        event.ready.set()
        self.runtime.prefetch_timeout_seconds = 2
        self.runtime.active_tier.quiesce(timeout=2)
        self.assertTrue(guard.closed)
        self.assertEqual(guard.retained_refs, ())
        self.runtime.active_tier._executor.shutdown(wait=True)
        gc.collect()
        self.assertEqual(self._alive(), [False, False])

    def test_future_registration_failure_retains_output(self):
        event = self.event(ready=False)
        original = RuntimeError("executor submit failed")
        self.unrecoverable = True
        with self._run():
            with mock.patch.object(self.runtime.active_tier._executor, "submit",
                                   side_effect=original):
                with self.assertRaises(RuntimeError) as caught:
                    self.execution._attend_dense_device(self.state, 0, self.query)
        self.assertIs(caught.exception, original)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertIs(guard.completion_event, event)
        self.assertTrue(guard.retained_refs)
        self.assertFalse(guard.closed)
        self.assertEqual(guard.completion_fence.status, "failed")
        self.assertIs(guard.completion_fence._submission_error, original)
        gc.collect()
        self.assertEqual(self._alive(), [True, True])

    def test_event_creation_failure_retains_output_and_old_observation(self):
        original = RuntimeError("record failed")
        self.unrecoverable = True
        with self._run():
            with mock.patch.object(
                    self.runtime.active_tier, "_record_compute_event",
                    side_effect=original):
                with self.assertRaises(RuntimeError) as caught:
                    self.execution._attend_dense_device(self.state, 0, self.query)
        self.assertIs(caught.exception, original)
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.submitted)
        self.assertFalse(guard.closed)
        self.assertFalse(guard.event_completed)
        self.assertIsNone(guard.completion_event)
        self.assertTrue(guard.retained_refs)
        fence = guard.completion_fence
        self.assertEqual(fence.status, "failed")
        self.assertIs(fence._submission_error, original)
        with self.assertRaises(KVLifecycleError):
            self.runtime.active_tier.close()
        self.assertFalse(guard.closed)
        self.assertIs(fence._submission_error, original)
        gc.collect()
        self.assertEqual(self._alive(), [True, True])

    def test_repeated_close_after_proof_is_idempotent(self):
        event = self.event(ready=True)
        end_calls = []
        original_end = self.runtime.store.end_execution_guard

        def end(token):
            end_calls.append(token)
            original_end(token)

        guards = []
        begin = self.runtime.active_tier.begin_hot_cache_execution

        def capture(*args, **kwargs):
            guard = begin(*args, **kwargs)
            guards.append(guard)
            return guard

        with self._run(), mock.patch.object(
                self.runtime.store, "end_execution_guard", side_effect=end), \
                mock.patch.object(self.runtime.active_tier,
                                  "begin_hot_cache_execution", side_effect=capture):
            result = self.execution._attend_dense_device(
                self.state, 0, self.query)
            self.assertEqual(len(guards), 1)
            guard = guards[0]
            self.assertTrue(guard.closed)
            self.assertTrue(guard.event_completed)
            self.assertIs(guard.close(timeout=2), guard.completion_fence)
            self.assertIs(guard.close(timeout=2), guard.completion_fence)
        self.assertIsNotNone(result)
        self.assertEqual(len(end_calls), 1)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_concurrent_close_waits_and_releases_once(self):
        event = self.event(ready=False)
        end_calls = []
        original_end = self.runtime.store.end_execution_guard
        barrier = threading.Barrier(2)
        errors = []

        def end(token):
            end_calls.append(token)
            original_end(token)

        with mock.patch.object(self.runtime.store, "end_execution_guard",
                               side_effect=end):
            guard = self.runtime.active_tier.begin_hot_cache_execution(
                self.state.request_id)
            guard.submit_close()
            self.assertTrue(event.started.wait(2))

            def closer():
                try:
                    barrier.wait(timeout=2)
                    guard.close(timeout=2)
                except BaseException as error:  # noqa: BLE001
                    errors.append(error)

            threads = [threading.Thread(target=closer) for _ in range(2)]
            for thread in threads:
                thread.start()
            event.ready.set()
            for thread in threads:
                thread.join(3)
                self.assertFalse(thread.is_alive())
            guard.completion_fence.wait(timeout_seconds=2)
        self.assertEqual(errors, [])
        self.assertEqual(len(end_calls), 1)
        self.assertTrue(guard.closed)

    def test_successful_proof_releases_output_for_finalization(self):
        event = self.event(ready=True)
        with self._run():
            result = self.execution._attend_dense_device(
                self.state, 0, self.query)
        self.assertIsNotNone(result)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        output_ref = weakref.ref(result.output)
        del result
        gc.collect()
        self.assertIsNone(output_ref())


class DenseNoReplayTest(_FakeDenseCase):
    """U-10: a submitted provider failure never replays the Tiered path."""

    def test_public_no_replay_after_submission_with_forced_fake_admission(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        original = RuntimeError("public provider submitted then failed")
        calls = []

        def provider(request, *, phase):
            calls.append(request)
            fake.enqueue("launch")
            _decision(self)
            raise original

        with self._run(fake, provider=provider), mock.patch.object(
                self.execution, "_dense_scope_reason", return_value=None), \
                mock.patch.object(self.execution, "_attend_active_tier",
                                  side_effect=AssertionError("Tiered replay")):
            ticket = capture_query_readiness(query)
            with self.assertRaises(RuntimeError) as caught:
                self.runtime.attend((self.state,), 0, query, (1,),
                                    phase="decode", query_ready=ticket)
        self.assertIs(caught.exception, original)
        self.assertEqual(len(calls), 1)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_submitted_provider_error_never_replays_tiered(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        original = RuntimeError("provider submitted then failed")
        calls = []

        def provider(request, *, phase):
            calls.append(request)
            fake.enqueue("launch")
            _decision(self)
            raise original

        with self._run(fake, provider=provider), mock.patch.object(
                self.execution, "_attend_active_tier",
                side_effect=AssertionError("post-submit Tiered replay")):
            ticket = capture_query_readiness(query)
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                    self.state, 0, query, query_ready=ticket)
        self.assertIs(caught.exception, original)
        self.assertEqual(len(calls), 1)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics._last_attention_execution[3], "failed")
        self.assertFalse(self.runtime._metrics._pending_attention)


if __name__ == "__main__":
    unittest.main()
