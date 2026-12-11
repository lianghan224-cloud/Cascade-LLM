"""R6.7 v3: Dense caller-stream binding, escaped-work ordering, lifetime (CPU/Fake).

Integratable behavioural tests against production modules and repository CPU
fixtures.  No overlay/provenance or source-string assertions here.

The fake models stream contexts as *selection* (``torch.cuda.stream`` sets the
current stream on entry and restores it on exit), so a later ``set_current``
still moves subsequent enqueues.  Every simulated H2D, query clone and provider
launch is tracked with its enqueue stream.  ``Stream.wait_event`` records a
device-side dependency; a later Event on the waiting stream covers the waited
Event's queued work, and ``synchronize()`` completes exactly that covered set.
The candidate must therefore order a detected escaped stream onto the bound
stream *before* scope restoration, so the original Guard Event covers it.
"""

import contextlib
import types
import unittest
from unittest import mock

import torch

import tests.test_active_tier_runtime as fixtures
from layer_streaming.attention.paged import DevicePagedAttentionInput, PagedAttentionOutput
from layer_streaming.kv.errors import KVLifecycleError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.kv.ready import capture_query_readiness
from layer_streaming.providers.generic_cuda.paged_attention import (
    GenericCUDAPagedAttentionBackend,
)


class _FakeStream:
    """Stand-in for torch.cuda.Stream; equality follows underlying id."""

    def __init__(self, device, stream_id):
        self.device = torch.device(device)
        self.device_index = torch.device(device).index
        self._stream_id = int(stream_id)
        self.waits = []
        self.fail_wait = False

    @property
    def cuda_stream(self):
        return self._stream_id

    def wait_event(self, event):
        if self.fail_wait:
            raise RuntimeError("simulated dependency wait failure")
        self.waits.append(event)

    def __eq__(self, other):
        return (
            isinstance(other, _FakeStream)
            and other._stream_id == self._stream_id
            and other.device == self.device
        )

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self._stream_id, str(self.device)))

    def __repr__(self):
        return "_FakeStream({}, {})".format(self.device, self._stream_id)


class _SimOp:
    def __init__(self, tag, stream, sequence):
        self.tag = tag
        self.stream = stream
        self.sequence = sequence
        self.completed = False

    def __repr__(self):
        return "_SimOp({}, {}, seq={}, done={})".format(
            self.tag, self.stream, self.sequence, self.completed)


class _CudaQuery:
    """A tensor whose reported device is CUDA while its storage stays on CPU."""

    def __init__(self, tensor, fake, device="cuda:0"):
        self._tensor = tensor
        self._fake = fake
        self.device = torch.device(device)
        self.dtype = tensor.dtype

    def _wrap(self, tensor):
        return _CudaQuery(tensor, self._fake, str(self.device))

    def clone(self, *args, **kwargs):
        self._fake.enqueue("d2d")
        return self._tensor.clone(*args, **kwargs)

    def contiguous(self, *args, **kwargs):
        # A non-contiguous query copy reads Q on the current stream; the fake
        # can require the producer readiness edge to be ordered first.
        if self._fake.require_readiness_before_read:
            entry = self._fake.entry
            if not entry.waits:
                raise AssertionError(
                    "Q read before producer readiness edge")
        result = self._tensor.contiguous(*args, **kwargs)
        if result is not self._tensor:
            self._fake.enqueue("copy")
        return self._wrap(result)

    def squeeze(self, *args, **kwargs):
        return self._wrap(self._tensor.squeeze(*args, **kwargs))

    def transpose(self, *args, **kwargs):
        return self._wrap(self._tensor.transpose(*args, **kwargs))

    def view(self, *args, **kwargs):
        return self._wrap(self._tensor.view(*args, **kwargs))

    def reshape(self, *args, **kwargs):
        return self._wrap(self._tensor.reshape(*args, **kwargs))

    def record_stream(self, stream):
        if self._fake.fail_record_stream:
            raise RuntimeError("simulated record_stream failure")
        self._fake.record_stream_calls.append(stream)

    def __getattr__(self, name):
        return getattr(self._tensor, name)


class _FakeCuda:
    """Faithful stream/queue model for the torch.cuda boundary (no device)."""

    def __init__(self, device="cuda:0", *, allocator="native", capturing=False,
                 start="side"):
        self.device = torch.device(device)
        self.default = _FakeStream(device, 0)
        self.side = _FakeStream(device, 11)
        self.current = self.default if start == "default" else self.side
        self.entry = self.current
        self.allocator = allocator
        self.capturing = capturing
        self.ops = []
        self.events = []
        self.stream_contexts = []
        self.record_stream_calls = []
        self.fail_event_record_on = None
        self.fail_record_stream = False
        self.require_readiness_before_read = False
        self.current_stream_calls = 0
        self.default_stream_calls = 0
        self.new_stream_calls = 0
        self.global_sync_calls = 0
        self._stack = None
        self._real_tensor = None
        self._real_ones = None
        self._real_zeros = None

    def __enter__(self):
        self._real_tensor, self._real_ones, self._real_zeros = (
            torch.tensor, torch.ones, torch.zeros)
        self.entry = self.current
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "current_stream", side_effect=self._current_stream))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "default_stream", side_effect=self._default_stream))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "get_allocator_backend", return_value=self.allocator))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=self.capturing))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "stream", side_effect=self._stream_context))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "device", side_effect=self._device_context))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "Event", side_effect=self._event))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "Stream", side_effect=self._new_stream))
        self._stack.enter_context(mock.patch.object(
            torch.cuda, "synchronize", side_effect=self._global_sync))
        self._stack.enter_context(mock.patch.object(
            torch, "tensor", side_effect=self._torch_tensor))
        self._stack.enter_context(mock.patch.object(
            torch, "ones", side_effect=self._torch_ones))
        self._stack.enter_context(mock.patch.object(
            torch, "zeros", side_effect=self._torch_zeros))
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stack.close()
        return False

    # -- stream model ------------------------------------------------------

    def _current_stream(self, device):
        self.current_stream_calls += 1
        return self.current

    def _default_stream(self, device):
        self.default_stream_calls += 1
        return self.default

    def _new_stream(self, *args, **kwargs):
        self.new_stream_calls += 1
        raise AssertionError("Dense must not create a CUDA Stream")

    def _global_sync(self, *args, **kwargs):
        self.global_sync_calls += 1
        raise AssertionError("Dense must not call torch.cuda.synchronize")

    def set_current(self, stream):
        self.current = stream

    @contextlib.contextmanager
    def _stream_context(self, stream):
        self.stream_contexts.append(stream)
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous

    @contextlib.contextmanager
    def _device_context(self, device=None):
        yield

    # -- queued work / dependency tracking --------------------------------

    def enqueue(self, tag, stream=None):
        op = _SimOp(tag, self.current if stream is None else stream, len(self.ops))
        self.ops.append(op)
        return op

    def ops_on(self, stream):
        return tuple(op for op in self.ops if op.stream == stream)

    def uncompleted(self):
        return tuple(op for op in self.ops if not op.completed)

    def _covered_for(self, stream):
        """Ops covered by an Event recorded on ``stream`` now.

        Includes raw ops enqueued on the stream plus, transitively, the work
        covered by every Event the stream has waited on (device dependency).
        """
        result = []
        seen_events = set()

        def add(op):
            if not op.completed and op not in result:
                result.append(op)

        def walk(waited_stream):
            for waited in getattr(waited_stream, "waits", ()):
                if id(waited) in seen_events:
                    continue
                seen_events.add(id(waited))
                for op in waited.covered:
                    add(op)
                for nested in getattr(waited, "waited_streams", ()):
                    walk(nested)

        walk(stream)
        for op in self.ops:
            if op.stream is stream:
                add(op)
        return tuple(result)

    def _event(self, **kwargs):
        event = types.SimpleNamespace(
            recorded_stream=None, covered=(), completed=False,
            synchronize_calls=0, query_calls=0, waited_streams=())
        self.events.append(event)

        def record(stream=None):
            target = self.current if stream is None else stream
            if target is self.fail_event_record_on:
                raise RuntimeError("simulated dependency Event record failure")
            event.recorded_stream = target
            event.covered = self._covered_for(target)

        def synchronize():
            event.synchronize_calls += 1
            for op in event.covered:
                op.completed = True
            event.completed = True

        def query():
            event.query_calls += 1
            return event.completed or all(op.completed for op in event.covered)

        event.record = record
        event.synchronize = synchronize
        event.query = query
        return event

    def _torch_tensor(self, values, **kwargs):
        return self._cpu_allocation(self._real_tensor, values, kwargs, fill=False)

    def _torch_ones(self, *args, **kwargs):
        return self._cpu_allocation(self._real_ones, args, kwargs, fill=True)

    def _torch_zeros(self, *args, **kwargs):
        return self._cpu_allocation(self._real_zeros, args, kwargs, fill=True)

    def _cpu_allocation(self, factory, values, kwargs, *, fill):
        kwargs = dict(kwargs)
        device = kwargs.get("device")
        if device is not None and torch.device(device).type == "cuda":
            # Production asks the device allocator; the fake queues an H2D on
            # the current stream and keeps CPU storage so no CUDA is touched.
            self.enqueue("h2d")
            kwargs["device"] = "cpu"
        if fill:
            return factory(*values, **kwargs)
        return factory(values, **kwargs)


class DenseStreamBindingTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ActiveTierRuntimeTest()
        self.runtime = self.fixture.make_runtime(True, logical_pages=4, hot_pages=4, experimental_dense=True)
        self.state = self.runtime.create_request(64)
        for layer in range(self.fixture.layers):
            key, value = self.fixture.payload(layer, 0, 20)
            self.runtime.append((self.state,), layer, key, value, (20,))
        self.execution = self.runtime.execution
        self.provider_requests = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        if getattr(self, "unrecoverable", False):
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

    def _query(self, fake, device="cuda:0"):
        return _CudaQuery(torch.ones(1, 2, 4, dtype=torch.float16), fake, device)

    def _ticket(self, fake, query, producer=None):
        previous = fake.current
        if producer is not None:
            fake.set_current(producer)
        try:
            return capture_query_readiness(query)
        finally:
            fake.set_current(previous)

    def _provider(self, fake):
        def execute(request, *, phase):
            self.assertEqual(phase, "decode")
            self.provider_requests.append(request)
            fake.enqueue("launch")
            self.runtime.dispatcher._engine_invoked = True
            self.runtime.dispatcher.last_decision = {
                "selected": "generic_cuda",
                "attention_backend": "cpu_fake_generic",
                "workload": "decode",
                "fallback_reason": None,
            }
            return PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0})

        return execute

    def _run(self, fake, *, tensor_side_effect=None):
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(self.runtime, "device", fake.device))
        stack.enter_context(mock.patch.object(self.runtime.store, "device", fake.device))
        stack.enter_context(mock.patch.object(
            self.runtime.dispatcher, "execute_device",
            side_effect=self._provider(fake)))
        # Enter the fake before the per-test tensor hook so the fake captures
        # the genuine torch.tensor as its CPU allocation boundary.
        stack.enter_context(fake)
        if tensor_side_effect is not None:
            stack.enter_context(mock.patch.object(
                torch, "tensor", side_effect=tensor_side_effect))
        return stack

    def _assert_all_completed(self, fake):
        self.assertEqual(fake.uncompleted(), ())

    def _event_on(self, fake, stream):
        events = [e for e in fake.events if e.recorded_stream is stream]
        self.assertEqual(len(events), 1, (stream, fake.events))
        return events[0]

    def _guard_event(self, fake, stream):
        events = [e for e in fake.events
                  if e.recorded_stream is stream and e.covered]
        self.assertEqual(len(events), 1, (stream, fake.events))
        return events[0]

    # -- environment helper (default vs side, behavioural) ---------------

    def test_environment_helper_default_and_side_are_qualified(self):
        for start, expected in (("default", "default"), ("side", "side")):
            with self.subTest(start=start):
                fake = _FakeCuda(start=start)
                with fake:
                    bound = fake.default if expected == "default" else fake.side
                    self.assertIs(fake.current, bound)
                    self.assertIsNone(
                        self.execution._dense_device_environment(fake.device))
                    self.assertIsNone(self.execution._dense_device_environment(
                        fake.device, expected_stream=bound))
                    other = fake.side if expected == "default" else fake.default
                    self.assertEqual(
                        self.execution._dense_device_environment(
                            fake.device, expected_stream=other), "stream")
                self.assertEqual(fake.default_stream_calls, 0)

    def test_allocator_and_capture_are_still_rejected(self):
        fake = _FakeCuda(allocator="cudaMallocAsync")
        with fake:
            self.assertEqual(
                self.execution._dense_device_environment(fake.device),
                "allocator")
        fake = _FakeCuda(capturing=True)
        with fake:
            self.assertEqual(
                self.execution._dense_device_environment(fake.device),
                "capture")

    def test_scope_device_mismatch_is_unchanged(self):
        runtime = types.SimpleNamespace(
            active_tier_enabled=True,
            selection=types.SimpleNamespace(name="dense"),
            device=torch.device("cuda:0"),
            dtype=torch.float16,
            policy=self.runtime.policy,
            num_query_heads=2,
            num_kv_heads=1,
            page_size=16,
            head_dim=4,
            attention_backend=GenericCUDAPagedAttentionBackend(),
        )
        execution = KVExecutionCoordinator(runtime)
        query = _CudaQuery(
            torch.ones(1, 2, 4, dtype=torch.float16), _FakeCuda(), "cuda:1")
        self.assertEqual(
            execution._dense_scope_reason((object(),), query, (1,), "decode"),
            "geometry")

    def test_cross_device_adapter_returns_none_before_guard(self):
        fake = _FakeCuda()
        query = self._query(fake, "cuda:1")
        with self._run(fake):
            result = self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        self.assertIsNone(result)
        self.assertEqual(self.provider_requests, [])
        self.assertEqual(fake.ops, [])
        # cross-device return precedes readiness validation
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(
            self.runtime._metrics.dense_ineligible_reasons.get("device"), 1)

    # -- default and side-stream success -----------------------------------

    def test_default_stream_dense_queues_and_covers_all_work(self):
        fake = _FakeCuda(start="default")
        query = self._query(fake)
        with self._run(fake):
            result = self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        self.assertIsNotNone(result)
        self.assertIs(fake.entry, fake.default)
        self.assertEqual(fake.default_stream_calls, 0)
        self.assertEqual(fake.new_stream_calls, 0)
        self.assertEqual(fake.global_sync_calls, 0)
        self.assertEqual(fake.uncompleted(), ())
        guard = self._guard_event(fake, fake.default)
        self.assertIn("launch", {op.tag for op in guard.covered})
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics.dense_eligible_calls, 1)
        self.assertNotIn(
            "stream", self.runtime._metrics.dense_ineligible_reasons)

    def test_side_stream_dense_queues_and_covers_all_work(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        with self._run(fake):
            result = self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        self.assertIsNotNone(result)
        self.assertIs(fake.entry, fake.side)
        self.assertNotIn(fake.default, fake.stream_contexts)
        self.assertEqual(fake.uncompleted(), ())
        guard = self._guard_event(fake, fake.side)
        self.assertIn("launch", {op.tag for op in guard.covered})
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics.dense_eligible_calls, 1)
        self.assertNotIn(
            "stream", self.runtime._metrics.dense_ineligible_reasons)

    # -- R1: the real mid-metadata counterexample --------------------------

    def test_mid_metadata_current_switch_orders_escaped_work_before_release(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 71)
        calls = []

        def switch_on_second_factory(values, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                # Reproduce codex-v2-metadata-repro.py: the second real
                # metadata factory boundary moves the current stream.
                fake.set_current(escaped)
            return fake._torch_tensor(values, **kwargs)

        with self._run(fake, tensor_side_effect=switch_on_second_factory):
            with self.assertRaisesRegex(
                    KVLifecycleError, "changed after metadata creation"):
                self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))

        escaped_ops = fake.ops_on(escaped)
        escaped_h2d = [op for op in escaped_ops if op.tag == "h2d"]
        escaped_d2d = [op for op in escaped_ops if op.tag == "d2d"]
        self.assertEqual(len(escaped_h2d), 17)
        self.assertEqual(len(escaped_d2d), 1)
        ordering = self._event_on(fake, escaped)
        for op in escaped_ops:
            self.assertIn(op, ordering.covered)
        guard = self._guard_event(fake, fake.side)
        for op in escaped_ops:
            self.assertIn(op, guard.covered)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        # Borrowed Q is recorded on the escaped stream for allocator reuse.
        self.assertEqual(fake.record_stream_calls, [escaped])

    def test_partial_clone_enqueue_raise_registers_q_and_orders_before_restore(self):
        # codex-v3-clone-error-repro.py: clone moves the stream, enqueues a D2D,
        # then raises before the post-clone check.  The guaranteed inner
        # cleanup must still register Q and order the escaped D2D onto bound.
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 72)

        def partial_clone(*args, **kwargs):
            fake.set_current(escaped)
            fake.enqueue("d2d")
            raise RuntimeError("partial clone enqueue error")

        with self._run(fake), mock.patch.object(type(query), "clone", partial_clone):
            with self.assertRaisesRegex(RuntimeError, "partial clone enqueue error"):
                self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        escaped_op = tuple(op for op in fake.ops if op.stream is escaped)[0]
        ordering = self._event_on(fake, escaped)
        self.assertIn(escaped_op, ordering.covered)
        guard = self._guard_event(fake, fake.side)
        self.assertIn(escaped_op, guard.covered)
        self.assertEqual(fake.record_stream_calls, [escaped])
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_dependency_event_record_failure_preserves_primary_and_q(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 73)
        fake.fail_event_record_on = escaped

        def partial_clone(*args, **kwargs):
            fake.set_current(escaped)
            fake.enqueue("d2d")
            raise RuntimeError("partial clone enqueue error")

        with self._run(fake), mock.patch.object(type(query), "clone", partial_clone):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        error = caught.exception
        self.assertEqual(str(error), "partial clone enqueue error")
        self.assertIn("simulated dependency Event record failure",
                      {str(item) for item in getattr(error, "kv_cleanup_errors", ())})
        self.assertEqual(fake.record_stream_calls, [escaped])
        escaped_op = tuple(op for op in fake.ops if op.stream is escaped)[0]
        # Failed coverage edge: UNPROVEN retention, no bound Guard Event.
        self.assertFalse([event for event in fake.events
                          if event.recorded_stream is fake.side])
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.unproven)
        self.assertTrue(guard.retained_refs)
        self.assertFalse(escaped_op.completed)
        self.assertEqual(self.runtime.store.active_execution_guards, 1)
        self.unrecoverable = True

    def test_dependency_wait_failure_preserves_primary_and_q(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 74)
        fake.side.fail_wait = True

        def partial_clone(*args, **kwargs):
            fake.set_current(escaped)
            fake.enqueue("d2d")
            raise RuntimeError("partial clone enqueue error")

        with self._run(fake), mock.patch.object(type(query), "clone", partial_clone):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        error = caught.exception
        self.assertEqual(str(error), "partial clone enqueue error")
        self.assertIn("simulated dependency wait failure",
                      {str(item) for item in getattr(error, "kv_cleanup_errors", ())})
        self.assertEqual(fake.record_stream_calls, [escaped])
        escaped_op = tuple(op for op in fake.ops if op.stream is escaped)[0]
        dependency = self._event_on(fake, escaped)
        self.assertIn(escaped_op, dependency.covered)
        # Failed coverage edge: UNPROVEN retention, no bound Guard Event.
        self.assertFalse([event for event in fake.events
                          if event.recorded_stream is fake.side])
        guard = next(iter(self.runtime.active_tier._execution_guards.values()))
        self.assertTrue(guard.unproven)
        self.assertTrue(guard.retained_refs)
        self.assertEqual(self.runtime.store.active_execution_guards, 1)
        self.unrecoverable = True

    def test_record_stream_failure_preserves_primary_and_still_orders(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        escaped = _FakeStream("cuda:0", 75)
        fake.fail_record_stream = True

        def partial_clone(*args, **kwargs):
            fake.set_current(escaped)
            fake.enqueue("d2d")
            raise RuntimeError("partial clone enqueue error")

        with self._run(fake), mock.patch.object(type(query), "clone", partial_clone):
            with self.assertRaises(RuntimeError) as caught:
                self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        error = caught.exception
        self.assertEqual(str(error), "partial clone enqueue error")
        self.assertIn("simulated record_stream failure",
                      {str(item) for item in getattr(error, "kv_cleanup_errors", ())})
        self.assertEqual(fake.record_stream_calls, [])
        escaped_op = tuple(op for op in fake.ops if op.stream is escaped)[0]
        guard = self._guard_event(fake, fake.side)
        self.assertIn(escaped_op, guard.covered)
        self.assertEqual(fake.uncompleted(), ())
        self.assertEqual(self.runtime.store.active_execution_guards, 0)

    def test_ordinary_metadata_exception_keeps_work_on_bound(self):
        fake = _FakeCuda(start="side")
        query = self._query(fake)
        calls = []

        def fail_second(values, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("metadata upload failed")
            return fake._torch_tensor(values, **kwargs)

        with self._run(fake, tensor_side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "metadata upload failed"):
                self.execution._attend_dense_device(
                self.state, 0, query, query_ready=self._ticket(fake, query))
        self.assertEqual(self.provider_requests, [])
        h2d = fake.ops_on(fake.side)
        self.assertEqual(len(h2d), 1)
        self.assertTrue(h2d[0].completed)
        guard = self._guard_event(fake, fake.side)
        self.assertIn(h2d[0], guard.covered)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.runtime._metrics.dense_guard_close_calls, 1)

    # -- shared device-hit helper unchanged --------------------------------

    def test_shared_device_hit_does_not_query_cuda_streams(self):
        guard = self.runtime.active_tier.begin_hot_cache_execution(
            self.state.request_id)
        try:
            snapshot = self.execution._dense_validate_and_snapshot(
                self.state, 0, guard=guard)
            selected = self.execution._build_dense_device_view(
                snapshot, device="cpu")
            batch = self.execution._dense_batch_from_snapshot(
                self.state, 0, snapshot, selected, "cpu")
            key_pool, value_pool = self.runtime.store.layer_view(0)
            request = DevicePagedAttentionInput(
                query=torch.ones(1, 2, 4, dtype=torch.float16),
                key_pool_view=key_pool, value_pool_view=value_pool,
                batch_view=batch, page_size=self.runtime.page_size,
                num_query_heads=self.runtime.num_query_heads,
                num_kv_heads=self.runtime.num_kv_heads,
                head_dim=self.runtime.head_dim,
                softmax_scale=self.runtime.softmax_scale, causal=True,
                kv_dtype=self.runtime.policy.dtype.value,
                output_dtype=self.runtime.policy.dtype.value,
                selected_pages=selected, workspace=None,
                return_logsumexp=False)
            provider = mock.Mock(return_value=PagedAttentionOutput(
                torch.ones_like(request.query), None, {"workspace_bytes": 0}))
            with mock.patch.object(
                    self.runtime.dispatcher, "execute_device", provider), \
                    mock.patch.object(
                        torch.cuda, "current_stream",
                        side_effect=AssertionError("shared path queried a stream")), \
                    mock.patch.object(
                        torch.cuda, "default_stream",
                        side_effect=AssertionError("shared path queried default")), \
                    mock.patch.object(
                        torch.cuda, "stream",
                        side_effect=AssertionError("shared path entered a stream")):
                result = self.execution._attend_active_tier_device_hit(
                    self.state, 0, request, guard)
        finally:
            if self.runtime.store.active_execution_guards:
                self.runtime.active_tier.quiesce(timeout=2)
        self.assertIsNotNone(result)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)


if __name__ == "__main__":
    unittest.main()
