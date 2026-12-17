"""Independent CPU contract tests for paged workload and strict device dispatch."""
from dataclasses import replace
import unittest
from unittest import mock

import torch

from layer_streaming.attention.paged import (
    DevicePagedAttentionInput,
    PagedAttentionBackend,
    PagedAttentionDispatcher,
    PagedAttentionOutput,
    PagedAttentionRegistry,
    PagedWorkload,
    ReferencePagedExactBackend,
    classify_paged_workload,
)
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv.page_view import DeviceSelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping
from layer_streaming.providers.base import PagedProviderBundle
import tests.test_active_tier_runtime as active_fixtures


def _batch(query, sequence):
    query = tuple(query)
    sequence = tuple(sequence)
    qptr = [0]
    positions = []
    for q, s in zip(query, sequence):
        qptr.append(qptr[-1] + q)
        positions.extend(range(s - q, s))
    count = sum((s + 15) // 16 for s in sequence)
    empty = torch.empty(0, dtype=torch.int32)
    return PagedBatchView(
        request_ids=tuple(range(10, 10 + len(query))),
        query_indptr=torch.tensor(qptr, dtype=torch.int32),
        block_table_indptr=torch.tensor([0, count], dtype=torch.int32)
        if len(query) == 1 else torch.tensor([0, 1, count], dtype=torch.int32),
        flat_block_table=torch.arange(count, dtype=torch.int32),
        flat_logical_block_ids=torch.arange(count, dtype=torch.int32),
        flat_page_valid_tokens=torch.full((count,), 16, dtype=torch.int32),
        sequence_lengths=torch.tensor(sequence, dtype=torch.int32),
        query_lengths=torch.tensor(query, dtype=torch.int32),
        tail_valid_tokens=torch.tensor([s % 16 or 16 for s in sequence], dtype=torch.int32),
        slot_mapping=SlotMapping(empty, empty),
        query_positions=torch.tensor(positions, dtype=torch.int32),
        page_size=16,
        layer=0,
        host_query_lengths=query,
        host_sequence_lengths=sequence,
    )


class _Backend(PagedAttentionBackend):
    name = "orca_contract_backend"
    supports_device_selected_view = True
    workload_kinds = ("decode",)

    def __init__(self):
        self.calls = 0

    def capability(self):
        return replace(ReferencePagedExactBackend().capability(), provider_name=self.name)

    def estimate_workspace(self, request):
        return None

    def decode_device(self, request):
        self.calls += 1
        return PagedAttentionOutput(request.query.clone(), None, {"workspace_bytes": 0})


def _request(batch=None):
    batch = batch or _batch((1,), (25,))
    selected = DeviceSelectedPageView(
        flat_page_ids=torch.tensor([0, 1], dtype=torch.int32),
        block_table_indptr=torch.tensor([0, 2], dtype=torch.int32),
        logical_block_ids=torch.tensor([0, 1], dtype=torch.int32),
        page_valid_tokens=torch.tensor([16, 9], dtype=torch.int32),
        selection_name="dense", exact=True, metadata={},
        gpu_physical_slots=torch.tensor([0, 1], dtype=torch.int32),
        expected_epochs=torch.tensor([3, 4]), current_epochs=torch.tensor([3, 4]),
        expected_generations=torch.tensor([5, 6]), current_generations=torch.tensor([5, 6]),
        location_flags=torch.ones(2, dtype=torch.int32),
        valid_mask=torch.ones(2, dtype=torch.bool),
        error_mask=torch.zeros(2, dtype=torch.int32), selection_count=2,
    )
    return DevicePagedAttentionInput(
        query=torch.ones((1, 2, 4), dtype=torch.float16),
        key_pool_view=torch.zeros((2, 1, 16, 4), dtype=torch.float16),
        value_pool_view=torch.zeros((2, 1, 16, 4), dtype=torch.float16),
        batch_view=batch, page_size=16, num_query_heads=2, num_kv_heads=1,
        head_dim=4, softmax_scale=0.5, causal=True, kv_dtype="fp16",
        output_dtype="fp16", selected_pages=selected,
    )


def _dispatcher(backend):
    registry = PagedAttentionRegistry()
    kernel = TorchPagedKVKernelBackend()
    registry.register(PagedProviderBundle("configured", backend, kernel))
    registry.register(PagedProviderBundle(
        "reference_paged_exact", ReferencePagedExactBackend(), kernel))
    return PagedAttentionDispatcher(registry, "configured", allow_reference=True)


class OrcaPagedContractTest(unittest.TestCase):
    def test_workload_truth_table_includes_q1_prefill_and_mixed_shapes(self):
        cases = (
            ((1,), (1,), PagedWorkload.FULL_PREFILL),
            ((1,), (25,), PagedWorkload.DECODE),
            ((3,), (28,), PagedWorkload.SHORT_SUFFIX),
            ((9,), (34,), PagedWorkload.CHUNKED_PREFILL),
            ((1, 3), (17, 3), PagedWorkload.SHORT_SUFFIX),
        )
        for query, sequence, expected in cases:
            with self.subTest(query=query, sequence=sequence):
                self.assertEqual(classify_paged_workload(_batch(query, sequence)), expected)

    def test_host_lengths_are_build_time_truth_and_mismatch_is_rejected(self):
        batch = _batch((1,), (25,))
        batch.query_lengths.fill_(7)
        batch.sequence_lengths.fill_(7)
        self.assertEqual(classify_paged_workload(batch), PagedWorkload.DECODE)
        with self.assertRaisesRegex(ValueError, "host query lengths do not match"):
            replace(batch, host_query_lengths=(2,))

    def test_execute_device_positive_and_rejections_preserve_dispatch_state(self):
        backend = _Backend()
        dispatcher = _dispatcher(backend)
        result = dispatcher.execute_device(_request(), phase=PagedWorkload.DECODE)
        self.assertTrue(torch.equal(result.output, torch.ones((1, 2, 4), dtype=torch.float16)))
        self.assertEqual(backend.calls, 1)
        before = dict(dispatcher.last_decision)
        for phase in ("prefill", "short_suffix", PagedWorkload.FULL_PREFILL):
            with self.subTest(phase=phase):
                with self.assertRaisesRegex(KVUnsupportedError, "UNSUPPORTED_DEVICE_SELECTED_VIEW"):
                    dispatcher.execute_device(_request(), phase=phase)
                self.assertEqual(backend.calls, 1)
                self.assertEqual(dispatcher.last_decision, before)

    def test_missing_metadata_and_forged_decode_reject_before_provider(self):
        backend = _Backend()
        dispatcher = _dispatcher(backend)
        missing = replace(_request().batch_view, host_query_lengths=None,
                          host_sequence_lengths=None)
        with self.assertRaisesRegex(ValueError, "host length metadata"):
            dispatcher.execute_device(replace(_request(), batch_view=missing), phase="decode")
        forged = _batch((1,), (1,))
        with self.assertRaisesRegex(ValueError, "decode"):
            dispatcher.execute_device(replace(_request(), batch_view=forged), phase="decode")
        self.assertEqual(backend.calls, 0)
        self.assertIsNone(dispatcher.last_decision)

    def _public_runtime(self, tokens=6):
        fixture = active_fixtures.ActiveTierRuntimeTest()
        runtime = fixture.make_runtime(tiered=True)
        state = runtime.create_request(16)
        key, value = fixture.payload(0, 0, tokens)
        runtime.append((state,), 0, key, value, (tokens,))
        query = torch.randn(tokens, fixture.query_heads, fixture.head_dim)
        return fixture, runtime, state, query

    def _assert_public_rejects_before_execution(self, runtime, state, query,
                                                query_lengths, phase,
                                                require_prepared=True):
        before = (
            tuple(state.layer_lengths),
            tuple(state.block_table.handles),
            runtime._metrics.attention_calls,
        )
        prepared = []
        original_prepare = runtime.prepare_batch

        def prepare(*args, **kwargs):
            batch = original_prepare(*args, **kwargs)
            prepared.append(batch)
            return batch

        with mock.patch.object(runtime, "prepare_batch", side_effect=prepare), \
             mock.patch.object(runtime.selection, "select",
                               side_effect=AssertionError("selection reached")), \
             mock.patch.object(runtime.active_tier, "begin_hot_cache_execution",
                               side_effect=AssertionError("guard reached")), \
             mock.patch.object(runtime.dispatcher, "execute",
                               side_effect=AssertionError("provider reached")):
            with self.assertRaises((TypeError, ValueError, KVLifecycleError)):
                runtime.attend((state,), 0, query, query_lengths, phase=phase)
        if require_prepared:
            self.assertEqual(len(prepared), 1)
        self.assertEqual(tuple(state.layer_lengths), before[0])
        self.assertEqual(tuple(state.block_table.handles), before[1])
        self.assertEqual(runtime._metrics.attention_calls, before[2])
        self.assertEqual(runtime.profile_stats()["active_hot_cache_execution_guards"], 0)

    def test_public_attend_rejects_unknown_labels_after_prepared_batch(self):
        fixture, runtime, state, query = self._public_runtime()
        try:
            for phase in ("", "bogus", "DECODED", object()):
                with self.subTest(phase=phase):
                    self._assert_public_rejects_before_execution(
                        runtime, state, query, (6,), phase)
        finally:
            runtime.close()

    def test_public_attend_rejects_forged_and_malformed_lengths_without_effects(self):
        fixture, runtime, state, query = self._public_runtime()
        try:
            for lengths, phase in (
                ((6,), "decode"),
                ((1,), "full_prefill"),
                ((5,), "short_suffix"),
                ((0,), None),
                ((-1,), None),
                ((7,), None),
                ((True,), None),
                ((6.0,), None),
                (("6",), None),
                ((torch.tensor(6),), None),
            ):
                value = lengths[0]
                shaped = (torch.randn(int(value), fixture.query_heads, fixture.head_dim)
                          if isinstance(value, (int, float, str)) and int(value) >= 0
                          else query)
                with self.subTest(lengths=lengths, phase=phase):
                    self._assert_public_rejects_before_execution(
                        runtime, state, shaped, lengths, phase,
                        require_prepared=False)
        finally:
            runtime.close()

    def test_public_attend_requires_authoritative_host_lengths_before_selection(self):
        fixture, runtime, state, query = self._public_runtime()
        original_prepare = runtime.prepare_batch
        try:
            for fields in (
                {"host_query_lengths": None, "host_sequence_lengths": None},
                {"host_query_lengths": None},
                {"host_sequence_lengths": None},
            ):
                def prepare(*args, _fields=fields, **kwargs):
                    return replace(original_prepare(*args, **kwargs), **_fields)

                with self.subTest(fields=fields), \
                     mock.patch.object(runtime, "prepare_batch", side_effect=prepare), \
                     mock.patch.object(runtime.selection, "select",
                                       side_effect=AssertionError("selection reached")), \
                     mock.patch.object(runtime.active_tier, "begin_hot_cache_execution",
                                       side_effect=AssertionError("guard reached")), \
                     mock.patch.object(runtime.dispatcher, "execute",
                                       side_effect=AssertionError("provider reached")):
                    with self.assertRaises((TypeError, ValueError)):
                        runtime.attend((state,), 0, query, (6,), phase="full-prefill")
                self.assertEqual(runtime.profile_stats()["active_hot_cache_execution_guards"], 0)
        finally:
            runtime.close()

    def test_public_attend_known_string_and_enum_aliases_execute(self):
        fixture, runtime, state, query = self._public_runtime()
        try:
            for phase in ("full_prefill", "full-prefill", PagedWorkload.FULL_PREFILL):
                with self.subTest(phase=phase):
                    result = runtime.attend((state,), 0, query, (6,), phase=phase)
                    self.assertEqual(result.provider_metrics["provider"],
                                     "tiered_streaming_exact_torch")
            one = query[:1]
            for phase in ("decode", PagedWorkload.DECODE):
                with self.subTest(phase=phase):
                    result = runtime.attend((state,), 0, one, (1,), phase=phase)
                    self.assertEqual(result.provider_metrics["provider"],
                                     "tiered_streaming_exact_torch")
        finally:
            runtime.close()

    def test_dense_q1_single_use_position_iterator_and_missing_positions_do_not_read_nonhost(self):
        fixture = active_fixtures.ActiveTierRuntimeTest()
        runtime = fixture.make_runtime(tiered=True, experimental_dense=True)
        state = runtime.create_request(16)
        key, value = fixture.payload(0, 0, 6)
        runtime.append((state,), 0, key, value, (6,))
        query = fixture.query(0, 5)

        class OneShotPositions:
            calls = 0

            def __iter__(self):
                self.calls += 1
                if self.calls != 1:
                    raise AssertionError("positions iterator consumed twice")
                yield torch.tensor([5], dtype=torch.int32)

        positions = OneShotPositions()
        original_tolist = torch.Tensor.tolist

        def deny_nonhost_readback(tensor):
            if tensor.device.type != "cpu":
                raise AssertionError("non-host metadata readback")
            return original_tolist(tensor)

        try:
            before = runtime.profile_stats()
            with mock.patch.object(torch.Tensor, "tolist", deny_nonhost_readback):
                explicit = runtime.attend(
                    (state,), 0, query, (1,), phase="decode",
                    query_positions=positions,
                )
                implicit = runtime.attend(
                    (state,), 0, query, (1,), phase="decode",
                    query_positions=None,
                )
            self.assertEqual(positions.calls, 1)
            self.assertEqual(explicit.provider_metrics["provider"],
                             "tiered_streaming_exact_torch")
            self.assertEqual(implicit.provider_metrics["provider"],
                             "tiered_streaming_exact_torch")
            after = runtime.profile_stats()
            self.assertEqual(after["query_positions_host_bridges"],
                             before["query_positions_host_bridges"])
            self.assertEqual(after["host_scalar_readbacks"],
                             before["host_scalar_readbacks"])
            self.assertEqual(after["active_hot_cache_execution_guards"], 0)
        finally:
            runtime.close()

    def test_public_execution_telemetry_matches_implicit_workload(self):
        fixture = active_fixtures.ActiveTierRuntimeTest()

        runtime = fixture.make_runtime(tiered=True)
        state = runtime.create_request(16)
        try:
            for layer in range(fixture.layers):
                key, value = fixture.payload(layer, 0, 1)
                runtime.append((state,), layer, key, value, (1,))
            runtime.attend((state,), 0, fixture.query(0, 0), (1,))
            summary = runtime.profile_stats()["actual_attention_execution_summary"]
            self.assertEqual(summary["last"]["workload"], "full_prefill")
            for layer in range(fixture.layers):
                key, value = fixture.payload(layer, 1, 1)
                runtime.append((state,), layer, key, value, (1,))
            runtime.attend((state,), 0, fixture.query(0, 1), (1,))
            summary = runtime.profile_stats()["actual_attention_execution_summary"]
            self.assertEqual(summary["last"]["workload"], "decode")
        finally:
            runtime.close()

        mixed = fixture.make_runtime(tiered=False)
        first = mixed.create_request(16)
        second = mixed.create_request(16)
        try:
            for layer in range(fixture.layers):
                prefix_key, prefix_value = fixture.payload(layer, 0, 1)
                mixed.append((second,), layer, prefix_key, prefix_value, (1,))
            for layer in range(fixture.layers):
                first_key, first_value = fixture.payload(layer, 0, 1)
                second_key, second_value = fixture.payload(layer, 1, 3)
                mixed.append(
                    (first, second), layer,
                    torch.cat((first_key, second_key)),
                    torch.cat((first_value, second_value)),
                    (1, 3),
                )
            query = torch.cat((fixture.query(0, 0),
                               fixture.query(0, 1).repeat(3, 1, 1)))
            mixed.attend((first, second), 0, query, (1, 3))
            summary = mixed.profile_stats()["actual_attention_execution_summary"]
            self.assertEqual(summary["last"]["workload"], "short_suffix")
        finally:
            mixed.close()

    def test_dense_readiness_validates_original_4d_query_before_flatten(self):
        fixture = active_fixtures.ActiveTierRuntimeTest()
        runtime = fixture.make_runtime(tiered=True, experimental_dense=True)
        state = runtime.create_request(16)
        for layer in range(fixture.layers):
            key, value = fixture.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        query = fixture.query(0, 5).transpose(0, 1).unsqueeze(0)
        ticket = object()
        order = []

        def validate(actual, declaration):
            order.append("validate")
            self.assertIs(actual, query)
            self.assertIs(declaration, ticket)
            self.assertEqual(actual.ndim, 4)

        def apply(actual, bound, declaration):
            order.append("order")
            self.assertIs(actual, query)
            self.assertIs(declaration, ticket)
            self.assertEqual(actual.ndim, 4)
            return "same_stream"

        original_select = runtime.selection.select

        def select(requests, layer, actual, batch):
            order.append("select")
            self.assertEqual(actual.ndim, 3)
            self.assertIsNot(actual, query)
            return original_select(requests, layer, actual, batch)

        try:
            with mock.patch.object(runtime.execution,
                                   "_dense_validate_query_readiness",
                                   side_effect=validate), \
                 mock.patch.object(runtime.execution,
                                   "_dense_apply_query_readiness",
                                   side_effect=apply), \
                 mock.patch.object(runtime.execution, "_dense_scope_reason",
                                   return_value="device"), \
                 mock.patch.object(runtime.selection, "select",
                                   side_effect=select):
                result = runtime.attend(
                    (state,), 0, query, (1,), phase="decode",
                    query_ready=ticket,
                )
            self.assertEqual(order[:2], ["validate", "order"])
            self.assertEqual(order[-1], "select")
            self.assertEqual(result.provider_metrics["provider"],
                             "tiered_streaming_exact_torch")
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
