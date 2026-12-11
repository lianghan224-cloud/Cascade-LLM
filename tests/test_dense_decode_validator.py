"""R6.4 Dense Host-validator and staged-tail CPU tests.

Every test drives the production
``KVExecutionCoordinator._dense_validate_and_snapshot`` seam on the real CPU
Active-Tier fixture (``tests.test_active_tier_runtime.ActiveTierRuntimeTest``).
The seam is a pure Host function: no CUDA API, no device readback and no
Tiered-attention route is exercised here.

The frozen seam contract is the externally retained R6.4 helper-contract record.
Corruption is injected only through controlled data/authority fields (a copied
PageDescriptor, a mutable Location record or a CPU-store slot record); the
validator itself and its expected answer are never mocked.
"""

import copy
import math
import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from unittest import mock

from layer_streaming.kv.device_metadata import DEVICE_PAGE_GPU
from layer_streaming.kv.errors import KVLifecycleError
from layer_streaming.kv.stores import ResidencyState
from layer_streaming.kv.types import PageState
from tests import test_active_tier_runtime as _fixture_module

_SCALAR_KEYS = (
    "eligible",
    "reason",
    "length",
    "required_pages",
    "resident_pages",
    "staged_rows",
    "extra_handles",
)

_ROW_KEYS = (
    "page_ids",
    "logical_ids",
    "valid_tokens",
    "physical_slots",
    "expected_epochs",
    "current_epochs",
    "expected_generations",
    "current_generations",
    "location_flags",
    "staged_mask",
)


class _DenseValidatorBase(unittest.TestCase):
    """Borrow the existing CPU Active-Tier fixture without inheriting it."""

    def setUp(self):
        self.fixture = _fixture_module.ActiveTierRuntimeTest()
        self.page_size = int(self.fixture.page_size)
        self.layer_count = int(self.fixture.layers)
        self._runtimes = []

    def tearDown(self):
        for runtime in reversed(self._runtimes):
            runtime.close()
            runtime.close()
            self.assertTrue(runtime._closed)
            self.assertEqual(runtime.page_pool.allocated_pages, 0)
            self.assertEqual(runtime.store.active_execution_guards, 0)
            self.assertFalse(runtime.active_tier._operations)
        self._runtimes = []

    def make_runtime(self, *, logical_pages, hot_pages):
        runtime = self.fixture.make_runtime(
            True, logical_pages=logical_pages, hot_pages=hot_pages
        )
        self._runtimes.append(runtime)
        return runtime

    def append_layers(self, runtime, state, start, count, layers=None):
        for layer in (range(self.layer_count) if layers is None else layers):
            key, value = self.fixture.payload(layer, start, count)
            runtime.append((state,), layer, key, value, (count,))

    def committed_request(self, runtime, total_tokens, max_length=None):
        state = runtime.create_request(
            total_tokens if max_length is None else max_length
        )
        self.append_layers(runtime, state, 0, total_tokens)
        self.assertIsNone(state.pending_append)
        self.assertEqual(state.sequence_length, total_tokens)
        return state

    def snapshot(self, runtime, state, layer=0, query_position=None):
        """Call the frozen seam under a real (never submitted) arena Guard."""

        guard = runtime.active_tier.begin_hot_cache_execution(state.request_id)
        try:
            return runtime.execution._dense_validate_and_snapshot(
                state, layer, guard=guard, query_position=query_position
            )
        finally:
            if not guard.closed:
                guard.abort()

    def assert_corrupt(self, runtime, state, layer=0):
        with self.assertRaisesRegex(KVLifecycleError, "CORRUPT Dense"):
            self.snapshot(runtime, state, layer)

    def assert_contract_keys(self, snapshot):
        for name in _SCALAR_KEYS + _ROW_KEYS:
            self.assertIn(name, snapshot)
        self.assertIsInstance(snapshot["eligible"], bool)
        for name in (
            "length",
            "required_pages",
            "resident_pages",
            "staged_rows",
            "extra_handles",
        ):
            self.assertIsInstance(snapshot[name], int)
        count = int(snapshot["required_pages"])
        for name in _ROW_KEYS:
            self.assertEqual(len(snapshot[name]), count)

    def keys_for(self, runtime, state):
        return [runtime._tier_registered_key(handle)
                for handle in state.block_table.handles]

    @contextmanager
    def _fake_descriptor(self, runtime, handle, fake):
        """Return a controlled descriptor copy for one handle only."""

        original = runtime.page_pool.descriptor

        def descriptor(value):
            if value is handle:
                return fake
            return original(value)

        with mock.patch.object(
            runtime.page_pool, "descriptor", side_effect=descriptor
        ):
            yield

    def build_cold_staged_request(self, *, logical_pages=2, hot_pages=4):
        """Commit ``P+5`` tokens, evict page 0, then stage one layer-0 token."""

        page_size = self.page_size
        runtime = self.make_runtime(
            logical_pages=logical_pages, hot_pages=hot_pages
        )
        state = self.committed_request(
            runtime, page_size + 5, max_length=page_size + 6
        )
        handles = list(state.block_table.handles)
        cold_key = runtime._tier_registered_key(handles[0])
        runtime.active_tier.evict(cold_key).wait(timeout_seconds=2.0)
        self.assertFalse(runtime.active_tier._gpu_resident(cold_key, 0))
        self.assertTrue(runtime.active_tier._cpu_resident(cold_key))
        key, value = self.fixture.payload(0, page_size + 5, 1)
        runtime.append((state,), 0, key, value, (1,))
        self.assertEqual(state.pending_append.start, page_size + 5)
        return runtime, state, cold_key


class TestCommittedDenseSnapshot(_DenseValidatorBase):
    """Host coverage, ordering, identity and the committed-tail branch."""

    def test_committed_coverage_ordering_and_authority(self):
        page_size = self.page_size
        lengths = (
            1,
            page_size - 1,
            page_size,
            page_size + 1,
            2 * page_size - 1,
            2 * page_size,
            2 * page_size + 1,
        )
        for length in lengths:
            with self.subTest(length=length):
                required = max(1, int(math.ceil(length / float(page_size))))
                # One spare hot page keeps the committed pages GPU resident:
                # the fixture evicts as soon as used reaches the high watermark.
                runtime = self.make_runtime(
                    logical_pages=required, hot_pages=required + 1
                )
                state = self.committed_request(runtime, length)
                snapshot = self.snapshot(runtime, state, 0)
                self.assert_contract_keys(snapshot)
                self.assertTrue(snapshot["eligible"])
                self.assertIsNone(snapshot["reason"])
                self.assertEqual(snapshot["length"], length)
                self.assertEqual(snapshot["required_pages"], required)
                self.assertEqual(snapshot["resident_pages"], required)
                self.assertEqual(snapshot["staged_rows"], 0)
                self.assertEqual(snapshot["extra_handles"], 0)

                expected_valid = [
                    min(page_size, length - index * page_size)
                    for index in range(required)
                ]
                self.assertEqual(
                    list(snapshot["logical_ids"]), list(range(required))
                )
                self.assertEqual(
                    list(snapshot["valid_tokens"]), expected_valid
                )
                self.assertEqual(sum(snapshot["valid_tokens"]), length)
                self.assertEqual(
                    list(snapshot["staged_mask"]), [False] * required
                )

                handles = state.block_table.handles
                self.assertEqual(
                    list(snapshot["page_ids"]),
                    [handle.page_id for handle in handles[:required]],
                )
                slots = list(snapshot["physical_slots"])
                self.assertEqual(len(slots), required)
                self.assertTrue(all(isinstance(item, int) for item in slots))
                self.assertTrue(
                    all(
                        0 <= item < runtime.store.gpu_capacity_pages
                        for item in slots
                    )
                )
                self.assertEqual(len(set(slots)), required)

                for index, handle in enumerate(handles[:required]):
                    descriptor = runtime.page_pool.descriptor(handle)
                    key = runtime._tier_registered_key(handle)
                    self.assertIsNotNone(key)
                    self.assertEqual(
                        snapshot["expected_generations"][index],
                        handle.generation,
                    )
                    self.assertEqual(
                        snapshot["current_generations"][index],
                        descriptor.generation,
                    )
                    self.assertEqual(
                        snapshot["expected_epochs"][index], key.data_epoch
                    )
                    self.assertEqual(
                        snapshot["current_epochs"][index],
                        descriptor.data_version,
                    )
                    self.assertEqual(
                        snapshot["expected_epochs"][index],
                        snapshot["current_epochs"][index],
                    )
                    self.assertTrue(
                        int(snapshot["location_flags"][index])
                        & DEVICE_PAGE_GPU
                    )

                # The second committed layer must expose the same extent.
                other = self.snapshot(runtime, state, 1)
                self.assertTrue(other["eligible"])
                self.assertEqual(other["length"], length)
                self.assertEqual(
                    list(other["valid_tokens"]), expected_valid
                )

    def test_committed_partial_tail_is_read_directly(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=2, hot_pages=3)
        state = self.committed_request(runtime, page_size + 5)
        handles = list(state.block_table.handles)
        self.assertEqual(
            runtime.page_pool.descriptor(handles[1]).valid_tokens, 5
        )
        for layer in range(self.layer_count):
            snapshot = self.snapshot(runtime, state, layer)
            self.assertTrue(snapshot["eligible"])
            self.assertEqual(snapshot["length"], page_size + 5)
            self.assertEqual(snapshot["required_pages"], 2)
            self.assertEqual(snapshot["staged_rows"], 0)
            self.assertEqual(
                list(snapshot["valid_tokens"]), [page_size, 5]
            )
            self.assertEqual(
                list(snapshot["staged_mask"]), [False, False]
            )
            self.assertEqual(
                sum(snapshot["valid_tokens"]), page_size + 5
            )

        # Descriptor valid extent contradicts the committed request tail.
        tail_descriptor = runtime.page_pool.descriptor(handles[1])
        with mock.patch.object(tail_descriptor, "valid_tokens", 4):
            self.assert_corrupt(runtime, state)


class TestHostCoverageAndMapping(_DenseValidatorBase):
    """Short coverage, logical ordering, unique mapping and refs."""

    def test_short_handles_swapped_order_and_bad_mapping(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=2, hot_pages=3)
        state = self.committed_request(runtime, 2 * page_size)
        handles = list(state.block_table.handles)
        self.assertEqual(len(handles), 2)

        # N=2 but only one authoritative handle: semantic short coverage.
        with mock.patch.object(
            state.block_table, "handles", [handles[0]]
        ):
            self.assert_corrupt(runtime, state)

        # The same PageHandle twice is a duplicate page identity.
        with mock.patch.object(
            state.block_table, "handles", [handles[0], handles[0]]
        ):
            self.assert_corrupt(runtime, state)

        # Reversed handles break the required logical 0..N-1 ordering.
        with mock.patch.object(
            state.block_table, "handles", [handles[1], handles[0]]
        ):
            self.assert_corrupt(runtime, state)

        # Two logical pages resolving to the same request mapping.
        with mock.patch.object(
            runtime.ownership,
            "request_mapping",
            side_effect=lambda state, logical: (
                "request", int(state.request_id), 0
            ),
        ):
            self.assert_corrupt(runtime, state)

        # Out-of-range / shifted logical mapping.
        with mock.patch.object(
            runtime.ownership,
            "request_mapping",
            side_effect=lambda state, logical: (
                "request", int(state.request_id), int(logical) + 1
            ),
        ):
            self.assert_corrupt(runtime, state)

        # A live ref without its request logical mapping.
        descriptor = runtime.page_pool.descriptor(handles[0])
        with mock.patch.object(descriptor, "logical_mappings", set()):
            self.assert_corrupt(runtime, state)

    def test_extra_reserved_handle_is_counted_not_executed(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=2, hot_pages=3)
        state = self.committed_request(runtime, page_size)
        handles = list(state.block_table.handles)
        self.assertEqual(len(handles), 1)
        with mock.patch.object(
            state.block_table, "handles", handles + [handles[0]]
        ):
            snapshot = self.snapshot(runtime, state)
        self.assertTrue(snapshot["eligible"])
        self.assertEqual(snapshot["required_pages"], 1)
        self.assertEqual(snapshot["extra_handles"], 1)
        self.assertEqual(list(snapshot["logical_ids"]), [0])

    def test_free_releasing_and_unreferenced_page_is_corrupt(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=2, hot_pages=3)
        state = self.committed_request(runtime, 2 * page_size)
        descriptor = runtime.page_pool.descriptor(
            state.block_table.handles[0]
        )
        with mock.patch.object(descriptor, "ref_count", 0):
            self.assert_corrupt(runtime, state)
        with mock.patch.object(descriptor, "state", PageState.FREE):
            self.assert_corrupt(runtime, state)
        with mock.patch.object(
            descriptor, "state", PageState.RELEASING
        ):
            self.assert_corrupt(runtime, state)


class TestGenerationEpochSlotIdentity(_DenseValidatorBase):
    """Page generation, data epoch and HotCache slot identity authority."""

    def test_generation_epoch_and_slot_corruption(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=2, hot_pages=3)
        state = self.committed_request(runtime, 2 * page_size)
        handles = list(state.block_table.handles)
        keys = [runtime._tier_registered_key(handle) for handle in handles]
        descriptor = runtime.page_pool.descriptor(handles[0])

        fake = copy.copy(descriptor)
        fake.generation = descriptor.generation + 1
        with self._fake_descriptor(runtime, handles[0], fake):
            self.assert_corrupt(runtime, state)

        # Page-id / handle identity drift (different PagePool namespace).
        fake = copy.copy(descriptor)
        fake.page_id = descriptor.page_id + 1
        with self._fake_descriptor(runtime, handles[0], fake):
            self.assert_corrupt(runtime, state)

        fake = copy.copy(descriptor)
        fake.data_version = keys[0].data_epoch + 1
        with self._fake_descriptor(runtime, handles[0], fake):
            self.assert_corrupt(runtime, state)

        location_zero = runtime.store.location_set(keys[0], 0)
        location_one = runtime.store.location_set(keys[1], 0)
        slot_handle = location_one.gpu_slot
        self.assertIsNotNone(slot_handle)
        self.assertNotEqual(location_zero.gpu_slot, slot_handle)

        # Two logical pages must never share one physical slot.
        with mock.patch.object(
            location_one, "gpu_slot", location_zero.gpu_slot
        ):
            self.assert_corrupt(runtime, state)

        # Stale slot generation.
        with mock.patch.object(
            location_one,
            "gpu_slot",
            replace(slot_handle, generation=slot_handle.generation + 1),
        ):
            self.assert_corrupt(runtime, state)

        # Slot outside the arena capacity.
        with mock.patch.object(
            location_one,
            "gpu_slot",
            replace(
                slot_handle, slot_id=runtime.store.gpu_capacity_pages
            ),
        ):
            self.assert_corrupt(runtime, state)

        # Current layer claimed RESIDENT but the slot is not.
        with ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(location_one, "gpu_slot", None)
            )
            stack.enter_context(
                mock.patch.object(
                    location_one, "gpu_state", ResidencyState.ABSENT
                )
            )
            self.assert_corrupt(runtime, state)


class TestStagedTailAndFinalCommit(_DenseValidatorBase):
    """Staged existing/new tails on layer 0 and the final commit branch."""

    def test_staged_existing_partial_tail_then_final_commit(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=2, hot_pages=3)
        state = self.committed_request(
            runtime, page_size + 5, max_length=page_size + 6
        )
        handles = list(state.block_table.handles)
        tail = runtime.page_pool.descriptor(handles[1])
        old_epoch = tail.data_version
        self.assertEqual(tail.valid_tokens, 5)
        old_key = runtime._tier_registered_key(handles[1])
        self.assertEqual(old_key.data_epoch, old_epoch)

        key, value = self.fixture.payload(0, page_size + 5, 1)
        runtime.append((state,), 0, key, value, (1,))
        transaction = state.pending_append
        self.assertIsNotNone(transaction)
        self.assertEqual(transaction.token_count, 1)
        self.assertEqual(transaction.start, page_size + 5)
        self.assertEqual(transaction.end, page_size + 6)
        self.assertIn(0, transaction.completed_layers)
        fence = transaction.layer_fences[0]
        self.assertEqual(fence.kind, "append")
        # The CPU append surrogate is exactly this existing CPU-only variant.
        self.assertIsNone(fence.cuda_event)
        self.assertTrue(fence.wait_succeeded)
        self.assertIsNone(fence.error)
        entry = runtime._tier_pending_appends[state.request_id][0]
        self.assertEqual(entry["logical"], 1)
        self.assertEqual(entry["handle"], handles[1])

        snapshot = self.snapshot(runtime, state, 0)
        self.assert_contract_keys(snapshot)
        self.assertTrue(snapshot["eligible"])
        self.assertIsNone(snapshot["reason"])
        self.assertEqual(snapshot["length"], page_size + 6)
        self.assertEqual(snapshot["required_pages"], 2)
        self.assertEqual(snapshot["resident_pages"], 2)
        self.assertEqual(snapshot["staged_rows"], 1)
        self.assertEqual(snapshot["extra_handles"], 0)
        self.assertEqual(
            list(snapshot["valid_tokens"]), [page_size, 6]
        )
        self.assertEqual(
            list(snapshot["staged_mask"]), [False, True]
        )
        # The staged read extends old+1 without creating a synthetic epoch.
        self.assertEqual(tail.valid_tokens, 5)
        self.assertEqual(tail.data_version, old_epoch)
        self.assertEqual(snapshot["expected_epochs"][1], old_epoch)
        self.assertEqual(snapshot["current_epochs"][1], old_epoch)
        self.assertEqual(
            snapshot["expected_generations"][1], handles[1].generation
        )
        self.assertEqual(
            snapshot["current_generations"][1], tail.generation
        )
        self.assertTrue(int(snapshot["location_flags"][1]) & DEVICE_PAGE_GPU)

        # The final layer append commits the transaction before attention.
        key, value = self.fixture.payload(1, page_size + 5, 1)
        runtime.append((state,), 1, key, value, (1,))
        self.assertIsNone(state.pending_append)
        self.assertEqual(state.sequence_length, page_size + 6)
        final = self.snapshot(runtime, state, 1)
        self.assertTrue(final["eligible"])
        self.assertIsNone(final["reason"])
        self.assertEqual(final["length"], page_size + 6)
        self.assertEqual(final["staged_rows"], 0)
        self.assertEqual(
            list(final["staged_mask"]), [False, False]
        )
        self.assertEqual(
            list(final["valid_tokens"]), [page_size, 6]
        )
        committed = runtime.page_pool.descriptor(handles[1])
        self.assertEqual(committed.valid_tokens, 6)
        self.assertNotEqual(committed.data_version, old_epoch)
        new_key = runtime._tier_registered_key(handles[1])
        self.assertEqual(
            final["expected_epochs"][1], new_key.data_epoch
        )
        self.assertEqual(
            final["expected_epochs"][1], final["current_epochs"][1]
        )

    def test_staged_new_page_layer0_then_final_commit(self):
        page_size = self.page_size
        runtime = self.make_runtime(logical_pages=3, hot_pages=4)
        state = self.committed_request(
            runtime, 2 * page_size, max_length=2 * page_size + 1
        )
        handles = list(state.block_table.handles)
        self.assertEqual(len(handles), 2)

        key, value = self.fixture.payload(0, 2 * page_size, 1)
        runtime.append((state,), 0, key, value, (1,))
        self.assertEqual(len(state.block_table.handles), 3)
        new_handle = state.block_table.handles[2]
        new_key = runtime._tier_registered_key(new_handle)
        self.assertIsNotNone(new_key)
        new_descriptor = runtime.page_pool.descriptor(new_handle)
        self.assertEqual(new_descriptor.valid_tokens, 0)
        slot_handle = runtime.store.location_set(new_key, 0).gpu_slot
        self.assertIsNotNone(slot_handle)
        # Only layer 0 is published; the cross-layer slot is still LOADING.
        self.assertEqual(
            runtime.store._slots[slot_handle.slot_id].state,
            ResidencyState.LOADING,
        )

        snapshot = self.snapshot(runtime, state, 0)
        self.assert_contract_keys(snapshot)
        self.assertTrue(snapshot["eligible"])
        self.assertIsNone(snapshot["reason"])
        self.assertEqual(snapshot["length"], 2 * page_size + 1)
        self.assertEqual(snapshot["required_pages"], 3)
        self.assertEqual(snapshot["resident_pages"], 3)
        self.assertEqual(snapshot["staged_rows"], 1)
        self.assertEqual(
            list(snapshot["valid_tokens"]), [page_size, page_size, 1]
        )
        self.assertEqual(
            list(snapshot["staged_mask"]), [False, False, True]
        )
        self.assertEqual(
            snapshot["expected_epochs"][2], new_key.data_epoch
        )
        self.assertEqual(
            snapshot["current_epochs"][2], new_descriptor.data_version
        )
        self.assertEqual(
            snapshot["expected_generations"][2], new_handle.generation
        )
        self.assertEqual(
            snapshot["current_generations"][2],
            new_descriptor.generation,
        )
        self.assertTrue(int(snapshot["location_flags"][2]) & DEVICE_PAGE_GPU)

        key, value = self.fixture.payload(1, 2 * page_size, 1)
        runtime.append((state,), 1, key, value, (1,))
        self.assertIsNone(state.pending_append)
        self.assertEqual(state.sequence_length, 2 * page_size + 1)
        final = self.snapshot(runtime, state, 1)
        self.assertTrue(final["eligible"])
        self.assertEqual(final["staged_rows"], 0)
        self.assertEqual(
            list(final["staged_mask"]), [False, False, False]
        )
        self.assertEqual(
            list(final["valid_tokens"]), [page_size, page_size, 1]
        )
        self.assertEqual(
            runtime.page_pool.descriptor(new_handle).valid_tokens, 1
        )


class TestColdPrefixFallback(_DenseValidatorBase):
    """Valid cold committed prefix vs stale/missing CPU payload and bad tail."""

    def test_valid_cold_prefix_with_proven_staged_tail_is_not_eligible(self):
        page_size = self.page_size
        runtime, state, cold_key = self.build_cold_staged_request()
        snapshot = self.snapshot(runtime, state, 0)
        self.assert_contract_keys(snapshot)
        self.assertFalse(snapshot["eligible"])
        self.assertEqual(snapshot["reason"], "cold_prefix")
        self.assertEqual(snapshot["length"], page_size + 6)
        self.assertEqual(snapshot["required_pages"], 2)
        self.assertEqual(snapshot["resident_pages"], 1)
        self.assertEqual(snapshot["staged_rows"], 1)
        self.assertEqual(
            list(snapshot["valid_tokens"]), [page_size, 6]
        )
        self.assertEqual(
            list(snapshot["staged_mask"]), [False, True]
        )
        self.assertEqual(snapshot["physical_slots"][0], -1)
        self.assertFalse(
            int(snapshot["location_flags"][0]) & DEVICE_PAGE_GPU
        )
        self.assertTrue(
            int(snapshot["location_flags"][1]) & DEVICE_PAGE_GPU
        )
        # The cold page still owns a complete same-key/epoch CPU replica.
        self.assertTrue(runtime.active_tier._cpu_resident(cold_key))

    def test_corrupt_staged_tail_beats_cold_prefix_fallback(self):
        page_size = self.page_size
        runtime, state, cold_key = self.build_cold_staged_request()
        transaction = state.pending_append
        fence = transaction.layer_fences[0]
        entry = runtime._tier_pending_appends[state.request_id][0]
        slot_record = runtime.store._slot_record(
            entry["slot"], page_key=entry["key"]
        )
        location = runtime.store.location_set(entry["key"], 0)

        with mock.patch.object(fence, "wait_succeeded", False):
            self.assert_corrupt(runtime, state)

        with mock.patch.dict(
            runtime._tier_pending_appends, {state.request_id: []}
        ):
            self.assert_corrupt(runtime, state)

        slot_record.pending_operations.add("bogus-write")
        try:
            self.assert_corrupt(runtime, state)
        finally:
            slot_record.pending_operations.discard("bogus-write")

        with mock.patch.object(
            location, "gpu_state", ResidencyState.LOADING
        ):
            self.assert_corrupt(runtime, state)

        # The prefix remains cold but valid across every corrupt-tail variant.
        self.assertFalse(runtime.active_tier._gpu_resident(cold_key, 0))
        self.assertTrue(runtime.active_tier._cpu_resident(cold_key))

    def test_cold_prefix_missing_or_stale_cpu_payload_is_corrupt(self):
        page_size = self.page_size
        for variant in ("missing", "stale_epoch", "short_valid"):
            with self.subTest(variant=variant):
                runtime, state, cold_key = self.build_cold_staged_request()
                locations = runtime.store.location_sets(cold_key)
                self.assertTrue(all(item.cpu_slot is not None
                                    for item in locations))
                if variant == "missing":
                    with ExitStack() as stack:
                        for location in locations:
                            stack.enter_context(
                                mock.patch.object(
                                    location, "cpu_slot", None
                                )
                            )
                            stack.enter_context(
                                mock.patch.object(
                                    location,
                                    "cpu_state",
                                    ResidencyState.ABSENT,
                                )
                            )
                            stack.enter_context(
                                mock.patch.object(
                                    location, "authoritative_tier", None
                                )
                            )
                        self.assert_corrupt(runtime, state)
                else:
                    # Corrupt the second layer only: all layers are checked.
                    handle = locations[1].cpu_slot
                    record = runtime.cpu_store._slots[handle.slot_id]
                    if variant == "stale_epoch":
                        with mock.patch.object(
                            record,
                            "data_epoch",
                            cold_key.data_epoch + 5,
                        ):
                            self.assert_corrupt(runtime, state)
                    else:
                        with mock.patch.object(
                            record, "valid_tokens", 1
                        ):
                            self.assert_corrupt(runtime, state)

    def test_capacity_never_bypasses_payload_or_tail_validation(self):
        page_size = self.page_size
        # hot capacity 2 with three required pages: the 32-token commit
        # already evicts one committed prefix page to its CPU replica.
        runtime = self.make_runtime(logical_pages=3, hot_pages=2)
        state = self.committed_request(
            runtime, 2 * page_size, max_length=2 * page_size + 1
        )
        key, value = self.fixture.payload(0, 2 * page_size, 1)
        runtime.append((state,), 0, key, value, (1,))
        self.assertEqual(len(state.block_table.handles), 3)
        keys = self.keys_for(runtime, state)
        resident = [
            runtime.active_tier._gpu_resident(page_key, 0)
            for page_key in keys
        ]
        self.assertEqual(resident.count(True), 2)
        self.assertEqual(resident.count(False), 1)
        cold_index = resident.index(False)
        cold_key = keys[cold_index]

        snapshot = self.snapshot(runtime, state, 0)
        self.assert_contract_keys(snapshot)
        self.assertFalse(snapshot["eligible"])
        self.assertEqual(snapshot["reason"], "capacity")
        self.assertEqual(snapshot["length"], 2 * page_size + 1)
        self.assertEqual(snapshot["required_pages"], 3)
        self.assertEqual(snapshot["resident_pages"], 2)
        self.assertEqual(snapshot["staged_rows"], 1)
        self.assertEqual(
            list(snapshot["valid_tokens"]), [page_size, page_size, 1]
        )
        self.assertEqual(
            list(snapshot["staged_mask"]), [False, False, True]
        )
        self.assertEqual(snapshot["physical_slots"][cold_index], -1)
        self.assertTrue(runtime.active_tier._cpu_resident(cold_key))

        # Missing cold-prefix payload: CORRUPT, never a capacity fallback.
        locations = runtime.store.location_sets(cold_key)
        with ExitStack() as stack:
            for location in locations:
                stack.enter_context(
                    mock.patch.object(location, "cpu_slot", None)
                )
                stack.enter_context(
                    mock.patch.object(
                        location, "cpu_state", ResidencyState.ABSENT
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        location, "authoritative_tier", None
                    )
                )
            self.assert_corrupt(runtime, state)

        # Unproven changed tail: CORRUPT even though capacity is exceeded.
        entry = runtime._tier_pending_appends[state.request_id][-1]
        self.assertEqual(entry["logical"], 2)
        fence = state.pending_append.layer_fences[0]
        with mock.patch.object(fence, "wait_succeeded", False):
            self.assert_corrupt(runtime, state)

        # Unknown in-flight write on the changed tail is also CORRUPT.
        slot_record = runtime.store._slot_record(
            entry["slot"], page_key=entry["key"]
        )
        slot_record.pending_operations.add("bogus-write")
        try:
            self.assert_corrupt(runtime, state)
        finally:
            slot_record.pending_operations.discard("bogus-write")


if __name__ == "__main__":
    unittest.main()
