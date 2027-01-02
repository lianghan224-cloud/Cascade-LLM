"""Guarded CPU T1/T5/T6 tests. Simulated loading is never CUDA qualification."""

from contextvars import copy_context
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase, mock

import torch

from layer_streaming.attention.paged.abi import PagedKVAppendInput
from layer_streaming.attention.paged import native_varlen_research as varlen
from layer_streaming.kv import cuda_writer
from layer_streaming.kv.errors import KVCapacityError, KVLifecycleError, KVProviderError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv.stores.gpu import GPUKVStore
from layer_streaming.kv.slot_mapping import SlotMapping, validate_pool_extent
from layer_streaming.providers.generic_cuda import module_cache, paged_attention
from layer_streaming.providers.generic_cuda.cuda_source import PAGED_ATTENTION_CUDA_SOURCE


def runtime(layers=1, heads=2, query_heads=4, size=16, pages=8):
    return PagedKVRuntime(layers, query_heads, heads, 8, pages, size, device="cpu",
                          dtype=torch.bfloat16, allow_reference=True)


def plan():
    return varlen.NativeVarlenResearchPlan(
        varlen.AttentionTarget("sm89"), device_index=0, geometry=(6, 2, 16),
        page_size=16, max_batch_requests=9, max_visible_length=64, workspace_bytes=4 << 20,
    )


def example(dtype=torch.int32):
    k = torch.arange(256).view(2, 16, 8).bfloat16()
    pools = [torch.full((4, 16, 16, 8), val, dtype=k.dtype) for val in (-1, -2)]
    slots = SlotMapping(torch.tensor([2, 3], dtype=dtype), torch.tensor([1, 3], dtype=dtype))
    return PagedKVAppendInput(k, -k, *pools, slots, 16, 16, 8)


def payload(count, heads=2, offset=0):
    data = torch.arange(offset, offset + count * heads * 8).reshape(count, heads, 8)
    return data.bfloat16()


class Layout(TestCase):
    def test_flat_address_oracle_preserves_prefix_and_unused_bits(self):
        generator = torch.Generator().manual_seed(193)
        for size in (16, 32):
            for query, heads in ((4, 4), (4, 2), (4, 1)):
                for length in (size - 1, size, size + 1):
                    with self.subTest(size=size, geometry=(query, heads), length=length):
                        with runtime(heads=heads, query_heads=query, size=size) as r:
                            # Hold two lower IDs, start the row at page 2, free
                            # page 0 and force its reuse for the next block.
                            old, other, row = [r.create_request(2 * size) for _ in range(3)]
                            prefix = payload(1, heads, 31)
                            r.append((old, other), 0, prefix.repeat(2, 1, 1),
                                     -prefix.repeat(2, 1, 1), (1, 1))
                            r.append((row,), 0, prefix, -prefix, (1,))
                            r.release(old)
                            pools = (r.store.keys[0], r.store.values[0])
                            # Install distinct bit-pattern sentinels in every unused slot.
                            for pool in pools:
                                pool[0].fill_(-70)
                                pool[1:, :, 1:].fill_(-71)
                                pool[3:].fill_(-72)
                            expected = [pool.view(torch.int16).flatten().clone() for pool in pools]
                            inputs = [torch.randint(-32768, 32768, (length, heads, 16),
                                      generator=generator, dtype=torch.int16)[:, :, ::2]
                                      for _ in range(2)]
                            for bits, reference in zip(inputs, expected):
                                for token in range(length):
                                    block, slot = divmod(token + 1, size)
                                    page = (2, 0)[block]
                                    for head in range(heads):
                                        base = ((page * heads + head) * size + slot) * 8
                                        reference[base:base + 8] = bits[token, head]
                            r.append((row,), 0, *(x.view(torch.bfloat16) for x in inputs), (length,))
                            self.assertEqual(row.sequence_length, 1 + length)
                            self.assertEqual([h.page_id for h in row.block_table.handles],
                                             [2] if length < size else [2, 0])
                            for pool, reference in zip(pools, expected):
                                self.assertTrue(torch.equal(pool.view(torch.int16).flatten(), reference))

    def test_int64_legal_for_torch_only_and_mixed_and_strided_rejected_by_cuda(self):
        a = example(torch.int64)
        self.assertEqual(a.slot_mapping.page_ids.view(torch.int32)[:2].tolist(), [2, 0])
        TorchPagedKVKernelBackend().append_kv(a)
        self.assertTrue(torch.equal(a.value_pool_view[3, :, 3], a.value[1]))
        b = example()
        cuda_writer.validate_cuda_layout(b)
        i32 = torch.tensor([2, 0, 3, 0], dtype=torch.int32)[::2]
        for mapping in (a.slot_mapping, SlotMapping(i32, b.slot_mapping.offsets),
                        SlotMapping(b.slot_mapping.page_ids, i32),
                        SlotMapping(b.slot_mapping.page_ids, a.slot_mapping.offsets),
                        SlotMapping(a.slot_mapping.page_ids, b.slot_mapping.offsets)):
            with self.assertRaisesRegex(ValueError, "contiguous int32"):
                cuda_writer.validate_cuda_layout(replace(b, slot_mapping=mapping))

    def test_invalid_last_slot_layout_dtype_overlap_never_partially_write(self):
        a = example()
        kp, vp = a.key_pool_view, a.value_pool_view
        bad = [replace(a, key_pool_view=kp.transpose(1, 2)), replace(a, value_pool_view=kp),
               replace(a, key=kp[0, :, :2].transpose(0, 1)),
               replace(a, value=a.value.half(), value_pool_view=vp.half()),
               replace(a, value=torch.empty_like(a.value, device="meta")),
               replace(a, head_dim=7), replace(a, num_kv_heads=16.5)]
        for pages, offsets in (((2, 2), (7, 7)), ((1, -1), (1, 0)), ((0, 4), (0, 0)),
                               ((1, 2), (1, -1)), ((1, 2), (2, 16))):
            bad.append(replace(a, slot_mapping=SlotMapping(torch.tensor(pages), torch.tensor(offsets))))
        for n, request in enumerate(bad):
            with self.subTest(n=n), self.assertRaises(ValueError):
                TorchPagedKVKernelBackend().append_kv(request)
            self.assertTrue((kp == -1).all() and (vp == -2).all())

    def test_integer_product_and_budget_reject_before_allocation(self):
        with self.assertRaisesRegex(ValueError, "address range"):
            validate_pool_extent(2**31, 65535, 2048, 256, 2)
        with mock.patch("layer_streaming.kv.runtime.GPUKVStore", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "coordinate"):
                runtime(pages=2**31 + 1)
        with runtime(pages=1) as r:
            row = r.create_request(16)
            x = payload(17)
            with self.assertRaises(KVCapacityError):
                r.append((row,), 0, x, x, (17,))
            self.assertEqual(r.page_pool.allocated_pages, 0)

    def test_short_store_rejects_crossing_without_mutating_first_slot(self):
        store = GPUKVStore(1, 1, 2, 16, 8, device="cpu")
        with PagedKVRuntime(1, 4, 2, 8, 2, 16, device="cpu", store=store, allow_reference=True) as r:
            row = r.create_request(32)
            x = payload(15)
            r.append((row,), 0, x, -x, (15,))
            before = tuple(t.view(torch.int16).clone() for t in (store.keys, store.values))
            with mock.patch.object(r.kv_kernel_backend, "append_kv", side_effect=AssertionError):
                with self.assertRaisesRegex(KVLifecycleError, "outside physical"):
                    r.append((row,), 0, x[:2], -x[:2], (2,))
            self.assertEqual((row.sequence_length, r.page_pool.allocated_pages), (15, 1))
            for snapshot, pool in zip(before, (store.keys, store.values)):
                self.assertTrue(torch.equal(snapshot, pool.view(torch.int16)))

    def test_copy_validates_group_before_delegating(self):
        w = TorchPagedKVKernelBackend()
        self.assertIs(type(w).copy_pages, paged_attention.GenericCUDAPagedKVKernelBackend.copy_pages)
        self.assertIs(type(w).copy_pages, cuda_writer.NativeCUDAKVWriter.copy_pages)
        store = SimpleNamespace(page_count=4, page_size=16, copy_page=mock.Mock())
        for targets, valid in (((2, 4), (1, 1)), ((2, 3), (1, 17)), ((2, 2), (1, 2)),
                               ((2, 1), (1, 1)), ((2, 3), (1,))):
            with self.assertRaises(ValueError):
                w.copy_pages(store, (0, 1), targets, valid)
        store.copy_page.assert_not_called()


class Binding(TestCase):
    def test_native_loader_is_append_only_and_generic_source_is_frozen(self):
        self.assertEqual(sha256(PAGED_ATTENTION_CUDA_SOURCE.encode()).hexdigest(),
                         "28b0d95399cf57283025801020497ed709ed449fbc58ae854184fd3bbeb72fd1")
        with mock.patch.object(paged_attention, "CUDAKernelModule", side_effect=AssertionError):
            p = plan()
            reg = p.registry()
            p.verify_registry(reg, varlen.NAME, varlen.PREFILL)
            w = reg.get(varlen.NAME).kv_kernel_backend
            loader = mock.Mock()
            owner = (201, 0, 5)
            with mock.patch.object(module_cache, "context_identity", return_value=owner):
                self.assertIs(w._resolve_module("sm89", loader), w._resolve_module("sm89", loader))
                w.close_current_modules("cuda:0")
            loader.assert_called_once()
            source, sm, symbols, bound = loader.call_args.args
            self.assertEqual((sm, symbols, bound), ("sm89", ("append_kv_u16",), owner))
            self.assertEqual(source.count("__global__"), 1)
            self.assertNotIn("paged_attention", source)
            self.assertIn(cuda_writer.APPEND_CUDA_SOURCE.split("\n\n", 1)[1], PAGED_ATTENTION_CUDA_SOURCE)
            info = cuda_writer.writer_identity(sm)
            self.assertEqual(info["source_sha256"], sha256(source.encode()).hexdigest())
            self.assertNotEqual(info["options_sha256"], cuda_writer.writer_identity("sm80")["options_sha256"])
            self.assertEqual(w.name, "native_cuda_kv")
            self.assertNotEqual(TorchPagedKVKernelBackend.name, w.name)
            self.assertNotEqual(w.name, paged_attention.GenericCUDAPagedKVKernelBackend.name)
            for dim in range(1, 257):
                self.assertEqual(w._threads(dim), paged_attention.GenericCUDAPagedKVKernelBackend._threads(dim))

    def test_spoofed_writer_abi_ordinal_architecture_and_instance(self):
        p = plan()
        reg = p.registry()
        bundle = reg.get(varlen.NAME)
        w = bundle.kv_kernel_backend
        for attr, bad in (("abi", "same-name-wrong-abi"), ("device_index", 1),
                          ("architecture", "sm80"), ("append_kv", lambda req: None)):
            with mock.patch.object(w, attr, bad), self.assertRaisesRegex(ValueError, "writer"):
                p.verify_registry(reg, varlen.NAME, varlen.PREFILL)
        object.__setattr__(bundle, "kv_kernel_backend", cuda_writer.NativeCUDAKVWriter(0, "sm89"))
        with self.assertRaisesRegex(ValueError, "writer"):
            p.verify_registry(reg, varlen.NAME, varlen.PREFILL)
        object.__setattr__(bundle, "kv_kernel_backend", w)
        p.verify_registry(reg, varlen.NAME, varlen.PREFILL)

    def test_cache_owner_lifetime_close_retry_and_independent_instances(self):
        left, right = (cuda_writer.NativeCUDAKVWriter(0, "sm89") for _ in range(2))
        loader = mock.Mock(side_effect=[mock.Mock(), mock.Mock()])
        left.close_current_modules("cuda:0")  # Cold close must not consult a driver.
        with self.assertRaises(KVProviderError):
            left.close_current_modules("cuda:1")
        with self.assertRaises(KVProviderError):
            left._resolve_module("sm80", loader)
        loader.assert_not_called()
        with mock.patch.object(module_cache, "context_identity", return_value=(10, 0, 5)) as context:
            a, b = (w._resolve_module("sm89", loader) for w in (left, right))
            self.assertIsNot(a, b)
            context.return_value = (10, 0, 6)
            with self.assertRaises(module_cache.NVRTCError):
                left._resolve_module("sm89", loader)
            with self.assertRaises(module_cache.NVRTCError):
                left.close_current_modules("cuda:0")
            a.close.assert_not_called()
            context.return_value = (10, 0, 5)
            a.close.side_effect = [RuntimeError("unproven"), None]
            with self.assertRaisesRegex(RuntimeError, "unproven"):
                left.close_current_modules("cuda:0")
            left.close_current_modules("cuda:0")
            self.assertEqual(a.close.call_count, 2)
            b.close.assert_not_called()
            right.close_current_modules("cuda:0")
            b.close.assert_called_once()


class Lifetime(TestCase):
    def test_shared_tail_append_and_rollback_copy_exact_prefix_all_layers(self):
        with runtime(layers=2) as r:
            r.store.keys.fill_(-81)
            r.store.values.fill_(-82)
            parent, unrelated = r.create_request(32), r.create_request(32)
            for layer in range(2):
                x = payload(8, offset=300 * layer)
                r.append((parent, unrelated), layer, x, -x, (5, 3))
            pools = (r.store.keys, r.store.values)
            originals = tuple(t.clone() for t in pools)
            source = parent.block_table.handles[0]
            with mock.patch.object(r.store, "copy_page", wraps=r.store.copy_page) as copy:
                branch = r.fork(parent)
                self.assertEqual(r.page_pool.descriptor(source).ref_count, 2)
                for layer in range(2):
                    x = payload(2, offset=900 + 50 * layer)
                    r.append((branch,), layer, x, -x, (2,))
                target = branch.block_table.handles[0]
                self.assertNotEqual(source, target)
                copy.assert_called_once_with(source.page_id, target.page_id, 5)
                rollback = r.fork(parent)
                r.rollback(rollback, 3)
                short = rollback.block_table.handles[0]
                self.assertEqual(copy.call_args, mock.call(source.page_id, short.page_id, 3))
                self.assertEqual(copy.call_count, 2)
                self.assertEqual(r.page_pool.descriptor(source).ref_count, 1)
                for pool, original in zip(pools, originals):
                    self.assertTrue(torch.equal(pool[:, :2], original[:, :2]))
                    for slot, copied, end in ((target.page_id, 5, 7), (short.page_id, 3, 3)):
                        self.assertTrue(torch.equal(pool[:, slot, :, :copied],
                                                    original[:, source.page_id, :, :copied]))
                        self.assertTrue(torch.equal(pool[:, slot, :, end:], original[:, slot, :, end:]))
            for row in (branch, rollback, unrelated, parent):
                r.release(row)
            self.assertEqual((len(r.request_table), r.page_pool.allocated_pages), (0, 0))
            self.assertTrue(r.page_pool.validate_invariants())

    def test_mutated_inference_metadata_rejected_before_next_layer(self):
        for change in ("offset", "page", "generation", "version", "substitute"):
            with self.subTest(change=change), runtime(layers=2) as r, torch.inference_mode():
                r.store.keys.fill_(-1)
                st = r.create_request(32)
                x = payload(2)
                mapping, = r.append((st,), 0, x, -x, (2,))
                if change == "offset":
                    mapping.offsets[1] = 0
                elif change == "page":
                    mapping.page_ids[0] += 1
                elif change == "generation":
                    st._generation = object()
                elif change == "version":
                    st.version += 1
                else:
                    with torch.inference_mode(False):
                        st.pending_append.slot_page_ids = mapping.page_ids.clone()
                with mock.patch.object(r.kv_kernel_backend, "append_kv", side_effect=AssertionError):
                    with self.assertRaisesRegex(KVLifecycleError, "stale"):
                        r.append((st,), 1, x, -x, (2,))
                self.assertTrue((r.store.keys[1] == -1).all())
                self.assertEqual((st.sequence_length, st.pending_append), (0, None))
                self.assertEqual(r.page_pool.allocated_pages, 0)

    def test_expired_payload_after_same_length_rollback_and_page_reuse(self):
        with runtime() as r:
            st = r.create_request(32, request_id=31)
            writer = r.kv_kernel_backend
            x = payload(17)
            saved = []
            def capture(request):
                saved.append(copy_context())
                TorchPagedKVKernelBackend.append_kv(writer, request)
            with mock.patch.object(writer, "append_kv", side_effect=capture) as append:
                r.append((st,), 0, x, -x, (17,))
                expired = append.call_args.args[0]
            old = st.block_table.handles[1]
            r.rollback(st, 16)
            r.append((st,), 0, -x[:1], x[:1], (1,))
            new = st.block_table.handles[1]
            self.assertEqual(old.page_id, new.page_id)
            self.assertNotEqual(old.generation, new.generation)
            with self.assertRaises(KVLifecycleError):
                r.page_pool.descriptor(old)
            expected = r.store.keys.view(torch.int16).clone()
            with self.assertRaisesRegex(KVLifecycleError, "expired"):
                writer.append_kv(expired)
            with self.assertRaises(KVLifecycleError):
                saved[0].run(writer.append_kv, expired)
            self.assertTrue(torch.equal(expected, r.store.keys.view(torch.int16)))
            r.release(st)
            replacement = r.create_request(32, request_id=31)
            with self.assertRaises(KVLifecycleError):
                r.append((st,), 0, x, -x, (17,))
            r.append((replacement,), 0, x, -x, (17,))
            self.assertEqual(replacement.sequence_length, 17)

    def test_layer_pool_and_payload_substitution_never_write(self):
        with runtime(layers=2) as r:
            row = r.create_request(32)
            x = payload(2)
            r.store.keys.fill_(-3)
            r.store.values.fill_(-4)
            with self.assertRaises(IndexError):
                r.append((row,), 2, x, -x, (2,))
            with self.assertRaises(ValueError):
                r.append((row,), 0.5, x, -x, (2,))
            with self.assertRaises(ValueError):
                r.append((row, row), 0, x, -x, (1, 1))
            narrowed = tuple(t[:1] for t in r.store.layer_view(0))
            for pair in (r.store.layer_view(0)[::-1], r.store.layer_view(1), narrowed):
                with mock.patch.object(r.store, "layer_view", return_value=pair):
                    with self.assertRaisesRegex(KVLifecycleError, "views changed"):
                        r.append((row,), 0, x, -x, (2,))
            writer = r.kv_kernel_backend
            append = writer.append_kv
            for change in ("key", "slot", "pool"):
                def alter(req):
                    if change == "slot":
                        req.slot_mapping.offsets[1] = 0
                    elif change == "key":
                        req = replace(req, key=req.value, value=req.key)
                    else:
                        req = replace(req, key_pool_view=req.value_pool_view, value_pool_view=req.key_pool_view)
                    append(req)
                with mock.patch.object(writer, "append_kv", side_effect=alter):
                    with self.assertRaisesRegex(KVLifecycleError, "substituted"):
                        r.append((row,), 0, x, -x, (2,))
            self.assertTrue((r.store.keys == -3).all() and (r.store.values == -4).all())
            self.assertEqual(r.page_pool.allocated_pages, 0)

    def test_cancel_and_retry_failed_observation_then_invalidate_postcommit(self):
        with runtime(layers=2) as r:
            row, other = r.create_request(32), r.create_request(32)
            x = payload(3)
            r.append((row,), 0, x, -x, (3,))
            r.abort_append(row)
            self.assertEqual(r.page_pool.allocated_pages, 0)
            observer = mock.Mock(side_effect=RuntimeError("observer failed"))
            r._append_observer = observer
            with self.assertRaisesRegex(RuntimeError, "observer failed"):
                r.append((row,), 0, x, -x, (3,))
            layer, writer, requests, lengths, fence = observer.call_args.args
            self.assertIs(writer, r.kv_kernel_backend)
            self.assertEqual((layer, requests, lengths, fence.status), (0, (row,), (3,), "completed"))
            self.assertEqual((row.sequence_length, row.pending_append), (0, None))
            del r._append_observer
            for layer in (0, 1):
                r.append((row,), layer, x, -x, (3,))
            self.assertEqual(row.sequence_length, 3)
            r.append((row,), 0, x, -x, (3,))
            with mock.patch.object(r.selection, "commit_append", create=True,
                                   side_effect=RuntimeError("publication failed")):
                with self.assertRaisesRegex(RuntimeError, "publication failed"):
                    r.append((row,), 1, x, -x, (3,))
            self.assertFalse(r.request_table.owns(row))
            self.assertEqual(r.page_pool.allocated_pages, 0)
            for layer in (0, 1):
                r.append((other,), layer, x, -x, (3,))
            r.release(other)
            self.assertEqual((len(r.request_table), r.page_pool.allocated_pages), (0, 0))

    def test_unrecorded_append_pins_survive_failure_and_retry_on_original_stream(self):
        with runtime() as r:
            row = r.create_request(16)
            o, stream = r.ownership, object()
            tx = o.begin_append(row, 2)
            # Simulate an event-record error without any CUDA object.
            with mock.patch.object(o, "device", SimpleNamespace(type="cuda")), \
                    mock.patch.object(torch.cuda, "current_stream", return_value=stream), \
                    mock.patch.object(o, "append_events", [mock.Mock()]) as events, \
                    mock.patch.object(o, "_wait_stream", side_effect=RuntimeError("unproven")) as wait:
                handles = o.begin_append_kernel(0, (row,), (tx,))
                events[0].record.side_effect = RuntimeError("record failed")
                with self.assertRaisesRegex(RuntimeError, "record failed"):
                    o.record_append_kernel(0, handles, stream)
                with self.assertRaisesRegex(RuntimeError, "unproven"):
                    o.abort_append_kernel(0, handles, stream)
                with self.assertRaisesRegex(RuntimeError, "unproven"):
                    r.abort_append(row)
                self.assertEqual(r.page_pool.descriptor(handles[0]).pin_count, 1)
                self.assertEqual(row.block_table.handles, list(handles))
                wait.side_effect = None
                r.abort_append(row)
                self.assertIs(wait.call_args.args[0], stream)
                self.assertFalse(o._unfenced_appends)
            self.assertEqual(r.page_pool.allocated_pages, 0)
            self.assertTrue(r.page_pool.validate_invariants())

    def test_partial_copy_failure_cannot_recycle_target_without_completion(self):
        with runtime() as r:
            parent = r.create_request(16)
            x = payload(3)
            r.append((parent,), 0, x, -x, (3,))
            child = r.fork(parent)
            source = parent.block_table.handles[0]
            o, stream = r.ownership, object()
            with mock.patch.object(o, "device", SimpleNamespace(type="cuda")), \
                    mock.patch.object(torch.cuda, "current_stream", return_value=stream), \
                    mock.patch.object(o, "_wait_stream", side_effect=RuntimeError("unproven")) as wait, \
                    mock.patch.object(r.store, "copy_page", side_effect=RuntimeError("copy failed")):
                with self.assertRaisesRegex(RuntimeError, "copy failed"):
                    r.rollback(child, 2)
                self.assertEqual(r.page_pool.allocated_pages, 2)
                self.assertEqual(r.page_pool.descriptor(source).pin_count, 1)
                self.assertEqual(child.block_table.handles, [source])
                wait.side_effect = None
                o.quiesce()
                self.assertIs(wait.call_args.args[0], stream)
            self.assertFalse(o._unfenced_copies)
            self.assertEqual(r.page_pool.allocated_pages, 1)
            self.assertEqual(r.page_pool.descriptor(source).pin_count, 0)
            r.rollback(child, 2)
            self.assertEqual((child.sequence_length, parent.sequence_length), (2, 3))
            self.assertTrue(r.page_pool.validate_invariants())

    def test_failed_last_consumer_quarantines_until_proven_drain(self):
        with runtime() as r:
            row = r.create_request(16)
            x = payload(2)
            r.append((row,), 0, x, -x, (2,))
            handle, = row.block_table.handles
            o, stream = r.ownership, object()
            with mock.patch.object(o, "device", SimpleNamespace(type="cuda")), \
                    mock.patch.object(torch.cuda, "current_stream", return_value=stream), \
                    mock.patch.object(o, "_wait_stream", side_effect=RuntimeError("consumer")) as wait:
                o.begin_attention_kernel(0, (handle,))
                with mock.patch.object(torch.cuda, "current_stream", return_value=object()):
                    with self.assertRaisesRegex(KVLifecycleError, "stream changed"):
                        o.record_attention_kernel(0, (handle,))
                with self.assertRaisesRegex(RuntimeError, "consumer"):
                    r.release(row)
                self.assertEqual(r.page_pool.descriptor(handle).pin_count, 1)
                wait.side_effect = None
                r.release(row)
                self.assertIs(wait.call_args.args[0], stream)
            self.assertEqual((len(r.request_table), r.page_pool.allocated_pages), (0, 0))
            self.assertFalse(any(o.attention_pins + o.append_pins))

    def test_partial_cow_survives_parent_release_before_abort_or_commit(self):
        for abort in (True, False):
            with self.subTest(abort=abort), runtime(layers=2, pages=3) as r:
                parent = r.create_request(32)
                x = payload(3)
                for layer in range(2):
                    r.append((parent,), layer, x, -x, (3,))
                child = r.fork(parent)
                original = parent.block_table.handles[0]
                r.append((child,), 0, -x, x, (3,))
                r.release(parent)
                self.assertEqual(r.page_pool.descriptor(original).ref_count, 1)
                newcomer = r.create_request(16)
                for layer in range(2):
                    r.append((newcomer,), layer, x + 88, x + 99, (3,))
                if abort:
                    r.abort_append(child)
                    self.assertEqual(child.block_table.handles, [original])
                else:
                    r.append((child,), 1, -x, x, (3,))
                page = child.block_table.handles[0].page_id
                self.assertEqual(child.sequence_length, 3 if abort else 6)
                for layer in range(2):
                    self.assertTrue(torch.equal(r.store.keys[layer, page, :, :3], x.transpose(0, 1)))
                self.assertTrue(r.page_pool.validate_invariants())
                r.release(child)
                r.release(newcomer)
                self.assertEqual((len(r.request_table), r.page_pool.allocated_pages), (0, 0))

    def test_unversioned_public_alias_cannot_redirect_pending_writer(self):
        for alias in ("numpy", "data", "offset"):
            with self.subTest(alias=alias), runtime(layers=2) as r:
                a, b = r.create_request(16), r.create_request(16)
                x = payload(2)
                first, second = r.append((a, b), 0, x, x, (1, 1))
                tx = a.pending_append
                self.assertNotEqual(tx._write_pages.data_ptr(), first.page_ids.data_ptr())
                self.assertNotEqual(tx._write_offsets.data_ptr(), first.offsets.data_ptr())
                r.store.keys[1].fill_(-30)
                if alias == "numpy":
                    first.page_ids.numpy()[0] = int(second.page_ids[0])
                elif alias == "data":
                    tx.slot_page_ids.data[0] = second.page_ids[0]
                else:
                    tx.slot_offsets.data[0] = 11
                with self.assertRaisesRegex(KVLifecycleError, "alias"):
                    r.append((a,), 1, x[:1] + 100, x[:1], (1,))
                self.assertTrue((r.store.keys[1] == -30).all())
                self.assertIsNone(a.pending_append)
                r.append((b,), 1, x[1:], x[1:], (1,))
                self.assertEqual(b.sequence_length, 1)
