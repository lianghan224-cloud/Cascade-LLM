"""Public request/cache behavior previously guarded only by legacy KV tests.

These tests use an on-CPU page store and explicit reference attention, never a GPU.
"""
import math
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from layer_streaming import KVLifecycleError, KVCapacityErrorV1, KVPolicy, PagedKVRuntime
from layer_streaming.kv.api import RequestKVCacheV1


class KVRetirementContractTest(unittest.TestCase):
    def runtime(self, layers=1, pages=4):
        rt = PagedKVRuntime(
            layer_count=layers, num_query_heads=4, num_kv_heads=2, head_dim=8,
            page_count=pages, page_size=16, dtype=torch.bfloat16, device="cpu",
            policy=KVPolicy(page_size=16, dtype="bf16", attention_backend="reference_paged_exact"),
            allow_reference=True,
        )
        self.addCleanup(rt.close)
        return rt

    @staticmethod
    def data(n, v=1):
        return torch.full((n, 2, 8), float(v), dtype=torch.bfloat16)

    def append(self, rt, state, values):
        for layer in range(rt.layer_count):
            rt.append((state,), layer, values, values + 10, (len(values),))

    def test_arena_pointers_stable_across_append_and_page_boundary(self):
        rt = self.runtime(layers=2)
        req = rt.create_request(32)
        arena = (rt.store.keys.data_ptr(), rt.store.values.data_ptr())
        self.append(rt, req, self.data(16))
        self.append(rt, req, self.data(1, 5))
        self.assertEqual(arena, (rt.store.keys.data_ptr(), rt.store.values.data_ptr()))
        self.assertEqual(req.sequence_length, 17)
        first, tail = req.block_table.physical_page_ids()
        for i in range(2):
            for t, expected in zip(rt.store.layer_view(i), (1, 11)):
                self.assertEqual(t[first, 0, 0, 0].item(), expected)
                self.assertEqual(t[tail, 0, 0, 0].item(), expected + 4)

    def test_clear_reappend_reuses_pages_but_rejects_old_generation(self):
        rt = self.runtime()
        state = rt.create_request(32)
        cache = RequestKVCacheV1(rt, state)
        self.append(rt, state, self.data(17))
        old = tuple(state.block_table.handles)
        cache.clear()
        self.assertEqual(state.sequence_length, 0)
        self.assertEqual(rt.page_pool.free_pages, 4)
        self.append(rt, state, self.data(17, 3))
        self.assertEqual(tuple(h.page_id for h in old), state.block_table.physical_page_ids())
        for prev, cur in zip(old, state.block_table.handles):
            self.assertNotEqual(prev.generation, cur.generation)
            with self.assertRaises(KVLifecycleError):
                rt.page_pool.descriptor(prev)
        cache.close()
        self.assertEqual(len(rt.request_table), 0)

    def test_duplicate_layer_transaction_rejected_and_request_recovers(self):
        rt = self.runtime(layers=2)
        state = rt.create_request(16)
        d = self.data(1)
        rt.append((state,), 1, d, d, (1,))
        self.assertEqual(state.sequence_length, 0)
        with self.assertRaisesRegex(KVLifecycleError, "twice"):
            rt.append((state,), 1, d, d, (1,))
        self.assertEqual(state.sequence_length, 0)
        # Whether a duplicate retains or aborts its pending transaction is not
        # a contract: reset it explicitly and prove subsequent legitimate work.
        rt.reset(state)
        self.append(rt, state, self.data(16))
        with self.assertRaises(KVCapacityErrorV1):
            rt.append((state,), 0, d, d, (1,))
        self.assertEqual(state.sequence_length, 16)
        self.assertIsNone(state.pending_append)
        with self.assertRaises(KVCapacityErrorV1):
            rt.create_request(65)

    def test_fork_parent_child_divergent_write_preserves_sealed_prefix_and_payload(self):
        rt = self.runtime(pages=5)
        parent = rt.create_request(32)
        self.append(rt, parent, self.data(17))
        child = rt.fork(parent)
        initial = tuple(parent.block_table.handles)
        self.assertEqual(initial, tuple(child.block_table.handles))
        self.append(rt, parent, self.data(1, 3))
        self.append(rt, child, self.data(1, 7))
        pg, pt = parent.block_table.physical_page_ids()
        cg, ct = child.block_table.physical_page_ids()
        self.assertEqual(pg, cg)
        self.assertNotEqual(pt, ct)
        keys, vals = rt.store.layer_view(0)
        for arr, bias in [(keys,0), (vals,10)]:
            self.assertEqual(arr[pt,0,:2,0].tolist(), [1+bias,3+bias])
            self.assertEqual(arr[ct,0,:2,0].tolist(), [1+bias,7+bias])
        self.assertEqual(rt.page_pool.descriptor(initial[0]).ref_count,2)
        rt.release(child)
        self.assertEqual(rt.page_pool.descriptor(initial[0]).ref_count,1)
        rt.release(parent)
        self.assertEqual(rt.page_pool.allocated_pages, 0)

    def test_gqa_prefill_and_terminal_decode_independent_sdpa(self):
        rt = self.runtime()
        state = rt.create_request(32)
        # Dyadic fixture: distinguish two groups exactly (no tolerance relaxation).
        k = self.data(4,0)
        v = self.data(4,0)
        v[:,0,:] = torch.tensor([1,3,5,7],dtype=v.dtype)[:,None]
        v[:,1,:] = torch.tensor([10,14,18,22],dtype=v.dtype)[:,None]
        q = torch.ones((4,4,8),dtype=v.dtype)
        for start, end, phase in [(0,3,"prefill"),(3,4,"decode")]:
            n = end-start
            rt.append((state,),0,k[start:end],v[start:end],(n,))
            got = rt.attend((state,),0,q[start:end],(n,),phase=phase).output
            as_hnd = lambda t: t.transpose(0,1).unsqueeze(0).float()
            want = F.scaled_dot_product_attention(
                as_hnd(q[start:end]),as_hnd(k[:end]).repeat_interleave(2,dim=1),
                as_hnd(v[:end]).repeat_interleave(2,dim=1),dropout_p=0.,is_causal=(start==0),
            ).squeeze(0).transpose(0,1)
            torch.testing.assert_close(got.float(),want,atol=0,rtol=0)

    def test_gqa_nonuniform_prefill_and_decode_match_fp64_and_reject_wrong_k_group(self):
        rt = self.runtime()
        positions, dim = 18, 8

        def fixture(heads, factor, offset, divisor):
            token = torch.arange(positions)[:, None, None]
            head = torch.arange(heads)[None, :, None]
            lane = torch.arange(dim)[None, None, :]
            # Half-offset dyadics: signed, nonzero and not repeated across heads.
            return ((((token * factor + head * offset + lane * 7) % 23) - 11.5)
                    / divisor).to(torch.bfloat16)

        q, k, v = (fixture(4, 11, 5, 8), fixture(2, 5, 13, 8), fixture(2, 3, 17, 4))
        q64, k64, v64 = q.double(), k.double(), v.double()

        def oracle(start, end, *, key_group=(0, 0, 1, 1), value_group=(0, 0, 1, 1),
                   causal=True):
            # Independent dense FP64 oracle: explicit group and absolute
            # position indexing, no runtime page mapping or SDPA reuse.
            rows = []
            for pos in range(start, end):
                heads = []
                visible = pos + 1 if causal else end
                for head in range(4):
                    keys = k64[:visible, key_group[head]]
                    vals = v64[:visible, value_group[head]]
                    logits = (keys @ q64[pos, head]) / dim ** 0.5
                    # BLAS GEMV can leave a nonzero residual even when pairs
                    # cancel exactly. Sum the FP64 products independently so
                    # changing CPU dispatch cannot turn exact zero into a
                    # nonzero BF16 value. Keep the comparison exact.
                    products = logits.softmax(dim=0)[:, None] * vals
                    heads.append(torch.tensor(
                        [math.fsum(column) for column in products.T.tolist()],
                        dtype=torch.float64,
                    ))
                rows.append(torch.stack(heads))
            return torch.stack(rows).to(q.dtype)

        def run(keys):
            request = rt.create_request(32)
            try:
                results = []
                for start, end, phase in ((0, 16, "prefill"), (16, 17, "decode"),
                                          (17, 18, "decode")):
                    n = end - start
                    rt.append((request,), 0, keys[start:end], v[start:end], (n,))
                    self.assertEqual(request.sequence_length, end)
                    self.assertEqual(len(request.block_table.physical_page_ids()),
                                     1 if end <= 16 else 2)
                    results.append(rt.attend((request,), 0, q[start:end], (n,),
                                             phase=phase).output)
                return results
            finally:
                rt.release(request)

        phases = ((0, 16), (16, 17), (17, 18))
        for (start, end), got, bad in zip(phases, run(k), run(k.flip(1))):
            with self.subTest(start=start, end=end):
                want = oracle(start, end)
                wrong_k = oracle(start, end, key_group=(1, 1, 0, 0))
                wrong_v = oracle(start, end, value_group=(1, 1, 0, 0))
                torch.testing.assert_close(got, want, atol=0, rtol=0)
                # Same production reference path, with only the K head
                # assignment swapped in the fixture. Keep V untouched.
                if start == 0:
                    # At position 3 the swapped K scores are symmetric and
                    # the four V terms antisymmetric, so this lane must be zero.
                    dots = k64[:4, 1] @ q64[3, 0]
                    self.assertTrue(torch.equal(dots, dots.flip(0)))
                    self.assertTrue(torch.equal(v64[:4, 0, 1], -v64[:4, 0, 1].flip(0)))
                    self.assertEqual(wrong_k[3, 0, 1].item(), 0.0)
                torch.testing.assert_close(bad, wrong_k, atol=0, rtol=0)
                self.assertGreater((bad.float() - want.float()).abs().max().item(), 0.125)
                self.assertGreater((got.float() - wrong_v.float()).abs().max().item(), 0.125)
                if start == 0:
                    unmasked = oracle(start, end, causal=False)
                    self.assertGreater((got.float() - unmasked.float()).abs().max().item(), 0.125)

    def test_pinned_reset_preserves_both_pages_and_committed_payload(self):
        rt = self.runtime()
        state = rt.create_request(32)
        self.append(rt, state, self.data(17))
        before = tuple(state.block_table.handles)
        rt.page_pool.pin(before[0])
        try:
            with self.assertRaises(KVLifecycleError):
                rt.reset(state)
            self.assertEqual(tuple(state.block_table.handles), before)
            self.assertEqual(state.sequence_length,17)
            self.assertEqual(rt.page_pool.allocated_pages,2)
            self.assertTrue(all(rt.page_pool.descriptor(h).ref_count==1 for h in before))
            self.assertEqual(rt.store.layer_view(0)[0][before[1].page_id,0,0,0].item(),1)
        finally:
            rt.page_pool.unpin(before[0])
        rt.reset(state)
        self.assertEqual(rt.page_pool.allocated_pages,0)

    def test_hundred_fresh_request_cycles_return_all_resources(self):
        rt = self.runtime()
        for i in range(100):
            state = rt.create_request(32,request_id=i+1)
            self.append(rt,state,self.data(17))
            rt.release(state)
            self.assertEqual((len(rt.request_table),rt.page_pool.allocated_pages,rt.page_pool.free_pages),
                             (0,0,4))
            self.assertTrue(rt.page_pool.validate_invariants())
        rt.close()
        rt.close()

    def test_empty_bad_layer_and_bad_group_rejected_before_backend(self):
        rt = self.runtime()
        state = rt.create_request(32)
        cache = RequestKVCacheV1(rt,state)
        q = torch.ones((1,4,1,8),dtype=torch.bfloat16)
        def rejected(layer,groups):
            with patch.object(rt.dispatcher, "execute", side_effect=AssertionError("backend called")) as h, \
                 patch.object(rt.dispatcher, "execute_device", side_effect=AssertionError("device called")) as d:
                with self.assertRaises((ValueError, IndexError, KVLifecycleError)):
                    cache.attend(layer,q,kv_groups=groups)
                h.assert_not_called()
                d.assert_not_called()
        rejected(0,2)
        self.append(rt,state,self.data(3))
        rejected(1,2)
        rejected(0,3)
