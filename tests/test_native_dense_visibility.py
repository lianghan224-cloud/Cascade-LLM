"""CPU SDPA and pack against independently constructed terminal histories."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.attention.paged import native_varlen_research as native
from layer_streaming.attention.paged.native_varlen_pack import (
    pack_torch_operands, prepare_lookup_torch, workspace_requirement,
)
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from layer_streaming.kv.api import FixedBatchKVCache, RequestKVCacheV1
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from tests.test_native_ragged_prefill_scope import shape
from tests.test_native_varlen_research import plan, request


class Visibility(TestCase):
    def test_swapped_owner_or_stale_tails_rejected_before_gather(self):
        r = shape((17, 17), (2, 1))
        leaf = GatherSDPAPrefillBackend()
        b = r.batch_view
        swap = replace(r.selected_pages, flat_page_ids=b.flat_block_table.roll(2))
        for bad in (replace(r, selected_pages=swap),
                    replace(r, batch_view=replace(b, tail_valid_tokens=b.tail_valid_tokens+1)),
                    replace(r, batch_view=replace(b, request_ids=(7, 7))),
                    replace(r, batch_view=replace(b, flat_block_table=b.flat_block_table.roll(2)))):
            with self.subTest(), self.assertRaises(KVUnsupportedError):
                leaf.prepare_budgeted_ragged_prefill(bad, 4 << 20)
        stale = shape((17, 17), (2, 1))
        stale.batch_view.query_lengths.copy_(torch.tensor([1, 2]))
        with self.assertRaises(KVUnsupportedError):
            leaf.prepare_budgeted_ragged_prefill(stale, 4 << 20)

    def test_phase_is_required_before_ambiguous_q1_decode(self):
        p = plan(max_prefill_tokens=8, max_prefill_batch_tokens=16)
        d = PagedAttentionDispatcher(p.registry(), native.NAME, prefill_provider_name=native.PREFILL)
        with patch.object(native.NativeVarlenResearchPlan, "check_ordinal",
                          side_effect=AssertionError("entered device checks without scheduler intent")):
            with self.assertRaisesRegex(KVUnsupportedError, "phase"):
                d.execute(request((3,)))
        self.assertFalse(d._engine_invoked)
        # Legacy adapters cannot manufacture a phase from the same ambiguous shape.
        rt = SimpleNamespace(dispatcher=d, num_kv_heads=2, head_dim=16, append=Mock(return_value=(None,)))
        state = SimpleNamespace(request_id=7, sequence_length=2, pending_append=None)
        x = torch.zeros(1, 2, 1, 16, dtype=torch.bfloat16)
        for cache in (RequestKVCacheV1(rt, state), FixedBatchKVCache(rt, [state]),
                      RaggedBatchKVCache.legacy(rt, [state]).set_work_item((1,))):
            with self.subTest(cache=type(cache).__name__), self.assertRaisesRegex(KVUnsupportedError, "phase"):
                cache.append_only(0, x, x)
        rt.append.assert_not_called()

    def test_absolute_mask_full_causality_future_v_and_suffix(self):
        leaf = GatherSDPAPrefillBackend()
        for size in (1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            with self.subTest(size=size):
                r = shape((size,), (size,))
                r.query.zero_()
                for logical, page in enumerate(r.flat_block_table.tolist()):
                    lo = logical*16
                    n = min(16, size-lo)
                    r.value_pool_view[page, :, :n, :] = torch.arange(lo+1, lo+n+1).view(1, n, 1)
                apply = leaf.prepare_budgeted_ragged_prefill(r, 8 << 20)
                out = apply().output
                means = torch.arange(1, size+1).view(-1, 1, 1).float().add(1).div(2)
                self.assertTrue(torch.equal(out, means.expand_as(out)))
                r.value_pool_view[int(r.flat_block_table[-1]), :, (size-1)%16, :] = -1024
                changed = apply().output
                self.assertTrue(torch.equal(out[:-1], changed[:-1]))
                self.assertFalse(torch.equal(out[-1], changed[-1]))
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            for s, q in ((5, 2), (64, 64), (128, 64), (129, 1)):
                r = shape((s,), (q,))
                leaf.prepare_budgeted_ragged_prefill(r, 8 << 20)()
                call = sdpa.call_args.kwargs
                self.assertEqual(call["is_causal"], s == q)
                self.assertEqual(call["dropout_p"], 0.)
                if q in (1, s):
                    self.assertIsNone(call["attn_mask"])
                else:
                    self.assertEqual(call["attn_mask"][0, 0].tolist(),
                                     [[j <= s-q+i for j in range(s)] for i in range(q)])

    def test_pack_q1_reads_all_keys_with_exact_group_mapping(self):
        for k in (1, 2, 4):
            geom = (4, k, 8)
            r = request((3, 3), geom)
            r.query.zero_()
            expected = []
            for owner, page in enumerate(r.flat_block_table.tolist()):
                for head in range(k):
                    bias = 20*owner + 10*head
                    r.value_pool_view[page, head, :3] = torch.tensor([1, 4, 10]).view(-1, 1) + bias
                expected.append([5+20*owner+10*(h*k//4) for h in range(4)])
            table = prepare_lookup_torch(r, expected_device="cpu", host_abi_type=PagedAttentionInput,
                rows=2, max_visible=3, geometry=geom, page_size=16, workspace_bytes=2 << 20)
            (q, key, val, cq, ck, mq, mk), _ = pack_torch_operands(r, table)
            self.assertEqual((cq.dtype, ck.dtype), (torch.int32, torch.int32))
            self.assertEqual((cq.tolist(), ck.tolist(), mq, mk), ([0, 1, 2], [0, 3, 6], 1, 3))
            for i, heads in enumerate(expected):
                sl = slice(int(ck[i]), int(ck[i+1]))
                y = F.scaled_dot_product_attention(q[i].unsqueeze(1), key[sl].transpose(0, 1),
                    val[sl].transpose(0, 1), is_causal=False, dropout_p=0.)
                self.assertTrue(torch.equal(y, torch.tensor(heads).view(-1, 1, 1).expand_as(y)))

    def test_2k_index_budget_only(self):
        sizes = (2047, 2048, 2049)
        for page_size in (16, 32):
            geom = (2, 1, 8)
            r = request(sizes, geom, page_size)
            bound = workspace_requirement(sizes, geom, page_size)
            def lookup(max_visible, budget):
                return prepare_lookup_torch(r, expected_device="cpu", host_abi_type=PagedAttentionInput,
                    rows=3, max_visible=max_visible, geometry=geom, page_size=page_size, workspace_bytes=budget)
            self.assertEqual(lookup(2049, bound).k_indptr, (0, 2047, 4095, 6144))
            with self.assertRaises(ValueError):
                lookup(2048, bound)
            with self.assertRaises(ValueError):
                lookup(2049, bound-1)
