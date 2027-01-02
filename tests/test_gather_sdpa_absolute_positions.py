"""Gather SDPA may omit a mask only for positions it has actually proven."""
import unittest
from dataclasses import replace
from itertools import accumulate, chain
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import reference
from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.attention.paged.workspace import PagedWorkspaceShape
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping


def fixture(*rows, heads=2, kv_heads=1, dim=4, lse=False, causal=True):
    # Each row: full sequence length, actual query positions, selected
    # logical blocks. Physical pages are deliberately allocated in reverse.
    seq = tuple(x[0] for x in rows)
    q = tuple(len(x[1]) for x in rows)
    pos = list(chain.from_iterable(x[1] for x in rows))
    logical = tuple(chain.from_iterable(x[2] for x in rows))
    valid = tuple(min(16, x[0] - 16 * block) for x in rows for block in x[2])
    pages = tuple(reversed(range(len(logical))))
    iv = lambda x: torch.tensor(x, dtype=torch.int32)
    bi = iv([0, *accumulate(len(x[2]) for x in rows)])
    qi = iv([0, *accumulate(q)])
    flat = iv(pages)
    lo, va = iv(logical), iv(valid)
    batch = PagedBatchView(
        tuple(range(len(rows))), qi, bi, flat, lo, va, iv(seq), iv(q),
        iv(tuple(x % 16 or 16 for x in seq)), SlotMapping(iv([]), iv([])),
        iv(pos), 16, 0, host_query_lengths=q, host_sequence_lengths=seq,
    )
    key = torch.zeros(len(pages), kv_heads, 16, dim, dtype=torch.bfloat16)
    value = torch.full_like(key, -1024)
    for page, block, tail in zip(pages, logical, valid):
        value[page, :, :tail] = (
            1 + 2 * torch.arange(16 * block, 16 * block + tail)
        ).view(1, tail, 1)
    view = SelectedPageView(flat, bi, lo, va, "dense", True, {})
    return PagedAttentionInput(
        torch.zeros(len(pos), heads, dim, dtype=torch.bfloat16), key, value,
        batch, 16, heads, kv_heads, dim, 0.5, causal, "bf16", "bf16", view,
        return_logsumexp=lse,
    )


class GatherAbsolutePositionsTest(unittest.TestCase):
    def test_attention_metadata_does_not_coerce_scalars(self):
        request = fixture((3, (1, 2), (0,)))
        request.validate()
        for field, value in (("page_size", 16.25), ("num_query_heads", 2.5),
                             ("num_kv_heads", True), ("num_kv_heads", 0),
                             ("head_dim", "4"), ("head_dim", 4.01),
                             ("softmax_scale", True), ("softmax_scale", "0.5"),
                             ("softmax_scale", float("nan")), ("softmax_scale", 0)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                replace(request, **{field: value}).validate()

    def setUp(self):
        self.dispatch = PagedAttentionDispatcher(default_paged_registry(), "gather_sdpa_prefill")
        self.legacy = PagedAttentionDispatcher(default_paged_registry(),
                                              "legacy_gather_sdpa_reference", allow_reference=True)
        self.oracle = reference.ReferencePagedExactBackend()

    def _compare(self, request, dispatcher, *, expected, phase=None):
        out = dispatcher.execute(request, phase=phase)
        ref = self.oracle.prefill(request)
        torch.testing.assert_close(out.output, ref.output, atol=0, rtol=0)
        self.assertEqual(out.output[:, 0, 0].tolist(), expected)
        if request.return_logsumexp:
            torch.testing.assert_close(out.logsumexp, ref.logsumexp, atol=1e-6, rtol=0)
        return out

    def test_gather_full_prefill_respects_permuted_and_repeated_query_positions(self):
        for positions, want in (((1, 0), [2., 1.]), ((0, 0), [1., 1.])):
            with self.subTest(positions=positions):
                req = fixture((2, positions, (0,)), lse=True)
                got = self._compare(req, self.dispatch, expected=want, phase="full_prefill")
                self.assertEqual(got.provider_metrics["workspace_breakdown"]["mask_bytes"], 4)
                self.assertEqual(got.provider_metrics["workspace_breakdown"]["positions_bytes"], 48)

    def test_legacy_single_query_at_nonterminal_position_masks_later_keys(self):
        for pos, want, mask in ((0, [1.], True), (1, [2.], False)):
            with self.subTest(pos=pos):
                req = fixture((2, (pos,), (0,)))
                got = self._compare(req, self.legacy, expected=want, phase="decode")
                self.assertEqual(got.provider_metrics["workspace_breakdown"]["explicit_mask"], mask)

    def test_ragged_mixes_canonical_and_explicit_rows_and_estimates_same_mask(self):
        req = fixture((2, (0, 1), (0,)), (3, (2, 0, 1), (0,)))
        with patch.object(reference.F, "scaled_dot_product_attention",
                          wraps=reference.F.scaled_dot_product_attention) as op:
            got = self._compare(req, self.dispatch, expected=[1, 2, 3, 1, 2],
                                phase="full_prefill")
        first, second = (call.kwargs for call in op.call_args_list)
        self.assertTrue(first["is_causal"])
        self.assertIsNone(first["attn_mask"])
        self.assertFalse(second["is_causal"])
        self.assertEqual(second["attn_mask"].flatten().tolist(),
                         [True, True, True, True, False, False, True, True, False])
        backend = self.dispatch.attention_backend
        ws = got.provider_metrics["workspace_breakdown"]
        self.assertEqual(ws["mask_bytes"], 9)
        self.assertEqual(ws["positions_bytes"], 72)
        self.assertEqual(backend.estimate_workspace(req).bytes, ws["total_bytes"])
        shape = PagedWorkspaceShape(2, 3, 2, 1, 4, 16, "bf16", 2)
        self.assertGreaterEqual(backend.estimate_workspace_shape(shape).bytes, ws["total_bytes"])

    def test_sparse_selected_pages_use_absolute_not_compacted_positions(self):
        rows = (33, (0, 1, 15, 16, 32), (0, 2))
        req = fixture(rows)
        req = replace(req, selected_pages=replace(req.selected_pages,
                                                 selection_name="sparse_test", exact=False))
        expected = [1, 2, 16, 16, float(torch.tensor(321 / 17).bfloat16())]
        self._compare(req, self.dispatch, expected=expected, phase="chunked_prefill")
        no_visible = fixture((33, (0,), (2,)))
        with patch.object(reference.F, "scaled_dot_product_attention") as op:
            with self.assertRaisesRegex(KVUnsupportedError, "no visible selected"):
                self.legacy.execute(no_visible, phase="decode")
        op.assert_not_called()

    def test_canonical_2048_keeps_native_sdpa_layout_and_flags(self):
        req = fixture((2048, tuple(range(2048)), tuple(range(128))),
                      heads=32, kv_heads=8, dim=128)
        def capture(q, k, v, **kwargs):
            self.assertEqual(q.stride()[-3:], (128, 4096, 1))
            self.assertEqual(q.shape, (1, 32, 2048, 128))
            self.assertEqual(k.shape, q.shape)
            self.assertEqual(v.shape, q.shape)
            self.assertTrue(k.is_contiguous())
            self.assertTrue(v.is_contiguous())
            self.assertIsNone(kwargs["attn_mask"])
            self.assertTrue(kwargs["is_causal"])
            return q
        with patch.object(reference.F, "scaled_dot_product_attention", side_effect=capture) as op:
            got = self.dispatch.execute(req, phase="full_prefill")
        op.assert_called_once()
        self.assertEqual(got.provider_metrics["workspace_breakdown"]["mask_bytes"], 0)
        self.assertEqual(got.provider_metrics["workspace_breakdown"]["positions_bytes"], 0)

    def test_malformed_positions_reject_before_gather_or_sdpa(self):
        req = fixture((2, (0, 1), (0,)))
        for positions in (torch.tensor([-1, 0]), torch.tensor([0, 2]),
                          torch.tensor([0., 0.5]), torch.tensor([[0, 1]]),
                          torch.tensor([False, True])):
            with self.subTest(positions=positions), \
                 patch.object(torch, "cat") as cat, \
                 patch.object(reference.F, "scaled_dot_product_attention") as op:
                malformed = replace(req, batch_view=replace(req.batch_view, query_positions=positions))
                with self.assertRaisesRegex(KVUnsupportedError, "query position"):
                    self.dispatch.execute(malformed, phase="full_prefill")
                cat.assert_not_called()
                op.assert_not_called()

    def test_full_prefill_selected_in_nonlogical_order_remains_absolute(self):
        req = fixture((17, tuple(range(17)), (1, 0)))
        with patch.object(reference.F, "scaled_dot_product_attention",
                          wraps=reference.F.scaled_dot_product_attention) as op:
            got = self._compare(req, self.dispatch, expected=list(range(1, 18)),
                                phase="full_prefill")
        self.assertFalse(op.call_args.kwargs["is_causal"])
        self.assertEqual(op.call_args.kwargs["attn_mask"].shape, (1, 1, 17, 17))
        self.assertEqual(got.provider_metrics["workspace_breakdown"]["mask_bytes"], 289)

    def test_noncausal_permuted_queries_unmasked_and_duplicate_logical_spans_rejected(self):
        req = fixture((2, (1, 0), (0,)), causal=False)
        with patch.object(reference.F, "scaled_dot_product_attention",
                          wraps=reference.F.scaled_dot_product_attention) as op:
            self._compare(req, self.dispatch, expected=[2, 2], phase="full_prefill")
        self.assertFalse(op.call_args.kwargs["is_causal"])
        self.assertIsNone(op.call_args.kwargs["attn_mask"])
        bad = fixture((17, (0,), (0, 0)))
        with patch.object(torch, "cat") as cat, \
             patch.object(reference.F, "scaled_dot_product_attention") as op:
            with self.assertRaisesRegex(KVUnsupportedError, "invalid selected page spans"):
                self.legacy.execute(bad, phase="decode")
        cat.assert_not_called()
        op.assert_not_called()
