"""CPU-only mathematical and physical checks for the opt-in SDPA rectangles."""
from dataclasses import replace
import random
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn.functional as F

from layer_streaming.attention.paged import bucketed_sdpa as sdpa


class BucketPlanTests(TestCase):
    def test_no_power_of_two_cliff_or_fixed_width_menu(self):
        for width in (1, 2, 3, 4, 5, 7, 8, 11, 31, 73):
            for edge in (16, 32, 128, 512, 1024, 2048):
                lengths = tuple(edge+i%3-1 for i in range(width))
                for phase, q in (("prefill", lengths), ("decode", [1]*width)):
                    with self.subTest(width=width, edge=edge, phase=phase):
                        plan = sdpa.plan_buckets(q, lengths, phase=phase)
                        self.assertEqual(len(plan), 1)
                        self.assertEqual(plan[0].indices, tuple(range(width)))
                        self.assertEqual(plan[0].mask_kind, "causal" if phase == "prefill" else
                                         "none" if width == 1 else "suffix")

    def test_outlier_isolation_and_bounds(self):
        for phase in ("prefill", "decode"):
            s = [1025, 17, 1024, 15, 16]
            buckets = sdpa.plan_buckets(s if phase == "prefill" else [1]*len(s), s, phase=phase)
            self.assertEqual([b.indices for b in buckets], [(1, 3, 4), (0, 2)])
            s = [512, 1024, 2048]
            buckets = sdpa.plan_buckets(s if phase == "prefill" else [1]*3, s, phase=phase)
            self.assertEqual([b.indices for b in buckets], [(0, 1), (2,)])
        rng = random.Random(981)
        for width in (2, 3, 13, 100, 2501):
            lengths = [rng.randint(1, 32768) for _ in range(width)]
            q = [rng.randint(1, n) for n in lengths]
            buckets = sdpa.plan_buckets(q, lengths, phase="prefill")
            self.assertEqual(sorted(i for b in buckets for i in b.indices), list(range(width)))
            for b in buckets:
                n = len(b.indices)
                self.assertLessEqual(b.max_q, 2*min(b.q_lengths))
                self.assertLessEqual(b.max_kv, 2*min(b.kv_lengths))
                self.assertLessEqual(2*n*b.max_q, 3*sum(b.q_lengths))
                self.assertLessEqual(2*n*b.max_kv, 3*sum(b.kv_lengths))
                self.assertLessEqual(4*n*b.max_q*b.max_kv, 7*sum(q[i]*lengths[i] for i in b.indices))

    def test_invalid_or_forged_spans_do_not_reach_gather(self):
        for q, s, phase in (((), (), "prefill"), ((1,), (), "prefill"), ((0,), (3,), "prefill"),
                            ((7,), (6,), "prefill"), ((True,), (1,), "prefill"),
                            ((1,), (1,), "decode"), ((2,), (3,), "decode"), ((1,), (5,), "any")):
            with self.assertRaises(ValueError):
                sdpa.plan_buckets(q, s, phase=phase)
        b, = sdpa.plan_buckets([1,1], [7,8], phase="decode")
        bad = ((), (b,b), (replace(b, indices=(0,0)),), (replace(b, mask_kind="none"),),
               (replace(b, max_kv=777),))
        for plan in bad:
            with self.assertRaises(ValueError):
                sdpa.execute_bucketed(torch.ones(2,2,4), plan, self.fail, owner_ids=(1,2), phase="decode")


def reference(queries, keys, values, scale):
    """Independent FP64 softmax over the visible prefix of each query."""
    result = []
    for q, k, v in zip(queries, keys, values):
        heads = torch.arange(q.shape[1])//(q.shape[1]//k.shape[1])
        for offset, row in enumerate(q.double(), start=len(k)-len(q)+1):
            scores = (row*k[:offset, heads].double()).sum(dim=-1)*scale
            weights = scores.softmax(dim=0)
            result.append((weights[..., None]*v[:offset, heads].double()).sum(dim=0))
    return torch.stack(result)


class PhysicalSDPATests(TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def check_case(self, q_lengths, s_lengths, phase, kv_heads=2, dtype=torch.float32, scale=None):
        generator = torch.Generator().manual_seed(719)
        h, d = 4, 8
        def data(length, heads):
            return torch.randn(length, heads, d, generator=generator).to(dtype)
        queries = [data(n,h) for n in q_lengths]
        keys = [data(n,kv_heads) for n in s_lengths]
        values = [data(n,kv_heads) for n in s_lengths]
        owners = tuple(43-2*i for i in range(len(queries)))
        buckets = sdpa.plan_buckets(q_lengths, s_lengths, phase=phase)
        calls, receipts = [], []
        actual = F.scaled_dot_product_attention
        def gather(bucket):
            return tuple(torch.nn.utils.rnn.pad_sequence([items[i] for i in bucket.indices], batch_first=True)
                         for items in (keys, values))
        def invoke(q, k, v, **kwargs):
            output = actual(q, k, v, **kwargs)
            calls.append((q,k,v,kwargs["attn_mask"],output))
            return output
        def observe(record, q, k, v, mask, output):
            self.assertEqual(len(calls), len(receipts)+1)
            self.assertTrue(all(x is y for x,y in zip(calls[-1], (q,k,v,mask,output))))
            b = buckets[len(receipts)]
            receipts.append(record)
            width = len(b.indices)
            self.assertEqual(record["owner_ids"], tuple(owners[i] for i in b.indices))
            self.assertEqual(record["phase"], phase)
            self.assertEqual(record["backend"], "cpu")
            self.assertEqual(record["groups"], h//kv_heads)
            self.assertEqual(record["batch_size"], width)
            self.assertEqual(q.shape, (width, h, b.max_q, d))
            self.assertEqual(k.shape, (width, h, b.max_kv, d))
            self.assertEqual(record["q_padding_tokens"], width*b.max_q-sum(b.q_lengths))
            self.assertEqual(record["kv_padding_tokens"], width*b.max_kv-sum(b.kv_lengths))
            self.assertEqual(record["valid_score_elements"], h*sum(x*(2*y-x+1)//2
                             for x,y in zip(b.q_lengths,b.kv_lengths)))
            self.assertEqual(record["physical_score_elements"], width*h*b.max_q*b.max_kv)
            self.assertEqual(record["kv_gather_bytes"], 2*width*b.max_kv*kv_heads*d*k.element_size())
            self.assertEqual(record["gqa_expansion_bytes"], 2*k.numel()*k.element_size() if h>kv_heads else 0)
            self.assertTrue(torch.isfinite(output).all())
            if b.mask_kind == "suffix":
                self.assertEqual(mask.stride(-2)%8, 0)
                self.assertEqual(record["mask_bytes"], width*b.max_q*((b.max_kv+7)//8)*8*q.element_size())
                self.assertTrue((mask == 0).any(dim=-1).all())
            else:
                self.assertIsNone(mask)
                self.assertEqual(record["mask_bytes"], 0)
            for row, i in enumerate(b.indices):
                length, context = q_lengths[i], s_lengths[i]
                self.assertTrue(torch.equal(q[row,:,:length].transpose(0,1), queries[i]))
                self.assertFalse(q[row,:,length:].count_nonzero())
                self.assertEqual(record["positions"][row], context-length)
                if mask is not None:
                    valid = torch.arange(b.max_kv)[None,:] < torch.minimum(
                        torch.arange(1,b.max_q+1)[:,None]+context-length, torch.tensor(context))
                    self.assertTrue(torch.equal(mask[row,0] == 0, valid))
                    self.assertTrue(torch.equal(mask[row,0].isneginf(), ~valid))
        with patch.object(F, "scaled_dot_product_attention", invoke), sdpa.capture_bucketed_sdpa(observe):
            output = sdpa.execute_bucketed(torch.cat(queries), buckets, gather, owner_ids=owners,
                                            phase=phase, scale=scale)
        self.assertEqual(len(receipts), len(buckets))
        expected = reference(queries, keys, values, scale if scale is not None else d**-.5)
        tolerance = {torch.float64:1e-10, torch.float32:3e-6, torch.bfloat16:.025}[dtype]
        torch.testing.assert_close(output.double(), expected, atol=tolerance, rtol=tolerance)
        return receipts

    def test_all_physical_widths_mha_mqa_gqa_and_absolute_suffix(self):
        for width in (1, 2, 3, 4, 5, 7, 8, 13):
            kv = (4, 1, 2)[width%3]
            s = [15+i%3 for i in range(width)]
            for q, phase in ((s, "prefill"), ([4+i%2 for i in range(width)], "prefill"),
                             ([1]*width, "decode"), ([1]*width, "prefill")):
                with self.subTest(width=width, kv=kv, q=q, phase=phase):
                    records = self.check_case(q, s, phase, kv_heads=kv)
                    self.assertEqual([r["batch_size"] for r in records], [width])

    def test_p128_trajectory_and_ragged_inverse_permutation(self):
        self.check_case([64]*3, [64]*3, "prefill")
        tail, = self.check_case([63,64,64], [127,128,128], "prefill", scale=.17)
        self.assertEqual((tail["batch_size"], tail["mask_kind"]), (3, "suffix"))
        self.check_case([1], [129], "prefill", dtype=torch.float64)
        self.check_case([1]*3, [128,129,130], "decode", dtype=torch.bfloat16)
        self.check_case([5,1,6,1,5], [33,1025,31,1024,32], "prefill", dtype=torch.float64)
        self.check_case([1]*5, [17,1025,15,1024,16], "decode")
        same, = self.check_case([1]*3, [33]*3, "decode")
        self.assertEqual(same["mask_kind"], "none")

    def test_sdpa_error_is_not_retried_and_tap_is_not_forged(self):
        plan = sdpa.plan_buckets([1,1], [2,3], phase="decode")
        args = (torch.ones(2,4,8), plan, lambda bucket: (torch.ones(2,3,2,8),)*2)
        with patch.object(F, "scaled_dot_product_attention", side_effect=RuntimeError("unsupported")) as op, \
                sdpa.capture_bucketed_sdpa(self.fail), self.assertRaisesRegex(RuntimeError, "unsupported"):
            sdpa.execute_bucketed(*args, owner_ids=(3,4), phase="decode")
        op.assert_called_once()
        for scale in (float("inf"), float("nan"), 0, -1):
            with self.assertRaises(ValueError):
                sdpa.execute_bucketed(*args, owner_ids=(3,4), phase="decode", scale=scale)

    def test_explicit_kernel_policy_without_opening_any_device(self):
        from torch.nn.attention import SDPBackend
        # No allocation, CUDA discovery or launch. Inspect the context requested by the operator.
        with patch("torch.nn.attention.sdpa_kernel") as select:
            for kind, wanted in (("none", SDPBackend.FLASH_ATTENTION), ("causal", SDPBackend.FLASH_ATTENTION),
                                 ("suffix", SDPBackend.EFFICIENT_ATTENTION)):
                sdpa._backend(torch.device("cuda"), kind)
                select.assert_called_with(wanted)
