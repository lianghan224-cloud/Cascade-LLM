"""Head geometry and route evidence of committed dense attention plans. No GPU probing."""
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import bucketed_sdpa as bucketed
from layer_streaming.attention.paged import native_varlen_abi, reference
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
from layer_streaming.kv.errors import KVUnsupportedError


class AttentionContractTest(unittest.TestCase):
    def test_canonical_bucket_rejects_scalar_alias_before_gather(self):
        query = torch.zeros(1, 2, 8)
        b, = bucketed.plan_buckets((1,), (3,), phase="decode")

        def apply(bucket, callback):
            return bucketed.execute_bucketed(query, (bucket,), callback, phase="decode", owner_ids=(17,))

        good = apply(b, lambda _: (torch.zeros(1, 3, 1, 8), torch.ones(1, 3, 1, 8)))
        torch.testing.assert_close(good, torch.ones_like(query))
        for field, alias in (("max_q", True), ("max_kv", float(b.max_kv)), ("kv_pad", False),
                             ("max_q", float(b.max_q)), ("kv_pad", 0.0), ("q_lengths", (True,))):
            with self.subTest(field=field, alias=alias), self.assertRaises(ValueError):
                apply(replace(b, **{field: alias}), self.fail)

    def test_summary_distinguishes_same_phase_and_workload(self):
        # A recorded fixture (not a GPU run): two real algorithm choices, three causal layouts.
        d = PagedAttentionDispatcher(NS(get=lambda key: NS(attention_backend=None)), "test")
        base = dict(workload="short_suffix", selected="gather_sdpa_prefill", requested="generic_cuda",
                    selection_mode="budgeted_dense_suffix", attention_backend="gather_sdpa_prefill",
                    is_reference=False, fallback_reason=None, reserved_bytes=500000)
        regular = "scaled_dot_product_attention"
        choices = [(native_varlen_abi.VARLEN_OP, "varlen_lower_right", None),
                   (regular, "causal_lower_right", "unsupported geometry"),
                   (regular, None, "unsupported geometry")]
        for op, bias, reason in choices:
            for _ in range(2):
                d.last_decision = dict(base, native_op=op, position_bias=bias, suffix_reason=reason)
                d._record_decision()
        summary = d.routing_summary()
        self.assertEqual(summary["total_calls"], 6)
        self.assertEqual(summary["fallback_calls"], 0)
        self.assertEqual(len(summary["decisions"]), 3)
        self.assertEqual({(x["native_op"], x["position_bias"], x.get("suffix_reason")): x["count"]
                          for x in summary["decisions"]}, dict.fromkeys(choices, 2))

    def test_select_support_and_probe_failure(self):
        # Simulated capability branches. No inference, device context or runtime mutation outside this scope.
        request = NS(num_query_heads=3, head_dim=32, query=NS(device="cuda"))
        row = NS(visible_length=37, query_length=1)
        op = object()
        plan = lambda: reference._causal_prefix_plan(request, row)
        with patch.object(torch, "__version__", "2.4.1+cu121"), patch.object(torch.version, "cuda", "12.1"), \
             patch.object(torch.backends.cuda, "flash_sdp_enabled", return_value=True) as enabled, \
             patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)) as capability, \
             patch.object(native_varlen_abi, "native_varlen_flash_op", return_value=op) as resolve:
            packed, reason = plan()
            self.assertIsNone(reason)
            self.assertIs(packed.operator, op)
            self.assertEqual(packed.receipt, dict(cu_q=[0, 1], cu_k=[0, 37], max_q=37, max_k=37,
                                                  lse_bytes=4 * 3 * 37))
            resolve.reset_mock()
            for mode in ("disabled", "unaligned", "arch", "version"):
                with self.subTest(mode=mode):
                    enabled.return_value = mode != "disabled"
                    request.head_dim = 34 if mode == "unaligned" else 32
                    capability.return_value = (7, 5) if mode == "arch" else (8, 0)
                    version = "outside" if mode == "version" else "2.4.1+cu121"
                    with patch.object(torch, "__version__", version):
                        packed, reason = plan()
                    self.assertIsNone(packed)
                    self.assertTrue(reason)
                    resolve.assert_not_called()
            resolve.side_effect = KVUnsupportedError("missing CUDA varlen op/schema")
            with self.assertRaisesRegex(KVUnsupportedError, "missing CUDA"):
                plan()
            capability.side_effect = RuntimeError("device query failed")
            with self.assertRaisesRegex(RuntimeError, "device query failed"):
                plan()

    def test_packed_return_physical_storage(self):
        # Simulated ABI returns on CPU. A small contiguous view can pin a much larger base.
        h, d, n, q = 3, 16, 13, 2
        key = torch.zeros(n, h, d, dtype=torch.bfloat16).transpose(0, 1).unsqueeze(0)
        query = key[:, :, -q:]
        for damaged in ("none", "output", "lse"):
            def apply(qt, *args, **kwargs):
                out = qt.new_empty((n if damaged == "output" else q, h, d))[:q]
                lse = torch.empty((2 if damaged == "lse" else 1, h, n))[:1]
                return out, lse
            packed = reference._PackedSuffix(q, n, h, d, apply)
            with self.subTest(damaged=damaged):
                if damaged == "none":
                    self.assertEqual(packed.apply(query, key, key, 1).shape, query.shape)
                else:
                    with self.assertRaises(RuntimeError):
                        packed.apply(query, key, key, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
