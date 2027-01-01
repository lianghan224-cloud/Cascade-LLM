"""Offline contracts for the explicit Decode projection and suffix SDPA policy."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import bucketed_sdpa as sdpa
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from layer_streaming.dense_compute import output_bmm, use_output_bmm
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.pipeline_rank import plan_pipeline_rank
from tests.test_bucketed_kv import grouped
from tests.test_native_varlen_research import plan, request
from tests.test_t08_rank_budget import options, geometry


class OutputPolicy(TestCase):
    def test_plan_defaults_binding_and_early_rejections(self):
        with TemporaryDirectory() as d, patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            cfg = geometry("qwen8")
            (Path(d)/"config.json").write_text(json.dumps(cfg))

            def stage(**kwargs):
                return plan_pipeline_rank(Path(d), (("cuda:0", cfg["num_hidden_layers"]),),
                                          0, **dict(options(), **kwargs))

            a = stage()
            self.assertIs(a.decode_output_bmm, False)
            self.assertIs(a.decode_input_bmm, False)
            self.assertIs(a.capability.execution.lower_right_prefill, False)
            self.assertNotIn("lower_right_prefill", a.capability.execution.report())
            b = stage(decode_output_bmm=True, lower_right_prefill=True, decode_input_bmm=True)
            self.assertIs(b.backend_plan.plan_only, True)
            self.assertIs(b.decode_input_bmm, True)
            self.assertIs(b.decode_output_bmm, True)
            self.assertIs(b.capability.execution.lower_right_prefill, True)
            self.assertIs(b.capability.execution.report()["lower_right_prefill"], True)
            self.assertIs(b.capability.execution, b.backend_plan.service.capability.execution)
            self.assertEqual(a.budget, b.budget)
            for key in ("decode_output_bmm", "lower_right_prefill", "decode_input_bmm"):
                for val in (None, 1, "true"):
                    with self.subTest(key=key, val=val), self.assertRaises(ValueError):
                        stage(**{key: val})
                with self.assertRaises(ValueError):
                    stage(device="cpu", **{key: True})
            with self.assertRaisesRegex(ValueError, "packed CUDA"):
                stage(decode_output_bmm=True, requestwise_linear=True, dense_compute_mode=None, fusions=())
            with self.assertRaisesRegex(ValueError, "packed CUDA"):
                stage(decode_input_bmm=True, requestwise_linear=True, dense_compute_mode=None, fusions=())
            with self.assertRaisesRegex(ValueError, "sm89"):
                stage(decode_input_bmm=True, sm="sm80", fusions=())
            with self.assertRaisesRegex(ValueError, "lower-right"):
                stage(lower_right_prefill=True, attention_mode="requestwise", fusions=())

    def test_checked_suffix_capability(self):
        for val in (1, None, "true"):
            with self.assertRaises(ValueError):
                grouped(lower_right_prefill=val)
        with self.assertRaises(ValueError):
            replace(plan().execution, lower_right_prefill=True)
        with self.assertRaises(ValueError):
            grouped(lower_right_prefill=True, geometry=(4, 2, 60))
        research = grouped(lower_right_prefill=True)
        registry = research.registry()
        with self.assertRaises(KVUnsupportedError):
            GatherSDPAPrefillBackend().prepare_budgeted_dense(
                request((17, 18)), research.execution.prefill_required_bytes,
                phase="prefill", execution=research.execution)
        object.__setattr__(research.execution, "lower_right_prefill", False)
        with self.assertRaises(KVUnsupportedError):
            research.verify_registry(registry, research.provider,
                                     "gather_sdpa_prefill")

    def test_suffix_alignment_rule(self):
        for q, k, expected in (((31, 32), (48, 49), True), ((31, 32), (48, 48), False),
                               ((32, 32), (32, 32), False), ((1, 1), (11, 11), False),
                               ((1, 2), (10, 11), True)):
            b = sdpa._bucket(tuple(range(len(q))), q, k)
            self.assertIs(sdpa.aligned_suffix(b), expected)
            if expected:
                lower = torch.arange(b.max_kv)[None, :] <= (
                    torch.arange(b.max_q)[:, None]+b.max_kv-b.max_q)
                for n, s in zip(q, k):
                    expected_mask = torch.arange(b.max_kv)[None, :] <= torch.arange(s-n, s)[:, None]
                    self.assertTrue(torch.equal(lower[:n], expected_mask))
                    self.assertFalse(lower[:n, s:].any())
        with self.assertRaises(ValueError):
            sdpa.execute_bucketed(torch.zeros(2, 2, 8), (), None, owner_ids=(1,),
                                  phase="prefill", lower_right_prefill=True)

    def test_missing_flash_fails_without_retry(self):
        with patch.object(torch.backends.cuda, "flash_sdp_enabled", return_value=False), \
                self.assertRaises(KVUnsupportedError):
            sdpa.check_lower_right_flash()
        q = torch.zeros(1, 2, 3, 16, dtype=torch.bfloat16)
        k = torch.zeros(1, 2, 7, 16, dtype=torch.bfloat16)
        with patch.object(torch.backends.cuda, "can_use_flash_attention", return_value=False), \
                patch.object(sdpa.F, "scaled_dot_product_attention", side_effect=AssertionError), \
                self.assertRaises(KVUnsupportedError):
            sdpa._lower_right_attention(q, k, k, 0.25)

    def test_varlen_limits_and_mixed_identity(self):
        from layer_streaming.attention.paged.native_varlen_pack import SEQ32
        sdpa.check_varlen_span(SEQ32//(3*24),3,24)
        for args in ((SEQ32//(3*24)+1,3,24),(0,3,24),(5,True,8),(1,65536,8),(2,3,264),(2,3,22)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                sdpa.check_varlen_span(*args)
        for op in (sdpa.VARLEN_OP, sdpa.SDPA_OP):
            self.assertEqual(sdpa.operator_identity([op]*3),op)
        ops = (sdpa.SDPA_OP,sdpa.VARLEN_OP,sdpa.SDPA_OP)
        self.assertEqual(sdpa.operator_identity(list(ops)),ops)
        for q, k, mixed in (((4,3),(7,6),False), ((4,3),(7,5),True), ((2,3),(2,3),False),
                            ((1,1),(3,5),True), ((2,3),(2,4),True)):
            buckets = sdpa.plan_buckets(q, k, phase="prefill")
            self.assertIs(any(map(sdpa.variable_suffix,buckets)), mixed)

    def test_packed_prefill_metadata_and_no_tail_read(self):
        # Mock only the ABI call. The real packing handles nonadjacent owners,
        # a poisoned page tail, GQA and non-contiguous source strides.
        from layer_streaming.attention.paged import native_varlen_abi
        buckets = sdpa.plan_buckets((3,9,4), (5,10,4), phase="prefill")
        bucket = next(b for b in buckets if sdpa.variable_suffix(b))
        self.assertEqual(bucket.indices,(0,2))
        for groups in (1,3):
            heads = 2*groups
            q = torch.arange(16*heads*8).view(16,heads,8).bfloat16()
            x = torch.arange(2*5*2*16).view(2,5,2,16).bfloat16()[:,:,:,:8]
            x[1,4].fill_(float("nan"))
            def op(a, k, v, cq, ck, m, n, p, causal, debug, *, scale):
                self.assertEqual((m,n,p,causal,debug,scale),(4,5,0.,True,False,.3))
                self.assertEqual((cq.tolist(),ck.tolist()),([0,3,7],[0,5,9]))
                self.assertEqual((cq.dtype,ck.dtype),(torch.int32,torch.int32))
                self.assertTrue(torch.equal(a,torch.cat([q[:3],q[12:]])))
                self.assertTrue(torch.equal(k,torch.cat([x[0],x[1,:4]]).repeat_interleave(groups,1)))
                self.assertTrue(torch.equal(v,-k))
                return (a.clone(),)
            receipts = []
            def run():
                return sdpa._varlen_prefill(q,[0,3,12,16],x,-x,bucket,(4,9),groups,.3,1234)
            with sdpa.capture_bucketed_sdpa(lambda row,*args:receipts.append(row)):
                with patch.object(native_varlen_abi,"native_varlen_flash_op",return_value=op):
                    result=run()
                self.assertEqual(result.shape,(7,heads,8))
                with patch.object(native_varlen_abi,"native_varlen_flash_op",return_value=lambda *a,**kw:(q,)):
                    with self.assertRaisesRegex(RuntimeError,"packed Flash output"):
                        run()
            self.assertEqual(len(receipts),1)
            record, = receipts
            self.assertEqual(record["cu_k"], (0,5,9))
            self.assertEqual(record["packed_kv_bytes"],2*9*heads*8*2)
            self.assertEqual(record["gqa_expansion_bytes"],0 if groups == 1 else 2*9*heads*8*2)

    def test_single_full_width_dispatch_and_shared_views(self):
        for m, n, k in ((2, 11, 16), (5, 32, 24), (17, 1, 8), (9, 45, 23)):
            x = (torch.arange(m*k).view(1,m,k) % 3).bfloat16()
            w = (torch.arange((n+1)*k).view(n+1,k) % 4).bfloat16()[1:]
            with patch.object(torch, "bmm", wraps=torch.bmm) as op:
                y, receipt = output_bmm(x, w)
                op.assert_called_once()
                a, b = op.call_args.args
                self.assertEqual((a.data_ptr(), b.data_ptr()), (x.data_ptr(), w.data_ptr()))
                self.assertEqual(y.data_ptr(), op.call_args.kwargs["out"].data_ptr())
            self.assertEqual(receipt, dict(implementation="output_bmm", output_bmm=dict(
                input_shape=[n,m,k], input_stride=[0,k,1], weight_shape=[n,k,1],
                weight_stride=[k,1,1], output_shape=[n,m,1], output_stride=[1,n,1])))
            self.assertTrue(y.is_contiguous() and torch.equal(y, torch.nn.functional.linear(x, w)))
        for bad in (x[:, :1], x[:, ::2], x.float()):
            with self.assertRaises(ValueError):
                output_bmm(bad, w)

    def test_decode_and_residual_outputs_only(self):
        meta = SimpleNamespace(phase="decode", width=3)
        binding = SimpleNamespace(spec=SimpleNamespace(decode_output_bmm=True))
        executor = SimpleNamespace(_pipeline_binding=binding, dense_compute_mode="packed_live_rows",
                                   kv_cache=SimpleNamespace(work_item_meta=meta))
        self.assertTrue(use_output_bmm(executor, "o_proj"))
        self.assertTrue(use_output_bmm(executor, "down_proj"))
        for op in ("gate_proj", "up_proj", "qkv", "v_proj", "lm_head"):
            self.assertFalse(use_output_bmm(executor, op))
        for name, val in (("phase", "prefill"), ("width", 1)):
            with patch.object(meta, name, val):
                self.assertFalse(use_output_bmm(executor, "o_proj"))
        binding.spec.decode_output_bmm = False
        self.assertFalse(use_output_bmm(executor, "o_proj"))

    def test_live_input_route_requires_packed_decode_binding(self):
        from layer_streaming.dense_compute import input_projection
        spec = SimpleNamespace(decode_input_bmm=False)
        meta = SimpleNamespace(phase="decode", width=4)
        binding = SimpleNamespace(spec=spec, input_bmm=None)
        ex = SimpleNamespace(_pipeline_binding=binding, dense_compute_mode="packed_live_rows",
                             kv_cache=SimpleNamespace(work_item_meta=meta))
        self.assertIsNone(input_projection(ex, "q_proj"))
        spec.decode_input_bmm = True
        with self.assertRaises(ValueError):
            input_projection(ex, "q_proj")
        binding.input_bmm = object()
        for op in ("q_proj", "k_proj", "v_proj", "qkv", "gate_proj", "up_proj", "gate_up"):
            self.assertIs(input_projection(ex, op), binding.input_bmm)
        for op in ("o_proj", "down_proj", "lm_head"):
            self.assertIsNone(input_projection(ex, op))
        for field, value in (("phase", "prefill"), ("width", 1)):
            with patch.object(meta, field, value):
                self.assertIsNone(input_projection(ex, "q_proj"))
        ex.dense_compute_mode = None
        with self.assertRaises(ValueError):
            input_projection(ex, "qkv")

    def test_input_geometry_and_fail_closed(self):
        from layer_streaming.input_bmm import groups, validate_result, validate_alignment
        geometry = SimpleNamespace(num_attention_heads=6, num_key_value_heads=2,
                                   head_dim=48, hidden_size=288, intermediate_size=640)
        self.assertEqual(groups(geometry, ("qkv","gate_up")), {"qkv": (288,96,96), "gate_up": (640,640)})
        self.assertEqual(groups(geometry, ()), dict(q_proj=(288,), k_proj=(96,), v_proj=(96,),
                                                   gate_proj=(640,), up_proj=(640,)))
        validate_result(0, 0, 0)
        for args in ((15,0,0), (0,15,0), (0,0,1)):
            with self.assertRaises(RuntimeError):
                validate_result(*args)
        self.assertEqual(validate_alignment([2]*4, [0,576,2,2], [256]*4), [0]*4)
        for align, ptr in (([0]*4, [256]*4), ([4]*4, [256]*4), ([2]*4, [256,257,256,256])):
            with self.assertRaises(RuntimeError):
                validate_alignment(align, [0,576,2,2], ptr)

    def test_input_abi_rejections_do_not_touch_device(self):
        from layer_streaming import input_bmm
        geometry = SimpleNamespace(hidden_size=256)
        with patch.object(torch.cuda, "device", side_effect=AssertionError), \
                patch.object(input_bmm.ct, "CDLL", side_effect=AssertionError):
            for device, widths in (("cpu", range(1, 4)), ("cuda", range(1, 2)),
                                   ("cuda:0", range(0, 4)), ("cuda:0", (1, 4))):
                with self.assertRaises(ValueError):
                    input_bmm.InputBMM(torch.device(device), None, (), widths)
            with patch.object(input_bmm.platform, "machine", return_value="aarch64"), \
                    self.assertRaisesRegex(RuntimeError, "Linux x64"):
                input_bmm.InputBMM(torch.device("cuda:0"), geometry, (), range(1, 4))
            with patch.object(input_bmm.sys, "platform", "linux"), \
                    patch.object(input_bmm.platform, "machine", return_value="x86_64"), \
                    patch.object(torch, "__version__", "2.4.1+cu121"), patch.object(torch.version, "cuda", "12.1"), \
                    patch.object(input_bmm, "distribution", return_value=SimpleNamespace(version="12.1.3.2")), \
                    self.assertRaisesRegex(RuntimeError, "nvidia-cublas"):
                input_bmm.InputBMM(torch.device("cuda:0"), geometry, (), range(1, 4))
