"""Actual research dispatcher and sealed plan with explicit CPU-only device/operator doubles."""
from dataclasses import replace
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np
import torch

from layer_streaming.attention_target import AttentionTarget
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher,default_paged_registry
from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan,NAME,TICK
from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.batch_service_plan import resolve_phased_batch_service
from tests.test_plan import tiny_config
from tests.test_dynamic_varlen_independent import make_case,packed_output,logical_ref

PRE="gather_sdpa_prefill"


def plan(geometry=(4,2,16),**kwargs):
    return NativeVarlenResearchPlan(AttentionTarget("sm89"),**(dict(device_index=0,geometry=geometry,
             page_size=16,max_visible_length=129,max_batch_requests=9,max_prefill_tokens=32,
             workspace_bytes=128<<20)|kwargs))


class DynamicRoutingIndependent(unittest.TestCase):
    def test_real_dispatcher_selected_width_not_just_printed_or_split(self):
        for n in (1,3,5,6,7,9,11,13):
            for geometry in ((4,2,16),(4,4,32)):
                with self.subTest(width=n,g=geometry),ExitStack() as s:
                    p=plan(geometry,max_batch_requests=13);r=p.registry()
                    d=PagedAttentionDispatcher(r,p.provider,prefill_provider_name=PRE)
                    b=r.get(NAME).attention_backend
                    # CUDA selection is intentionally mocked and not evidence of hardware support.
                    s.enter_context(patch.object(type(p),"check_ordinal",return_value=torch.device("cpu")))
                    s.enter_context(patch.object(type(b),"admit_stream",return_value=None))
                    s.enter_context(patch("layer_streaming.attention.paged.dispatcher.detected_architecture",return_value="sm89"))
                    req,orig=make_case(n,geometry,16,lengths=tuple(2+(5*i)%46 for i in range(n)))
                    def fake(q,k,v,cuq,cuk,mq,mk,dropout,causal,debug,*,scale):
                        self.assertEqual((mq,mk,dropout,causal,debug,scale),(1,max(req.batch_view.host_sequence_lengths),0.,False,False,req.softmax_scale))
                        self.assertEqual(cuq.tolist(),list(range(n+1)))
                        return (torch.from_numpy(packed_output(q,k,v,cuk)).bfloat16().contiguous(),)
                    calls=[]
                    def op(*a,**kw):
                        calls.append(a[0].shape[0]);return fake(*a,**kw)
                    s.enter_context(patch("layer_streaming.attention.paged.native_varlen_abi.native_varlen_flash_op",return_value=op))
                    s.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",side_effect=AssertionError("silent B1 fallback")))
                    s.enter_context(patch.object(r.get(PRE).attention_backend,"prepare_exact_dense_prefill",side_effect=AssertionError("decode reclassified")))
                    got=d.execute(req,phase="decode")
                    self.assertEqual(calls,[n])
                    m=got.provider_metrics
                    self.assertEqual((m["provider"],m["actual_attention_provider"],m["attention_batch_size"],
                        m["attention_operator_calls"],m["native_op"],m["native_tick"]),(NAME,NAME,n,1,VARLEN_OP,TICK))
                    self.assertEqual(d.last_decision["selection_mode"],"native_decode")
                    self.assertEqual(d.routing_summary()["reference_fallback_calls"],0)
                    gold=np.stack([logical_ref(x,row) for x,row in zip(req.query,orig)])
                    want=torch.from_numpy(gold).bfloat16()
                    self.assertTrue(torch.equal(got.output,want))

    def test_failed_op_propagates_no_second_op_or_gather(self):
        p=plan();r=p.registry();d=PagedAttentionDispatcher(r,p.provider,prefill_provider_name=PRE)
        b=r.get(NAME).attention_backend
        req,_=make_case(5,(4,2,16),16);calls=[]
        def fault(*args,**kwargs):calls.append(1);raise RuntimeError("injected CPU operator failure")
        with patch.object(type(p),"check_ordinal",return_value=torch.device("cpu")),patch.object(type(b),"admit_stream"),patch(
                "layer_streaming.attention.paged.dispatcher.detected_architecture",return_value="sm89"),patch(
                "layer_streaming.attention.paged.native_varlen_abi.native_varlen_flash_op",return_value=fault),patch(
                "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",side_effect=AssertionError("silent B1 fallback")),patch.object(
                r.get(PRE).attention_backend,"prepare_exact_dense_prefill",side_effect=AssertionError("silent prefill")):
            with self.assertRaisesRegex(RuntimeError,"injected CPU operator failure"):
                d.execute(req,phase="decode")
            self.assertEqual(calls,[1])
            self.assertEqual(d.routing_summary()["reference_fallback_calls"],0)

    def test_binding_vs_qualification_vs_schedule_are_separate(self):
        p=plan();r=p.registry();s=p.resolve_service(r)
        self.assertNotIn(NAME,default_paged_registry().list())
        with self.assertRaises((ValueError,RuntimeError)):resolve_phased_batch_service(r,decode=NAME,prefill=PRE)
        with self.assertRaises((ValueError,RuntimeError)):plan().resolve_service(r)
        cfg=tiny_config(torch_dtype="bfloat16")
        for n in (1,3,5,7,9):
            c=resolve_backend_plan(cfg,'serve',device='cuda:0',phased=NAME,decode=NAME,prefill=PRE,width=n,plan_only=True)
            bound=c.with_phased_service(r,decode=NAME,prefill=PRE,research_plan=p)
            _=bound.qualify_service_model(cfg,device="cuda:0")
            self.assertTrue(s.capability.permits_limits(12,n))
            self.assertEqual(s.capability.choose((False,)*n,n,0)[0],tuple(range(n)))
            with self.assertRaises((ValueError,RuntimeError)):bound.qualify_service_model(dict(cfg,hidden_size=128),device="cuda:0")
        self.assertFalse(s.capability.permits_limits(9,10))
        self.assertFalse(s.capability.permits_limits(5,7))
        with self.assertRaises((ValueError,RuntimeError)):s.qualify_model(dict(cfg,attention_bias=True),device='cuda:0')
