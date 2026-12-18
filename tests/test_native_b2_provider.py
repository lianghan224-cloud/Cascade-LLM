"""Native B2 integration using real CPU tensors + mocked device and ATen only."""
from contextlib import ExitStack
from copy import copy
import math
import unittest
from dataclasses import replace
from unittest import mock

import torch

from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import NATIVE_FLASH_SDPA_DECODE, OP_NAME
from layer_streaming.attention.paged.native_flash_sdpa_b2 import (
    NAME, VARLEN_OP, NativeFlashSDPAB2DecodeBackend,
)
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.providers.base import PagedProviderBundle
from tests.test_native_flash_sdpa_decode import fixture


def ints(x):
    return torch.tensor(x,dtype=torch.int32,device="cpu")


def pair():
    ids=(6,2,4,1,5)
    batch=PagedBatchView(
        (21,22),ints((0,1,2)),ints((0,2,5)),ints(ids),ints((0,1,0,1,2)),
        ints((16,1,16,16,3)),ints((17,35)),ints((1,1)),ints((1,3)),
        SlotMapping(ints(()),ints(())),ints((16,34)),16,0,
        host_query_lengths=(1,1),host_sequence_lengths=(17,35),
    )
    selected=SelectedPageView(
        batch.flat_block_table,batch.block_table_indptr,batch.flat_logical_block_ids,
        batch.flat_page_valid_tokens,"dense",True,{})
    k=torch.arange(8*8*16*128,device="cpu").remainder(401).view(8,8,16,128).bfloat16()
    v=-k
    for pool in (k,v):
        pool[2,:,1:]=float("nan")
        pool[5,:,3:]=float("nan")
    return PagedAttentionInput(torch.zeros(2,32,128,dtype=torch.bfloat16),
                              k,v,batch,16,32,8,128,1/math.sqrt(128),
                              True,"bf16","bf16",selected)


class NativeB2Provider(unittest.TestCase):
    def setUp(self):
        self.registry=default_paged_registry()
        self.d=PagedAttentionDispatcher(self.registry, NAME, prefill_provider_name="gather_sdpa_prefill")
        self.backend=self.d.attention_backend
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        for target, val in (
             ("layer_streaming.attention.paged.dispatcher.detected_architecture","sm86"),
             ("torch.cuda.get_device_capability",(8,6)),
             ("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream",None),
        ):
            self.stack.enter_context(mock.patch(target,return_value=val))
        self.varlen=self.stack.enter_context(mock.patch(
             "layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op"))
        self.op=self.varlen.return_value
        self.op.side_effect=lambda q,*args,**kwargs:(q.clone(),None,None,None,None)

    def test_registry_static_opt_in_not_published(self):
        self.assertIs(type(self.backend),NativeFlashSDPAB2DecodeBackend)
        old=self.registry.get(NATIVE_FLASH_SDPA_DECODE).attention_backend
        self.assertFalse(old.capability().supports_ragged_batch)
        self.assertTrue(self.backend.capability().supports_ragged_batch)
        self.assertEqual(self.backend.admission_profile.prefill_workloads,("full_prefill",))
        self.assertEqual(KVPolicy().attention_backend,"generic_cuda")
        # Real CPU admission still rejects, before a store allocation; the mock
        # SM architecture above applies to dispatcher, not Runtime validation.
        with mock.patch("layer_streaming.kv.runtime.GPUKVStore") as alloc, \
             mock.patch("layer_streaming.kv.runtime_validation.detected_architecture",return_value="cpu"):
            with self.assertRaises(KVUnsupportedError):
                PagedKVRuntime(layer_count=1,num_query_heads=32,num_kv_heads=8,
                               head_dim=128,page_size=16,page_count=8,device="cpu",
                               dtype=torch.bfloat16,policy=KVPolicy(attention_backend=NAME),
                               prefill_backend="gather_sdpa_prefill")
            alloc.assert_not_called()

    def test_varlen_operator_arguments_and_isolation(self):
        req=pair(); result=self.d.execute(req)
        self.op.assert_called_once()
        args,kwargs=self.op.call_args
        q,k,v,cuq,cuk,maxq,maxk,dropout,causal,debug=args
        self.assertEqual((cuq.tolist(),cuk.tolist(),maxq,maxk),([0,1,2],[0,17,52],1,35))
        self.assertEqual((cuq.dtype,cuk.dtype),(torch.int32,torch.int32))
        self.assertEqual((dropout,causal,debug),(0.0,False,False))
        self.assertEqual(kwargs,{"scale":1/math.sqrt(128)})
        for src,out in ((req.key_pool_view,k),(req.value_pool_view,v)):
            first=torch.cat((src[6].transpose(0,1),src[2,:,:1].transpose(0,1)))
            second=torch.cat((src[4].transpose(0,1),src[1].transpose(0,1),src[5,:,:3].transpose(0,1)))
            self.assertTrue(torch.equal(out[:17], first.repeat_interleave(4,dim=1)))
            self.assertTrue(torch.equal(out[17:], second.repeat_interleave(4,dim=1)))
        self.assertEqual(result.provider_metrics["attention_batch_size"],2)
        self.assertEqual(self.d.last_decision["native_op"],VARLEN_OP)

    def test_real_b1_delegation_and_single_prefill_no_failed_fallback(self):
        gather=self.registry.get("gather_sdpa_prefill").attention_backend
        with mock.patch.object(gather,"_execute",return_value="P") as pre, \
             mock.patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op") as b1:
            b1.return_value.side_effect=lambda q,*a,**k:(q.clone(),)
            self.assertEqual(self.d.execute(fixture(n=1,q=1)),"P")
            self.assertEqual(self.d.last_decision["selection_mode"],"configured_prefill")
            result=self.d.execute(fixture(n=17,q=1))
            self.assertEqual(result.provider_metrics["native_op"],OP_NAME)
            b1.return_value.assert_called_once()
            self.op.side_effect=RuntimeError("injected B2 operator failure")
            with self.assertRaisesRegex(RuntimeError,"injected B2"):
                self.d.execute(pair())
            b1.return_value.assert_called_once()
            pre.assert_called_once()
            self.op.assert_called_once()
        self.assertEqual(self.d.routing_summary()["reference_fallback_calls"],0)

    def test_semantic_guards_before_kernel(self):
        q=pair(); d=q.batch_view
        aliased=ints([6,2,4,1,2])
        cases=(
            (replace(q,batch_view=replace(d,flat_block_table=aliased),
                       selected_pages=replace(q.selected_pages,flat_page_ids=aliased)), None),
            (replace(q,batch_view=replace(d,query_positions=ints((15,34)))), None),
            (replace(q,batch_view=replace(d,slot_mapping=SlotMapping(ints((2,5)),ints((0,1))))), None),
            (replace(q,causal=False), None),
            (replace(q,value_pool_view=q.value_pool_view.to(torch.float16)), None),
            (replace(q,value_pool_view=q.value_pool_view.transpose(1,2).contiguous().transpose(1,2)), None),
            (q, "prefill"),
            (fixture(n=17,q=5), None),
        )
        for bad,phase in cases:
            with self.subTest(case=phase), self.assertRaises((ValueError,KVUnsupportedError)):
                self.d.execute(bad,phase=phase)
            self.assertFalse(self.d._engine_invoked)
        self.op.assert_not_called()


    def test_real_coordinator_pins_and_rejects_stale_before_dispatch(self):
        registry=default_paged_registry(load_cuda=False)
        registry.register(PagedProviderBundle(
            name=NAME,attention_backend=self.backend,kv_kernel_backend=TorchPagedKVKernelBackend()))
        with mock.patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=self.backend):
            rt=PagedKVRuntime(layer_count=1,num_query_heads=32,num_kv_heads=8,
                head_dim=128,page_count=8,page_size=16,device="cpu",dtype=torch.bfloat16,
                policy=KVPolicy(attention_backend=NAME),prefill_backend="gather_sdpa_prefill",
                provider_registry=registry)
        with rt:
            def zeros(n,h):
                return torch.zeros(n,h,128,dtype=torch.bfloat16,device="cpu")
            states=tuple(rt.create_request(64) for _ in range(2))
            for state,n in zip(states,(16,34)):
                rt.append((state,),0,zeros(n,8),zeros(n,8),(n,))
                pre=rt.attend((state,),0,zeros(n,32),(n,),phase="prefill")
                self.assertEqual(pre.output.shape,(n,32,128))
            rt.append(states,0,zeros(2,8),zeros(2,8),(1,1))
            handles=states[0].block_table.handles
            real=handles[0]
            stale=copy(real)
            stale.generation+=1
            handles[0]=stale
            try:
                with self.assertRaisesRegex(KVLifecycleError,"stale PageHandle"):
                    rt.attend(states,0,zeros(2,32),(1,1),
                              query_positions=((16,),(34,)),phase="decode")
                self.op.assert_not_called()
            finally:
                handles[0]=real
            out=rt.attend(states,0,zeros(2,32),(1,1),
                          query_positions=((16,),(34,)),phase="decode")
            self.op.assert_called_once()
            self.assertEqual(out.provider_metrics["selected_pin_count"],5)
            self.assertTrue(out.provider_metrics["attention_fence_id"])
            for state in states:
                rt.release(state)
            self.assertEqual(rt.page_pool.allocated_pages,0)
