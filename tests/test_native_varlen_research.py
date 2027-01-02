"""CPU descriptor, physical operand and dispatcher contracts; never GPU qualification."""
import math
from contextlib import ExitStack
from dataclasses import replace
from itertools import accumulate
from unittest import TestCase, mock

import torch
from layer_streaming.attention.paged import native_varlen_research as v
from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.native_flash_sdpa_b2_pack import prepare_lookup_torch, pack_torch_operands, workspace_requirement
from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.slot_mapping import SlotMapping
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.errors import KVUnsupportedError


def plan(**changes):
    args=dict(device_index=0,geometry=(6,2,16),page_size=16,max_batch_requests=9,
              max_visible_length=64,workspace_bytes=4<<20)
    return v.NativeVarlenResearchPlan(v.AttentionTarget("sm89"),**dict(args,**changes))


def request(sizes,geometry=(6,2,16),p=16):
    h,k,d=geometry
    n=len(sizes)
    i=lambda x: torch.tensor(x,dtype=torch.int32)
    counts=[(s+p-1)//p for s in sizes]
    total=sum(counts)
    ids=tuple(reversed(range(total)))
    logical=tuple(j for c in counts for j in range(c))
    valid=tuple(min(p,s-j*p) for s,c in zip(sizes,counts) for j in range(c))
    host=(1,)*n
    b=PagedBatchView(tuple(range(n)),i(list(range(n+1))),i(list(accumulate((0,*counts)))),i(ids),i(logical),i(valid),
        i(sizes),i(host),i([(s-1)%p+1 for s in sizes]),SlotMapping(i(()),i(())),i([s-1 for s in sizes]),p,0,
        host_query_lengths=host,host_sequence_lengths=tuple(sizes))
    selected=SelectedPageView(b.flat_block_table,b.block_table_indptr,b.flat_logical_block_ids,b.flat_page_valid_tokens,"dense",True,{})
    g=torch.Generator().manual_seed(77)
    key,val=(torch.randn(total,k,p,d,generator=g).bfloat16() for _ in range(2))
    for j,count in zip(ids,valid):
        key[j,:,count:]=float("nan")
        val[j,:,count:]=float("nan")
    q=torch.randn(n,h,d,generator=g).bfloat16()
    return PagedAttentionInput(q,key,val,b,p,h,k,d,1/math.sqrt(d),True,"bf16","bf16",selected)


class VarlenCore(TestCase):
    def test_physical_gather_different_widths_geometry_and_page(self):
        for n in (1,2,3,4,5,7,9):
            for h,k,d,p in ((6,2,16,4),(4,4,32,8),(3,1,8,16)):
                sizes=tuple(2+(r*3+p)%(2*p+1) for r in range(n))
                req=request(sizes,(h,k,d),p)
                raw=prepare_lookup_torch(req,expected_device="cpu",host_abi_type=PagedAttentionInput,
                    rows=n,max_visible=max(sizes),geometry=(h,k,d),page_size=p,workspace_bytes=8<<20)
                (_,keys,values,cq,ck,mq,mk),metrics=pack_torch_operands(req,raw)
                self.assertEqual(keys.shape,(sum(sizes),h,d))
                self.assertEqual((cq.tolist(),ck.tolist(),mq,mk),(list(range(n+1)),list(accumulate((0,*sizes))),1,max(sizes)))
                self.assertEqual(metrics["repeated_kv_payload_bytes"],4*sum(sizes)*h*d)
                ptr=req.batch_view.block_table_indptr.tolist()
                pages=req.batch_view.flat_block_table.tolist()
                for row,s in enumerate(sizes):
                    for t in range(s):
                        page=pages[ptr[row]+t//p]
                        for source,actual in ((req.key_pool_view,keys),(req.value_pool_view,values)):
                            reference=source[page,:,t%p,:].repeat_interleave(h//k,dim=0)
                            self.assertTrue(torch.equal(actual[raw.k_indptr[row]+t],reference))

    def test_before_alloc_budget(self):
        req=request((16,17,32))
        cost=workspace_requirement((16,17,32),(6,2,16),16)
        with mock.patch.object(torch,"cat",side_effect=AssertionError("allocated before reservation")):
            with self.assertRaisesRegex(ValueError,"budget"):
                prepare_lookup_torch(req,expected_device="cpu",host_abi_type=PagedAttentionInput,
                    rows=3,max_visible=64,geometry=(6,2,16),page_size=16,workspace_bytes=cost-1)
        self.assertEqual(workspace_requirement((32,), (6,2,16),16,replicas=9),
                         workspace_requirement((32,)*9,(6,2,16),16))
        with self.assertRaisesRegex(ValueError,"budget"):
            plan(workspace_bytes=workspace_requirement((64,)*9,(6,2,16),16)-1)

    def test_profile_scope_no_default_and_no_live_cuda(self):
        p=plan()
        reg=p.registry();b=reg.get(v.NAME).attention_backend
        self.assertNotIn(v.NAME,default_paged_registry().list())
        self.assertEqual(b.decode_widths,range(1,10))
        self.assertEqual(b.capability().qualification_status,"experimental")
        self.assertGreater(b.prefill_workspace_bytes,0)
        p.verify_registry(reg,v.NAME,v.PREFILL)
        with self.assertRaises(ValueError): plan().verify_registry(reg,v.NAME,v.PREFILL)
        with self.assertRaises(KVUnsupportedError): p.check_ordinal("cpu")
        with self.assertRaises(KVUnsupportedError): p.check_ordinal("cuda:1")
        with self.assertRaisesRegex(ValueError,"Prefill or KV writer"): plan(page_size=8).registry()
        b.workspace_bytes+=1
        with self.assertRaises(KVUnsupportedError): p.verify_registry(reg,v.NAME,v.PREFILL)

    def test_plan_rejects_unsupported_geometry_or_extent(self):
        for geom in ((5,2,32),(3,4,32),(3,1,7),(3,1,264),(True,1,16),(1,-1,16)):
            with self.subTest(geom=geom),self.assertRaises(ValueError): plan(geometry=geom)
        for change in (dict(max_batch_requests=True),dict(max_prefill_tokens=65),dict(max_visible_length=1),
                       dict(max_batch_requests=2**31-1),dict(max_visible_length=2**30)):
            with self.assertRaises(ValueError): plan(**change)

    def test_dispatcher_invokes_one_physical_op_no_wrong_row_and_no_replay(self):
        p=plan()
        d=PagedAttentionDispatcher(p.registry(),v.NAME,prefill_provider_name=v.PREFILL)
        req=request((3,18,32))
        with ExitStack() as st:
            st.enter_context(mock.patch.object(v.NativeVarlenResearchPlan,"check_ordinal"))
            st.enter_context(mock.patch.object(v.NativeVarlenResearchBackend,"admit_stream"))
            st.enter_context(mock.patch("layer_streaming.attention.paged.dispatcher.detected_architecture",return_value="sm89"))
            op=st.enter_context(mock.patch.object(v.abi,"native_varlen_flash_op")).return_value
            op.side_effect=lambda q,*args,**kw:(q.clone(),None,None,None,None)
            out=d.execute(req)
            self.assertEqual(op.call_count,1)
            self.assertEqual(d.last_decision["native_op"],v.abi.VARLEN_OP)
            self.assertEqual(out.provider_metrics["actual_attention_provider"],v.NAME)
            self.assertEqual(out.provider_metrics["attention_batch_size"],3)
            self.assertEqual(out.provider_metrics["attention_operator_calls"],1)
            op.side_effect=RuntimeError("native failed")
            with self.assertRaisesRegex(RuntimeError,"native failed"):d.execute(req)
            self.assertEqual(op.call_count,2)
            self.assertEqual(d.routing_summary()["fallback_calls"],0)
            bad=replace(req,selected_pages=replace(req.selected_pages,flat_page_ids=torch.zeros_like(req.flat_block_table)))
            with self.assertRaises(ValueError):d.execute(bad)
            self.assertEqual(op.call_count,2)

    def test_fifo_resize_does_not_choose_dense_for_one(self):
        p=plan(max_batch_requests=5,max_prefill_tokens=12)
        b=p.registry().get(v.NAME).attention_backend
        self.assertEqual(b.max_full_prefill,12)
        for n in range(1,6):
            self.assertEqual(b.decode_route(request((4,)*n)),(v.TICK,v.abi.VARLEN_OP))
