"""CPU physical page adapter checks. Injected leaf is *not* CUDA/SM numerical qualification."""
import math
import unittest
from dataclasses import replace
from itertools import accumulate
from unittest.mock import patch
import numpy as np
import torch
from layer_streaming.attention.paged import default_paged_registry
from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16,Flash2PagedBF16Research,Flash2PagedResearchPlan
from layer_streaming.attention.paged.workspace import PagedWorkspaceShape
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping
from layer_streaming.kv.errors import KVUnsupportedError


def real_request(geometry,p,queries=(1,3,5),seqs=None):
    h,k,d=geometry
    seqs=seqs or (p+1,2*p+3,7)
    counts=[(s+p-1)//p for s in seqs];ptr=list(accumulate((0,*counts)))
    gen=torch.Generator().manual_seed(11487+h+d+k+p+sum(seqs))
    npage=ptr[-1]+4;physical=torch.randperm(npage,generator=gen).tolist()[:ptr[-1]]
    # Layer-major stride: physical pages need not be contiguous within the backing allocation.
    base=torch.full((2,npage,2,k,p,d),float('nan'),dtype=torch.bfloat16)
    K=base[0,:,1];V=base[1,:,1];raw=[]
    for rid,s in enumerate(seqs):
        kk=torch.randn(s,k,d,generator=gen).bfloat16();vv=(torch.randn(s,k,d,generator=gen)+rid*0.8+torch.arange(k).view(1,k,1)*.9).bfloat16();raw.append((kk,vv))
        for j,slot in enumerate(physical[ptr[rid]:ptr[rid+1]]):
            kl=kk[j*p:(j+1)*p];vl=vv[j*p:(j+1)*p]
            K[slot,:,:len(kl)]=kl.transpose(0,1)
            V[slot,:,:len(vl)]=vl.transpose(0,1)
    ii=lambda x:torch.tensor(list(x),dtype=torch.int32)
    pos=[z for n,m in zip(seqs,queries) for z in range(n-m,n)]
    valid=[min(p,n-j*p) for n,c in zip(seqs,counts) for j in range(c)]
    batch=PagedBatchView(request_ids=tuple(range(41,41+len(seqs))),query_indptr=ii(accumulate((0,*queries))),
          block_table_indptr=ii(ptr),flat_block_table=ii(physical),flat_logical_block_ids=ii(j for c in counts for j in range(c)),
          flat_page_valid_tokens=ii(valid),sequence_lengths=ii(seqs),query_lengths=ii(queries),
          tail_valid_tokens=ii((n-1)%p+1 for n in seqs),slot_mapping=SlotMapping(ii([]),ii([])),
          query_positions=ii(pos),page_size=p,layer=0,host_query_lengths=tuple(queries),host_sequence_lengths=tuple(seqs))
    selected=SelectedPageView(flat_page_ids=batch.flat_block_table,block_table_indptr=batch.block_table_indptr,
            logical_block_ids=batch.flat_logical_block_ids,page_valid_tokens=batch.flat_page_valid_tokens,selection_name='dense',exact=True,metadata={})
    q=torch.randn(sum(queries),h,d,generator=gen).bfloat16()
    request=PagedAttentionInput(query=q,key_pool_view=K,value_pool_view=V,batch_view=batch,page_size=p,num_query_heads=h,
        num_kv_heads=k,head_dim=d,softmax_scale=d**-.5,causal=True,kv_dtype='bf16',output_dtype='bf16',selected_pages=selected)
    request.validate()
    return request,raw


class IndependentFlashPhysical(unittest.TestCase):
    def test_real_paged_rows_strided_no_copy_to_leaf_n3_vs_fp64_mqa_mha_gqa(self):
        for geometry,p in (((6,2,24),16),((3,3,64),32),((5,1,8),32)):
            with self.subTest(geometry=geometry,p=p):
                h,k,d=geometry
                plan=Flash2PagedResearchPlan(0,geometry,p,3,96,7,8<<20)
                b=Flash2PagedBF16Research(plan);req,raw=real_request(geometry,p)
                rows=b.prepare_rows(req,'prefill')
                shape=PagedWorkspaceShape(3,max(req.batch_view.host_sequence_lengths),h,k,d,p,'bf16',2,max_query_length=5)
                self.assertEqual(b.estimate_workspace_shape(shape).bytes,b.estimate_workspace(req).bytes)
                self.assertFalse(b.estimate_workspace(req).contains_full_kv)
                with self.assertRaises((ValueError,KVUnsupportedError)):Flash2PagedBF16().prepare_rows(req,'prefill')
                self.assertNotIn(b.name,default_paged_registry().list())
                with patch('layer_streaming.attention.paged.flash2_bf16.flash2_kernel',side_effect=AssertionError('cannot load operator on CPU')):
                    with self.assertRaises((ValueError,KVUnsupportedError)):b.prefill(req)
                calls=[]
                def leaf(**kw):
                    # Implements the *operator* ABI here: page x token x KVhead x D.
                    qq,kk,vv,out=(kw[x] for x in ('q','k','v','out'))
                    self.assertEqual((kk.data_ptr(),vv.data_ptr()),(req.key_pool_view.data_ptr(),req.value_pool_view.data_ptr()))
                    self.assertEqual(kk.stride(),req.key_pool_view.transpose(1,2).stride())
                    n=kw['max_seqlen_k'];q=kw['max_seqlen_q'];idx=kw['block_table'][0].long()
                    self.assertEqual((kw['fa_version'],kw['causal'],kw['window_size'],kw['cu_seqlens_q'].tolist(),kw['seqused_k'].tolist()),
                                     (2,True,(-1,-1),[0,q],[n]))
                    K=kk[idx].reshape(-1,k,d)[:n].float().repeat_interleave(h//k,1)
                    V=vv[idx].reshape(-1,k,d)[:n].float().repeat_interleave(h//k,1)
                    for j in range(q):
                        end=n-q+j+1
                        weights=torch.einsum('hd,shd->hs',qq[j].float(),K[:end])*kw['softmax_scale']
                        out[j].copy_(torch.einsum('hs,shd->hd',weights.softmax(-1),V[:end]))
                    calls.append(tuple(idx.tolist()))
                out=b._launch_rows(req,rows,leaf)
                self.assertEqual(calls,[tuple(req.flat_block_table[left:right].tolist()) for _,_,left,right,_ in rows])
                errors=[]
                for i,(start,end,_,_,seq) in enumerate(rows):
                    K=raw[i][0].double().numpy();V=raw[i][1].double().numpy();q=end-start
                    for j in range(q):
                        n=seq-q+j+1
                        for head in range(h):
                            group=head//(h//k);score=K[:n,group]@req.query[start+j,head].double().numpy()/math.sqrt(d)
                            w=np.exp(score-np.max(score));gold=w@V[:n,group]/w.sum()
                            errors.extend(abs(out[start+j,head].double().numpy()-gold))
                self.assertTrue(np.isfinite(errors).all());self.assertLess(max(errors),.018)

    def test_q1_suffix_phase_and_abi_shape_workspace_negatives(self):
        geo=(6,2,24);plan=Flash2PagedResearchPlan(0,geo,16,3,96,7,8<<20);b=Flash2PagedBF16Research(plan)
        req,_=real_request(geo,16,queries=(1,1,1))
        self.assertEqual(b.prepare_rows(req,'prefill'),b.prepare_rows(req,'decode'))
        q1,_=real_request(geo,16,queries=(1,),seqs=(1,))
        self.assertEqual(len(b.prepare_rows(q1,'prefill')),1)
        with self.assertRaises((ValueError,KVUnsupportedError)):b.prepare_rows(q1,'decode')
        exact=plan.workspace_bound(3,7,96)
        self.assertEqual(replace(plan,workspace_bytes=exact).workspace_bytes,exact)
        with self.assertRaises((ValueError,KVUnsupportedError)):replace(plan,workspace_bytes=exact-1)
        shape=PagedWorkspaceShape(3,96,*geo,16,'bf16',2,max_query_length=7)
        for bad in (replace(shape,max_query_length=8),replace(shape,max_sequence_length=97),replace(shape,dtype_bytes=4),replace(shape,head_dim=32)):
            with self.assertRaises((ValueError,KVUnsupportedError)):b.estimate_workspace_shape(bad)
        q=req.query
        for bad in (replace(req,softmax_scale=float('nan')),replace(req,output_dtype='fp32'),replace(req,
                    query=torch.stack([q,q],dim=-1)[...,0]),replace(req,selected_pages=replace(req.selected_pages,flat_page_ids=req.flat_block_table.flip(0)))):
            with self.assertRaises((ValueError,KVUnsupportedError)):b.prepare_rows(bad,'decode')

    def test_legacy_scope_private_writer_intersection_and_direct_operator_abi(self):
        from layer_streaming.attention.paged import flash2_bf16 as impl
        from layer_streaming.attention.paged.flash2_physical import verify_build,verify_operator
        geo=(5,1,8)
        private=Flash2PagedResearchPlan(0,geo,32,3,96,7,8<<20)
        actual=private.registry().get(Flash2PagedBF16Research.name)
        self.assertIsInstance(actual.attention_backend,Flash2PagedBF16Research)
        self.assertIs(actual.attention_backend.plan,private)
        with self.assertRaises((ValueError,KVUnsupportedError)):replace(private,page_size=48).registry()
        for v,t,c in (('0.10.2','2.7.1+cu126','12.6'),('0.10.1','2.7.1+cu126','12.8'),('0.10.1','2.4.1+cu121','12.1')):
            with self.assertRaises(KVUnsupportedError):verify_build(v,t,c)
        with self.assertRaises(KVUnsupportedError):verify_operator(torch.ops.aten.add.Tensor)
        req,_=real_request((32,8,128),16,queries=(1,1,1))
        self.assertEqual(len(Flash2PagedBF16().prepare_rows(req,'prefill')),3)
        q=torch.zeros(1,5,8,dtype=torch.bfloat16);kv=torch.empty(8,32,1,8,dtype=torch.bfloat16)
        oo=q.clone();ptr=torch.tensor([0,1],dtype=torch.int32);used=torch.tensor([17],dtype=torch.int32)
        tab=torch.tensor([[4]],dtype=torch.int32);calls=[]
        def op(*a):calls.append(a);a[3].fill_(3)
        impl._paged_varlen(op=op,q=q,k=kv,v=kv,out=oo,cu_seqlens_q=ptr,max_seqlen_q=1,seqused_k=used,
                          max_seqlen_k=17,causal=True,block_table=tab,fa_version=2,softmax_scale=.25,window_size=(-1,-1))
        self.assertEqual(len(calls),1);args=calls[0]
        self.assertEqual(len(args),21)
        for i,t in ((0,q),(1,kv),(2,kv),(3,oo),(4,ptr),(6,used),(8,tab)):self.assertIs(args[i],t)
        self.assertEqual(args[5].tolist(),[0,0])
        self.assertEqual(tuple(args[10:]),(1,17,0.,.25,False,True,-1,-1,0.,False,None))
        self.assertTrue(bool((oo==3).all()))
