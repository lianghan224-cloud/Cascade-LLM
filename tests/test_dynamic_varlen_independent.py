"""Independent CPU acceptance of the parametric varlen research data path. Never a GPU receipt."""
from dataclasses import replace
from itertools import accumulate
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged import native_flash_sdpa_b2_pack as pack
from layer_streaming.kv.batch_state import PagedBatchView
from layer_streaming.kv.page_view import SelectedPageView
from layer_streaming.kv.slot_mapping import SlotMapping


def ints(v):
    return torch.as_tensor(v, dtype=torch.int32, device="cpu")


def make_case(n, geom=(4,2,16), p=4, seed=37, lengths=None):
    """Keep an independent logical model; never derive reference from the packed output."""
    h,hk,d=geom
    sizes=list(lengths) if lengths is not None else [2,p+1,2*p,p,3*p-1,2*p+1,p+2,p-1,3*p+1][:n]
    assert len(sizes)==n and min(sizes)>=2
    rng=np.random.default_rng(seed)
    def tensor(shape):
        return torch.tensor(rng.normal(size=shape),device="cpu").bfloat16()
    q=tensor((n,h,d))
    # The nontrivial id order is NOT a physical page number.
    ids=tuple(int(x) for x in rng.permutation(np.arange(n)*7+13))
    counts=[(s+p-1)//p for s in sizes]; ptr=list(accumulate([0,*counts]))
    capacity=ptr[-1]+3
    phys=[int(x) for x in rng.permutation(capacity)[:ptr[-1]]]
    tails=tuple((s-1)%p+1 for s in sizes)
    logical=[];valid=[]; underlying=[]
    pools=[torch.full((capacity,hk,p,d),float("nan"),device="cpu",dtype=torch.bfloat16) for _ in range(2)]
    for i,(s,count) in enumerate(zip(sizes,counts)):
        real=[tensor((s,hk,d)) for _ in range(2)]; underlying.append(real)
        for j in range(count):
            kept=min(s-p*j,p); page=phys[ptr[i]+j]
            logical.append(j);valid.append(kept)
            for x,a in zip(real,pools):
                a[page,:,:kept].copy_(x[p*j:p*j+kept].transpose(0,1))
    batch=PagedBatchView(ids,ints(list(range(n+1))),ints(ptr),ints(phys),ints(logical),
             ints(valid),ints(sizes),ints([1]*n),ints(tails),
             SlotMapping(ints(()),ints(())),ints([x-1 for x in sizes]),p,0,
             host_query_lengths=(1,)*n,host_sequence_lengths=tuple(sizes))
    sel=SelectedPageView(batch.flat_block_table,batch.block_table_indptr,batch.flat_logical_block_ids,
             batch.flat_page_valid_tokens,"dense",True,{})
    req=PagedAttentionInput(q,pools[0],pools[1],batch,p,h,hk,d,1/math.sqrt(d),True,"bf16","bf16",sel)
    return req,underlying


def known_bytes(req):
    sizes=req.batch_view.host_sequence_lengths
    # Two materialized BF16 pools, one int64 source-row lookup, q/k int32 prefix vectors.
    s=sum(sizes); n=len(sizes); h=req.num_query_heads; d=req.head_dim
    return 2*s*h*d*2 + s*h*8 + 2*(n+1)*4


def budget(req):
    # Independently count max metadata conversions, output/LSE and fixed scratch allowance.
    sizes=req.batch_view.host_sequence_lengths
    n=len(sizes);p=req.page_size;h=req.num_query_heads;d=req.head_dim
    pages=sum((s+p-1)//p for s in sizes)
    return known_bytes(req)+16*(9*n+3+6*pages)+n*h*(2*d+128*4)+65536


def prepare(req,**overrides):
    bv=req.batch_view
    kwargs=dict(rows=len(bv.request_ids),max_visible=max(bv.host_sequence_lengths),
                geometry=(req.num_query_heads,req.num_kv_heads,req.head_dim),
                page_size=req.page_size,workspace_bytes=budget(req))
    kwargs.update(overrides)
    return pack.prepare_lookup_torch(req,expected_device="cpu",host_abi_type=PagedAttentionInput,**kwargs)


def logical_ref(q,sequence,wrong_group=False):
    # Intentionally do not import or call production SDPA, packing/indexing or an HF module.
    h,d=q.shape;k,v=(x.float().numpy().astype("float64") for x in sequence)
    hk=k.shape[1]; a=q.float().numpy().astype("float64"); result=[]
    for j in range(h):
        g=(j//(h//hk) + int(wrong_group))%hk
        z=(k[:,g,:]@a[j])/math.sqrt(d); weight=np.exp(z-z.max()); weight/=weight.sum()
        result.append(weight@v[:,g,:])
    return np.array(result)


def packed_output(q,k,v,k_cu):
    """Independent batched Torch CPU consumer, one q token for each unpadded segment."""
    outs=[]
    bounds=k_cu.tolist()
    for row,(a,b) in enumerate(zip(bounds,bounds[1:])):
        scores=torch.einsum("hd,thd->ht",q[row].double(),k[a:b].double())/math.sqrt(q.shape[-1])
        outs.append(torch.einsum("ht,thd->hd",scores.softmax(-1),v[a:b].double()))
    return torch.stack(outs).numpy()


class DynamicPackIndependent(unittest.TestCase):
    def test_ragged_n1_n3_n5_n7_n9_numerics_vs_independent_fp64(self):
        # Geometry and page combinations are test inputs; there is exactly one pack function.
        for n in (1,3,5,7,9):
            for geom,p in (((4,2,16),4),((4,4,32),8),((6,2,64),16)):
                with self.subTest(width=n,geometry=geom,page=p):
                    req,orig=make_case(n,geom,p)
                    lookup=prepare(req)
                    (q,k,v,qcu,kcu,maxq,maxk),m=pack.pack_torch_operands(req,lookup)
                    s=req.batch_view.host_sequence_lengths
                    self.assertEqual((maxq,maxk),(1,max(s)))
                    self.assertEqual((qcu.dtype,kcu.dtype),(torch.int32,torch.int32))
                    self.assertEqual(qcu.tolist(),list(range(n+1)))
                    self.assertEqual(kcu.tolist(),list(accumulate((0,*s))))
                    self.assertEqual(tuple(k.shape),(sum(s),geom[0],geom[2]))
                    self.assertEqual(v.shape,k.shape)
                    self.assertEqual(m["known_packing_bytes"],known_bytes(req))
                    got=packed_output(q,k,v,kcu); gold=np.stack([logical_ref(x,row) for x,row in zip(q,orig)])
                    np.testing.assert_allclose(got,gold,rtol=1e-11,atol=1e-11)
                    wrong=np.stack([logical_ref(x,row,True) for x,row in zip(q,orig)])
                    self.assertGreater(float(np.max(np.abs(got-wrong))),.05)
                    self.assertTrue(torch.isfinite(k).all().item() and torch.isfinite(v).all().item())

    def test_actual_payload_not_padding_and_one_byte_budget_boundary(self):
        req,_=make_case(5, lengths=(2,3,4,5,129))
        limit=known_bytes(req)
        self.assertLess(limit,2*5*129*4*16*2+5*129*4*8+48)
        total=budget(req)
        got=prepare(req,workspace_bytes=total)
        self.assertEqual(got.metrics()["known_packing_bytes"],limit)
        with self.assertRaises((ValueError,RuntimeError)):
            prepare(req,workspace_bytes=total-1)

    def test_legacy_shape_keeps_byte_for_byte_operand_parity(self):
        # Old public wrapper's exact 2/4, page16, GQA 32:8, D128 remain frozen controls.
        for n in (2,4):
            req,_=make_case(n,(32,8,128),16)
            kw=dict(expected_device="cpu",host_abi_type=PagedAttentionInput,rows=n,max_visible=64)
            old=pack.prepare_lookup_torch(req,**kw)
            new=prepare(req,max_visible=64)
            self.assertEqual((old.flat,old.q_indptr,old.k_indptr),(new.flat,new.q_indptr,new.k_indptr))
            lhs,lm=pack.pack_torch_operands(req,old); rhs,rm=pack.pack_torch_operands(req,new)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(lhs[:5],rhs[:5])))
            self.assertEqual(lhs[5:],rhs[5:]);self.assertEqual(lm["known_packing_bytes"],rm["known_packing_bytes"])

    def test_metadata_mutations_reject_before_native_execution(self):
        req,_=make_case(3)
        b=req.batch_view
        phys=b.flat_block_table.clone();phys[1]=phys[0]
        valid=b.flat_page_valid_tokens.clone();valid[-1]+=1
        out_range=phys.clone();out_range[0]=req.key_pool_view.shape[0]+1
        def mapped(key,value,selected_key):
            return replace(req,batch_view=replace(b,**{key:value}),selected_pages=replace(req.selected_pages,**{selected_key:value}))
        cases=[
            lambda:replace(req,batch_view=replace(b,request_ids=(b.request_ids[0],)*3)),
            lambda:replace(req,batch_view=replace(b,sequence_lengths=b.sequence_lengths+1)),
            lambda:replace(req,batch_view=replace(b,query_positions=b.query_positions-1)),
            lambda:replace(req,batch_view=replace(b,host_query_lengths=(1,2,1))),
            lambda:mapped("flat_page_valid_tokens",valid,"page_valid_tokens"),
            lambda:replace(req,selected_pages=replace(req.selected_pages,flat_page_ids=phys)),
            lambda:mapped("flat_block_table",phys,"flat_page_ids"),
            lambda:mapped("flat_block_table",out_range,"flat_page_ids"),
            lambda:replace(req,causal=False),lambda:replace(req,return_logsumexp=True),
            lambda:replace(req,softmax_scale=.5),lambda:replace(req,value_pool_view=req.key_pool_view)]
        with patch.object(pack,"pack_torch_operands",side_effect=AssertionError("unsafe gather")) as gathered:
            for i,maker in enumerate(cases):
                with self.subTest(i=i),self.assertRaises((ValueError,RuntimeError)):
                    prepare(maker())
            gathered.assert_not_called()

    def test_geometry_row_cap_and_context_rejections(self):
        req,_=make_case(3)
        for kw in (dict(rows=4),dict(rows=True),dict(max_visible=4),dict(page_size=8),
                   dict(geometry=(6,2,16)),dict(geometry=(4,3,16)),dict(geometry=(4,2,32)),
                   dict(workspace_bytes=0),dict(workspace_bytes=True)):
            with self.subTest(kwargs=kw),self.assertRaises((ValueError,RuntimeError)):
                prepare(req,**kw)
