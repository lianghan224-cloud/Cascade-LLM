"""No GPU or installed vLLM: logical/physical operand wiring is not operator qualification."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16,Flash2PagedBF16Research
from layer_streaming.attention.paged.flash2_physical import Flash2PagedResearchPlan,verify_build,verify_operator,_SCHEMA
from layer_streaming.attention.paged.workspace import PagedWorkspaceShape
from layer_streaming.kv.errors import KVUnsupportedError

PLAN=Flash2PagedResearchPlan(1,(6,2,24),32,17,1025,513,1<<28)
def vector(seq):return torch.tensor(seq,dtype=torch.int32)

def make(plan,qlens=(4,3,1)):
    h,k,d=plan.geometry;p=plan.page_size
    lengths=(p+2,11,1)
    tables=((2,0),(3,),(1,))
    g=torch.Generator().manual_seed(8271)
    rand=lambda sz:torch.randn(sz,generator=g).bfloat16()
    # Invalid tail remains NaN; independent logical K,V are NOT assembled from the page table.
    K=torch.full((4,k,p,d),float("nan"),dtype=torch.bfloat16);V=K.clone()
    Q=rand((sum(qlens),h,d));gold=[];qptr=[0];bp=[0];flat=[];logical=[];valid=[];pos=[]
    for n,t,ids in zip(lengths,qlens,tables):
        kk,vv=rand((n,k,d)),rand((n,k,d));start=qptr[-1];qptr.append(start+t)
        for i,page in enumerate(ids):
            chunk=slice(i*p,min((i+1)*p,n));m=chunk.stop-chunk.start
            K[page,:,:m]=kk[chunk].transpose(0,1);V[page,:,:m]=vv[chunk].transpose(0,1)
            logical.append(i);valid.append(m)
        flat.extend(ids);bp.append(len(flat));pos.extend(range(n-t,n))
        for j in range(t):
            visible=n-t+j+1
            def head(a):
                index=a//(h//k)
                score=(kk[:visible,index].double()@Q[start+j,a].double())*(d**-.5)
                return score.softmax(0)@vv[:visible,index].double()
            gold.append(torch.stack([head(a) for a in range(h)]))
    b=NS(batch_size=3,host_sequence_lengths=lengths,host_query_lengths=qlens,sequence_lengths=vector(lengths),query_lengths=vector(qlens),
         block_table_indptr=vector(bp),flat_block_table=vector(flat),flat_logical_block_ids=vector(logical),
         flat_page_valid_tokens=vector(valid),query_indptr=vector(qptr),query_positions=vector(pos))
    r=NS(batch_view=b,query=Q,key_pool_view=K,value_pool_view=V,flat_block_table=b.flat_block_table,block_table_indptr=b.block_table_indptr,
        logical_block_ids=b.flat_logical_block_ids,page_valid_tokens=b.flat_page_valid_tokens,query_indptr=b.query_indptr,
        query_positions=b.query_positions,sequence_lengths=b.sequence_lengths,num_query_heads=h,num_kv_heads=k,head_dim=d,page_size=p,
        selected_pages=NS(selection_name="dense",exact=True),causal=True,return_logsumexp=False,softmax_scale=d**-.5,
        kv_dtype="bf16",output_dtype="bf16")
    return r,torch.stack(gold).bfloat16()

class DirectPagedPhysicalTest(unittest.TestCase):
    def test_bound_ragged_operand_zero_copy_and_numerical_oracle(self):
        for geom in ((6,2,24),(3,3,16),(5,1,32)):
            plan=replace(PLAN,geometry=geom);f=Flash2PagedBF16Research(plan);r,gold=make(plan)
            rows=f.prepare_rows(r,"prefill");calls=[]
            def cpu_operator(**kw):
                q,k,v,o=map(kw.get,("q","k","v","out"));tab=kw["block_table"];n=kw["seqused_k"].item()
                self.assertEqual(k.untyped_storage().data_ptr(),r.key_pool_view.untyped_storage().data_ptr())
                self.assertEqual(v.untyped_storage().data_ptr(),r.value_pool_view.untyped_storage().data_ptr())
                self.assertEqual((tab.dtype,kw["cu_seqlens_q"].tolist(),kw["fa_version"]),(torch.int32,[0,len(q)],2))
                calls.append((len(q),n))
                rk=k[tab[0].long()].flatten(0,1)[:n].repeat_interleave(geom[0]//geom[1],1).double()
                rv=v[tab[0].long()].flatten(0,1)[:n].repeat_interleave(geom[0]//geom[1],1).double()
                scores=torch.einsum("thd,shd->ths",q.double(),rk)*kw["softmax_scale"]
                mask=torch.arange(n)[None,:]>torch.arange(n-len(q),n)[:,None]
                o.copy_(torch.einsum("ths,shd->thd",scores.masked_fill(mask[:,None],-torch.inf).softmax(-1),rv))
            out=f._launch_rows(r,rows,cpu_operator)
            self.assertEqual(calls,[(4,34),(3,11),(1,1)])
            torch.testing.assert_close(out,gold,atol=0,rtol=0)

    def test_strict_shape_evidence_vs_private_plan_and_writer(self):
        shape=PagedWorkspaceShape(17,1025,6,2,24,32,"bf16",2,max_query_length=513)
        f=Flash2PagedBF16Research(PLAN)
        self.assertEqual(f.estimate_workspace_shape(shape).bytes,PLAN.workspace_bytes)
        with self.assertRaises(KVUnsupportedError):Flash2PagedBF16().estimate_workspace_shape(shape)
        self.assertEqual(PLAN.registry().list(),(f.name,))
        self.assertIs(PLAN.registry().get(f.name).attention_backend.plan,PLAN)
        with self.assertRaisesRegex(KVUnsupportedError,"writer"):replace(PLAN,page_size=48).registry()
        for changes in ({"max_query_length":514},{"batch_size":18},{"dtype_bytes":4},{"dtype":"fp16"},{"max_sequence_length":1026}):
            with self.subTest(changes=changes), self.assertRaises(KVUnsupportedError): f.estimate_workspace_shape(replace(shape,**changes))
        for changes in ({"workspace_bytes":PLAN.workspace_bound(17,513,1025)-1},{"geometry":(7,2,24)},{"page_size":15},
                        {"geometry":(6,2,257)},{"max_batch_requests":True},{"max_visible_length":2**32}):
            with self.subTest(changes=changes), self.assertRaises(KVUnsupportedError):replace(PLAN,**changes)

    def test_phase_layout_scale_and_tail_fail_before_operator(self):
        f=Flash2PagedBF16Research(PLAN)
        for mut in (lambda r:setattr(r,"softmax_scale",float('nan')),lambda r:setattr(r,"output_dtype","fp32"),
                    lambda r:setattr(r,"key_pool_view",r.key_pool_view.transpose(2,3).contiguous().transpose(2,3)),
                    lambda r:r.page_valid_tokens.__setitem__(1,1), lambda r:r.flat_block_table.__setitem__(1,2),
                    lambda r:setattr(r,"query",torch.zeros(r.query.numel()+1,dtype=torch.bfloat16)[1:].reshape_as(r.query)),
                    lambda r:setattr(r,"query",r.query.transpose(1,2).contiguous().transpose(1,2))):
            r,_=make(PLAN); mut(r)
            with self.assertRaises((KVUnsupportedError,ValueError)): f.prepare_rows(r,"prefill")
        r,_=make(PLAN)
        with self.assertRaises((KVUnsupportedError,ValueError)): f.prepare_rows(r,"decode")
        with patch('torch.cuda.get_device_capability',side_effect=AssertionError("unexpected device query")):
            with self.assertRaises(KVUnsupportedError):f._check_device(torch.device("cuda:2"))
            with self.assertRaises(KVUnsupportedError):f._check_device(torch.device("cpu"))

    def test_no_previous_row_table_during_next_index_cast(self):
        # The bound counts a single live row table, not two equally long tables.
        import weakref
        f=Flash2PagedBF16Research(PLAN);r,_=make(PLAN)
        rows=f.prepare_rows(r,"prefill");last=[];calls=[]
        r.flat_block_table=r.flat_block_table.long()
        orig=torch.Tensor.to
        def checked_cast(t,*a,**k):
            if t.dtype==torch.int64 and t.untyped_storage().data_ptr()==r.flat_block_table.untyped_storage().data_ptr():
                calls.append(t.numel())
                if last:self.assertIsNone(last[-1]())
            return orig(t,*a,**k)
        def mock_leaf(**kw): last.append(weakref.ref(kw["block_table"]))
        with patch.object(torch.Tensor,"to",checked_cast): f._launch_rows(r,rows,mock_leaf)
        self.assertEqual(calls,[2,1,1])

    def test_pinned_build_and_cuda_operator_schema(self):
        verify_build("0.10.1","2.7.1+cu126","12.6");verify_build("0.10.1","2.7.1+cu128","12.8")
        for args in (("0.10.2","2.7.1+cu126","12.6"),("0.10.1","2.7.1+cu126","12.8"),("0.10.1","2.8.0+cpu",None)):
            with self.assertRaises(KVUnsupportedError):verify_build(*args)
        def leaf(): raise AssertionError("operator must not execute in CPU ABI tests")
        leaf._schema=torch._C.parse_schema(_SCHEMA)
        with patch('torch._C._dispatch_has_kernel_for_dispatch_key',return_value=True):
            self.assertIs(verify_operator(leaf),leaf)
        with patch('torch._C._dispatch_has_kernel_for_dispatch_key',return_value=False),self.assertRaises(KVUnsupportedError):
            verify_operator(leaf)
        leaf._schema=str(leaf._schema).replace('int max_seqlen_q','bool max_seqlen_q')
        with self.assertRaises(KVUnsupportedError):verify_operator(leaf)
