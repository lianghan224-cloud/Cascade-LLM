"""Bounded PV rounding: real CPU backing pages, independent FP64 and SDPA controls."""
from dataclasses import replace
import unittest
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from layer_streaming.kv.errors import KVCapacityError, KVUnsupportedError
from tests.test_tiered_dense_ragged_research import make


class OperatorTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.ops.append(str(func))
        return func(*args,**(kwargs or {}))


def evaluate(sizes,h,k,d,seed,mode,cleanup=False):
    """Full KV is only in the independent oracle, never the candidate."""
    p=16; pages=sum((s+p)//p for s in sizes)+6
    r=make(dtype=torch.bfloat16,layers=1,hot=5,logical=max(pages,10),h=h,k=k,d=d)
    plan=TieredDenseRaggedPlan("cpu",len(sizes),max(max(sizes)+1,16),32,16,8<<20,
                              allow_ragged_prefill=True,pv_weight_rounding=mode)
    rows=[]; rng=torch.Generator().manual_seed(seed)
    def rand(n,heads):return torch.randn((n,heads,d),generator=rng).to(torch.bfloat16)
    keys=[rand(s+1,k) for s in sizes]; values=[rand(s+1,k) for s in sizes]
    try:
        plan.bind(r)
        owners=[r.create_request(s+1,request_id=100+i) for i,s in enumerate(sizes)]
        for start in range(0,max(sizes),p):
            active=[i for i,s in enumerate(sizes) if s>start]
            lens=tuple(min(p,sizes[i]-start) for i in active)
            r.append(tuple(owners[i] for i in active),0,
                torch.cat([keys[i][start:start+n] for i,n in zip(active,lens)]),
                torch.cat([values[i][start:start+n] for i,n in zip(active,lens)]),lens)
        for phase,lens,lengths in (("prefill",tuple(min(3,s) for s in sizes),sizes),
                                   ("decode",(1,)*len(sizes),tuple(s+1 for s in sizes))):
            if phase=="decode":
                r.append(owners,0,torch.cat([v[-1:] for v in keys]),torch.cat([v[-1:] for v in values]),lens)
            query=rand(sum(lens),h)
            step=r.attend(owners,0,query,lens,phase=phase,return_logsumexp=True)
            m=step.provider_metrics
            assert m.get("pv_weight_rounding","fp32")==mode
            assert m["resident_working_set_pages"]==m["temporary_attention_pin_peak"]==1
            assert not m["full_kv_workspace"] and not m["full_score_matrix"]
            assert m["streamed_page_visits"]==2*sum(m["page_counts"])
            cursor=0
            for i,(n,s) in enumerate(zip(lens,lengths)):
                q=query[cursor:cursor+n].transpose(0,1).contiguous()
                K=keys[i][:s].repeat_interleave(h//k,dim=1).transpose(0,1).contiguous()
                V=values[i][:s].repeat_interleave(h//k,dim=1).transpose(0,1).contiguous()
                mask=torch.arange(s).view(1,s)<=torch.arange(s-n,s).view(n,1)
                exact=((q.double()@K.double().transpose(1,2))/d**0.5).masked_fill(~mask,float("-inf"))
                ref=exact.softmax(-1)@V.double()
                actual=step.output[cursor:cursor+n].transpose(0,1)
                trace=OperatorTrace()
                with trace:
                    flash=F.scaled_dot_product_attention(q[None],K[None],V[None],
                        attn_mask=mask if n>1 else None,dropout_p=0,is_causal=False)[0]
                control_ops=[op for op in trace.ops if "scaled_dot_product" in op]
                torch.testing.assert_close(actual.double(),ref,atol=.05,rtol=.05)
                torch.testing.assert_close(step.logsumexp[cursor:cursor+n].transpose(0,1).double(),
                                           exact.logsumexp(-1),atol=1e-5,rtol=1e-5)
                rows.append(dict(id=owners[i].request_id,phase=phase,context=s,
                    elements=actual.numel(),control_ops=control_ops,sdpa_differences=int((actual!=flash).sum()),
                    max_abs_sdpa=(actual.float()-flash.float()).abs().max().item(),
                    max_abs_fp64=(actual.double()-ref).abs().max().item(),
                    visits=m["streamed_page_visits"],workspace=m["workspace_bytes"]))
                cursor+=n
        if cleanup:
            victim=owners.pop(0); liberated=list(victim.block_table.handles)
            r.release(victim)
            assert r.page_pool.allocated_pages==sum(len(st.block_table.handles) for st in owners)
            assert r.profile_stats()["total_pin_count"]==0
            st=r.create_request(16,request_id=victim.request_id)
            v=rand(1,k)
            r.append((st,),0,v,v,(1,))
            result=r.attend((st,),0,rand(1,h),(1,),phase="prefill")
            torch.testing.assert_close(result.output,v.repeat_interleave(h//k,1),atol=0,rtol=0)
            cur=st.block_table.handles[0]
            assert any(x.page_id==cur.page_id and x.generation!=cur.generation for x in liberated)
            r.release(st)
        for st in owners:r.release(st)
        stats=r.profile_stats()
        assert stats["total_pin_count"]==0 and r.page_pool.allocated_pages==0
        return dict(mode=mode,sizes=sizes,geometry=(h,k,d),seed=seed,rows=rows,
            migration={k:stats[k] for k in ("prefetch_count","prefetch_bytes","eviction_count","eviction_bytes")})
    finally:r.close()

class BoundedBF16PV(unittest.TestCase):
    def test_actual_cold_rows_no_extra_pages(self):
        for g in ((3,3,7),(6,2,8),(4,1,16)):
            with self.subTest(geometry=g):
                a,b=[evaluate((97,65),*g,733,mode,cleanup=True) for mode in ("fp32","bf16_exp")]
                self.assertEqual(a["migration"],b["migration"])
                self.assertTrue(all(v>0 for v in b["migration"].values()))
                for old,new in zip(a["rows"],b["rows"]):
                    self.assertEqual(old["visits"],new["visits"])
                    self.assertGreater(new["workspace"],old["workspace"])

    def test_scope_rejects_wrong_dtype_policy_and_insufficient_workspace(self):
        p=TieredDenseRaggedPlan("cpu",2,64,32,16,4<<20,True)
        with make(dtype=torch.float16,layers=1) as r:
            with self.assertRaisesRegex(KVUnsupportedError,"CPU/BF16"):
                replace(p,pv_weight_rounding="bf16_exp").bind(r)
        with make(dtype=torch.bfloat16,layers=1) as r:
            with self.assertRaisesRegex(ValueError,"PV weight rounding"):
                replace(p,pv_weight_rounding="bad").bind(r)
            with self.assertRaisesRegex(KVUnsupportedError,"dense-selection"):
                replace(p,pv_weight_rounding="bf16_exp").bind_sparse(r,strategy="rgkv_ragged_research")
            scope=p.bind(r)
            baseline=scope.require_workspace((16,),True)+(16+r.num_query_heads*(r.head_dim*r.dtype.itemsize+4))*16+128
        with make(dtype=torch.bfloat16,layers=1) as r:
            with self.assertRaises(KVCapacityError):
                replace(p,pv_weight_rounding="bf16_exp",workspace_bytes=baseline).bind(r)
            self.assertEqual(r.page_pool.allocated_pages,0)

    def test_known_rounding_witness_preserves_full_denominator(self):
        # q=1, k=(0,-1/16), v=(0,1). True output=w/(1+w), w=exp(-1/16).
        # Here BF16(w)=0.9375. Rounding numerator alone must produce a
        # different final BF16 from both the unrounded PV and rounded-denominator variants.
        import math
        w=math.exp(-1/16)
        lse=math.log1p(w)
        expected={"fp32":0.484375,"bf16_exp":0.482421875}
        for mode in expected:
            with self.subTest(mode=mode), make(dtype=torch.bfloat16,layers=1,h=1,k=1,d=1) as runtime:
                plan=TieredDenseRaggedPlan("cpu",1,16,2,2,1<<20,True,pv_weight_rounding=mode)
                plan.bind(runtime)
                state=runtime.create_request(4,request_id=7)
                key=torch.tensor([0.,-1/16],dtype=torch.bfloat16).view(2,1,1)
                value=torch.tensor([0.,1.],dtype=torch.bfloat16).view(2,1,1)
                runtime.append((state,),0,key,value,(2,))
                result=runtime.attend((state,),0,torch.ones_like(key[:1]),(1,),phase="decode",return_logsumexp=True)
                self.assertEqual(result.output.item(),expected[mode])
                self.assertAlmostEqual(result.logsumexp.item(),lse,places=6)
                runtime.release(state)

    def test_public_cli_does_not_expose_private_precision(self):
        import io,sys,tempfile,json
        from contextlib import redirect_stderr
        from pathlib import Path
        from unittest.mock import patch
        from tools.run_llama31 import parse_args
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Path(tmp)/"flags.json"
            cfg.write_text(json.dumps({"pv_weight_rounding":"bf16_exp"}))
            for options in (["--pv-weight-rounding","bf16_exp"],["--config",str(cfg)]):
                with patch.object(sys,"argv",["run","--checkpoint",tmp]+options),redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:parse_args()
                self.assertEqual(error.exception.code,2)
