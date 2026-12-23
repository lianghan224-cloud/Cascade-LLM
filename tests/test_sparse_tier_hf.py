"""Real tiny CPU Llama + sparse Active Tier; independent full-attention HF quality, not GPU acceptance."""
import unittest
from unittest.mock import patch
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import Llama31DecodeExecutor, run_batch_work_item
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import RaggedBatchKVCache
from tests.test_sparse_tier_requests import fixture
from tests.test_tiny_ragged_batch_e2e import ResidentWeights, ResidentCPUModelRuntime


def compare(name):
    torch.random.default_generator.manual_seed(624)
    config=LlamaConfig(hidden_size=32,intermediate_size=64,head_dim=8,num_attention_heads=4,
        num_key_value_heads=2,num_hidden_layers=2,vocab_size=97,max_position_embeddings=256,torch_dtype="bfloat16")
    hf=LlamaForCausalLM(config).to(torch.bfloat16).eval()
    weights=ResidentWeights(hf.state_dict()); engine=ResidentCPUModelRuntime(weights)
    r=fixture(name)
    records=[];selections=[];full_rows=[];ref_rows=[];hist={}
    try:
        TieredDenseRaggedPlan("cpu",2,128,35,32,8<<20,True).bind_sparse(r,strategy=name)
        e=Llama31DecodeExecutor(config,weights,kv_cache=r,top_k=config.vocab_size,requestwise_linear=True)
        select=r.attend
        def observe(*args,**kw):
            result=select(*args,**kw)
            selections.append(result.provider_metrics["selected_request_pages"])
            return result
        def run(phase,ids,states,tokens):
            old=[hist.get(i,[]) for i in ids]
            pos=[list(range(len(x),len(x)+len(row))) for x,row in zip(old,tokens)]
            e.kv_cache=RaggedBatchKVCache(r,states)
            e.kv_cache.work_item_meta=WorkItemMeta.capture(phase,states,tuple(map(len,tokens)),pos)
            out=run_batch_work_item(e,engine,ids,tokens,pos)
            for i,row,x in zip(ids,tokens,old):
                hist[i]=x+row
                reference=hf(torch.tensor([hist[i]]),use_cache=False).logits[0,-1].float()
                val,idx=out[i]
                full=torch.empty_like(reference).scatter_(0,idx,val.float())
                assert torch.isfinite(full).all() and torch.isfinite(reference).all()
                ref_rows.append(reference.clone()); full_rows.append(full.clone())
                rank=lambda t:sorted(range(t.numel()),key=lambda j:(-float(t[j]),j))
                a,b=rank(reference),rank(full)
                kl=(reference.double().softmax(0)*(reference.double().log_softmax(0)-full.double().log_softmax(0))).sum()
                records.append(dict(id=i,position=len(hist[i])-1,query_len=len(row),greedy=a[0]==b[0],
                    stable_ordered_top10=a[:10]==b[:10],torch_ordered_top10=torch.topk(reference,10).indices.tolist()==torch.topk(full,10).indices.tolist(),
                    allclose=bool(torch.allclose(reference,full,atol=.05,rtol=.05)),top5=len(set(a[:5])&set(b[:5]))/5,
                    cosine=float(torch.nn.functional.cosine_similarity(full.double(),reference.double(),dim=0)),
                    kl=float(kl),max_abs=float((full-reference).abs().max())))
        with torch.no_grad(),patch.object(r,"attend",observe):
            for panel in range(4):
                ids=[p+panel*10 for p in (1,2)]
                states=[r.create_request(100,request_id=i) for i in ids]
                for phase,lens in [("prefill",(16,13))]*4+[("decode",(1,1))]*8:
                    rows=[[int((i*7+(j+len(hist.get(i,[])))*13)%96+1) for j in range(n)] for i,n in zip(ids,lens)]
                    run(phase,ids,states,rows)
                for state in states:r.release(state)
        s=r.profile_stats()
        assert s["total_pin_count"]==0 and not r.page_pool.allocated_pages and s["prefetch_count"]>0
        return dict(algorithm=name,hf_class=type(hf).__name__,hf_attention=type(hf.model.layers[0].self_attn).__name__,
                    torch=str(torch.__version__),seed=624,operations=engine.calls,rows=records,selections=selections,
                    prefetch_bytes=s["prefetch_bytes"],eviction_bytes=s["eviction_bytes"]),torch.stack(full_rows),torch.stack(ref_rows)
    finally:r.close()


class IndependentHFQuality(unittest.TestCase):
    def check(self,name):
        result,actual,ref=compare(name)
        # A measured strict discrepancy is evidence, not a condition to skip the quality test.
        self.assertEqual(list(actual.shape),[96,97])
        self.assertEqual(ref.shape,actual.shape)
        from tools.qualify_sparse_tier_cpu import strict_receipt
        scored=strict_receipt(actual,ref,result["rows"])
        self.assertEqual(scored["status"],"STRICT_FAIL")
        self.assertFalse(scored["production_qualified"])
        self.assertEqual(scored["real_gpu"],"NOT_RUN")
        self.assertTrue(scored["failures"])
        self.assertEqual(len(result["selections"]),96)
        self.assertTrue(all(x["allclose"] for x in result["rows"] if x["query_len"]>1))
    def test_quest(self): self.check("quest_headmean_research")
    def test_rgkv(self): self.check("rgkv_ragged_research")
