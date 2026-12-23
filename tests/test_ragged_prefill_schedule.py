"""A2 opt-in phase scheduling through real model, paged storage and exact CPU attention."""
from dataclasses import replace
from unittest.mock import patch
import unittest
import torch

from layer_streaming import ContinuousBatchScheduler, Llama31DecodeExecutor, SamplingConfig
from layer_streaming import batch_scheduler
from layer_streaming.batch_schedule import pack_prefill_chunks
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from tests.test_tiered_dense_ragged_research import make
from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime,ResidentWeights


class RaggedPrefillSchedule(unittest.TestCase):
    def test_offsets_reserve_future_owners_and_last_page(self):
        fn=lambda starts,lens,t,p:pack_prefill_chunks(starts,lens,chunk=48,step_tokens=t,
                                                     page_size=16,writable_pages=p)
        self.assertEqual(fn((15,16,31),(40,40,40),30,3),(1,16,1))
        self.assertEqual(fn((15,16),(50,50),18,3),(17,1))
        for args in [((0,0),(1,1),1,9),((0,0),(1,1),9,1),((0,-1),(1,1),9,2),
                     ((0,0),(0,1),9,2)]:
            with self.assertRaises(ValueError):fn(*args)

    def model(self,kv,p,*,active=6,n=4,chunk=11,max_tokens=13,max_reqs=3,ctx=96):
        from transformers import LlamaConfig,LlamaForCausalLM
        torch.manual_seed(getattr(self,"fixture_weight_seed",47))
        c=LlamaConfig(hidden_size=16,intermediate_size=32,num_attention_heads=4,num_key_value_heads=2,
                      num_hidden_layers=kv.layer_count,vocab_size=64,max_position_embeddings=96,torch_dtype="bfloat16")
        hf=LlamaForCausalLM(c).to(torch.bfloat16).eval()
        w=ResidentWeights(hf.state_dict())
        e=Llama31DecodeExecutor(c,w,kv_cache=kv,top_k=3,requestwise_linear=True)
        rt=ResidentCPUModelRuntime(w);rt.max_work_item_tokens=max_tokens;rt.max_work_item_requests=max_reqs
        scope=p.bind(kv)
        b=scope.bind_service(resolve_backend_plan(c,"serve",device="cpu"),e,rt)
        s=ContinuousBatchScheduler(kv,e,rt,max_active=active,max_batch_size=n,prefill_chunk_tokens=chunk,
                                   max_context_tokens=ctx,schedule_binding=b)
        self.addCleanup(e.close);self.addCleanup(s.close)
        return hf,e,rt,s,b

    def test_chunked_dense_cpu_real_model_mixed_arrivals_full_logits_and_release(self):
        self._run_tiny_e2e()

    def _run_tiny_e2e(self):
        # Frozen HF checks remain mandatory for every original test caller.
        result = self._collect_tiny_e2e()
        for item in result.values():
            lookup = item["hf"]; prompt=item["prompt"]; generated=item["generated"]
            for pos,row in item["rows"]:
                expected=lookup[pos]
                torch.testing.assert_close(row,expected,atol=.05,rtol=.05)
                self.assertEqual(int(row.argmax()),int(expected.argmax()))
            self.assertEqual(list(generated),[int(lookup[len(prompt)-1+j].argmax()) for j in range(len(generated))])
        return result

    def _collect_tiny_e2e(self):
        # Diagnostics capture all rows, including counterexamples, for independent grading.
        with make(dtype=torch.bfloat16,layers=2,d=4,hot=5,logical=36) as kv:
            p=TieredDenseRaggedPlan("cpu",7,96,19,17,4<<20,allow_ragged_prefill=True)
            hf,e,rt,s,b=self.model(kv,p)
            self.assertFalse(b.as_dict()["production"])
            self.assertEqual(s._schedule.capability.phase_routes,(("prefill",kv._tier_streaming_attention.name),("decode",kv._tier_streaming_attention.name)))
            self.assertEqual(s.max_active,6);self.assertEqual(s.max_work_item_requests,3)
            self.assertEqual(s.max_work_item_tokens,13)
            prompts={i:tuple(((j*3+i+getattr(self,"fixture_token_offset",0))%61+1) for j in range(n)) for i,n in [(1,23),(2,17),(3,1),(4,32),(5,20),(6,2)]}
            sampler=SamplingConfig(top_k=3,max_new_tokens=5)
            for rid in (1,2,3,4):s.submit(rid,prompts[rid],sampler)
            events=[];actual={rid:[] for rid in prompts};slot={}
            def capture(log):
                rids,inputs,positions=slot["live"]
                for j,rid in enumerate(rids):
                    actual[rid].append((positions[j][-1],log[0,j].detach().clone().float()))
            orig=batch_scheduler.run_batch_work_item
            def work(ex,model,ids,toks,pos):
                meta=ex.kv_cache.work_item_meta;meta.check_live(ex.kv_cache.states);meta.check_positions(pos)
                qs=meta.query_lengths; self.assertLessEqual(len(ids),3);self.assertLessEqual(sum(qs),13)
                self.assertLessEqual(sum((start%16+q+15)//16 for start,q in zip(meta.starts,qs)),4)
                self.assertEqual(meta.request_ids,tuple(ids));slot["live"]=ids,toks,pos
                events.append((meta.phase,tuple(ids),qs,meta.starts))
                return orig(ex,model,ids,toks,pos)
            with patch.object(e,"logits_observer",capture),patch.object(batch_scheduler,"run_batch_work_item",new=work),torch.inference_mode():
                s.step();s.submit(5,prompts[5],sampler);s.submit(6,prompts[6],sampler)
                s.step();s.cancel(4)
                for _ in range(90):
                    if not s.active and not s.queued:break
                    s.step()
            result={}
            for rid,prompt in prompts.items():
                r=s.requests[rid]
                if rid==4: self.assertEqual(r.status,'cancelled');continue
                self.assertEqual(r.status,"finished")
                with torch.inference_mode():
                    lookup=hf(torch.tensor([prompt+tuple(r.generated[:-1])])).logits[0].float()
                result[rid]={"prompt":prompt,"generated":tuple(r.generated),"rows":actual[rid],"hf":lookup}
            self.assertEqual(rt.calls,len(events))
            self.assertTrue(any(ph=="prefill" and len(ids)>1 and len(set(qs))>1 for ph,ids,qs,st in events),events)
            self.assertTrue(any(ph=="prefill" and any(a>0 for a in st) for ph,ids,qs,st in events))
            self.assertTrue(any(ph=="prefill" and 1 in q for ph,ids,q,st in events))
            self.assertTrue(any(ph=="decode" and len(ids)>1 for ph,ids,q,st in events))
            self.assertEqual(kv.page_pool.allocated_pages,0);self.assertEqual(kv.profile_stats()["total_pin_count"],0)

            return result

    def old_vs_new(self):
        """Same weights, prompt and absolute position; compare raw full-vocab rows."""
        samples=self._run_tiny_e2e(); report=[]
        def failures(a,b):
            return {"bitwise":not torch.equal(a,b),"element_05":not bool(((a-b).abs()<=.05+.05*b.abs()).all()),
                "greedy":int(a.argmax())!=int(b.argmax()),"ordered_top10":not torch.equal(a.topk(10).indices,b.topk(10).indices),
                "stable_top10":not torch.equal(a.argsort(descending=True,stable=True)[:10],b.argsort(descending=True,stable=True)[:10]),
                "max_abs":float((a-b).abs().max())}
        with make(dtype=torch.bfloat16,layers=2,d=4,hot=8,logical=36) as kv:
            old=TieredDenseRaggedPlan("cpu",1,96,64,64,4<<20)  # original singleton/full-Prefill contract only
            _,e,_,sched,_=self.model(kv,old,active=1,n=1,chunk=64,max_tokens=64,max_reqs=1,ctx=96)
            tick=[]
            def observe(x):tick.append(x[0,-1].detach().clone().float())
            def run(rid,prompt,count):
                tick.clear();sched.submit(rid,prompt,SamplingConfig(top_k=3,max_new_tokens=count))
                for _ in range(count):sched.step()
                self.assertEqual(sched.requests[rid].status,"finished")
                return tuple(tick),tuple(sched.requests[rid].generated)
            with patch.object(e,"logits_observer",observe),torch.inference_mode():
                for rid,sample in samples.items():
                    prompt,generated=sample['prompt'],sample['generated']
                    full,ids=run(1000*rid,prompt,len(generated))
                    self.assertEqual(ids,generated)
                    by_pos={len(prompt)-1+j:row for j,row in enumerate(full)}
                    for pos,row in sample["rows"]:
                        if pos not in by_pos:
                            self.assertLess(pos,len(prompt)-1)
                            # Old full Prefill cannot expose an intermediate
                            # chunk output. Run its exact original prefix.
                            prefix,_=run(1000*rid+pos+1,prompt[:pos+1],1);by_pos[pos]=prefix[0]
                        h=sample["hf"][pos]
                        report.append(dict(request=rid,position=pos,new_old=failures(row,by_pos[pos]),
                            old_hf=failures(by_pos[pos],h),new_hf=failures(row,h)))
            self.assertEqual(kv.page_pool.allocated_pages,0)
        summary={}
        for label in ('new_old','old_hf','new_hf'):
            counts={metric:sum(item[label][metric] for item in report)
                    for metric in ('bitwise','element_05','greedy','ordered_top10','stable_top10')}
            counts['max_abs']=max(item[label]['max_abs'] for item in report);summary[label]=counts
        strict=not any(summary['new_hf'][k] for k in ('element_05','greedy','ordered_top10','stable_top10'))
        return {"rows":report,"count":len(report),"disagreement":summary,
                "hf_strict_status":"PASS" if strict else "FAIL","device":"CPU_BF16","gpu":"NOT_RUN"}

    def test_regression_only_new_equals_old_at_identical_positions(self):
        # This test certifies old/new equality, NOT acceptance against HF.
        report=self.old_vs_new()
        self.assertEqual(report['count'],33)
        self.assertEqual(report['disagreement']['new_old']['bitwise'],0)
        self.assertEqual(report['disagreement']['old_hf'],report['disagreement']['new_hf'])

    def test_pool_admission_queues_for_physical_tier_then_reuses_released_capacity(self):
        from layer_streaming.kv import PagedKVRuntime
        from layer_streaming.kv_policy import KVPolicy
        block=2*1*2*16*4*2   # BF16 K+V, per-page storage with one layer
        with PagedKVRuntime(layer_count=1,num_query_heads=4,num_kv_heads=2,head_dim=4,
                page_size=16,page_count=24,dtype=torch.bfloat16,device="cpu",allow_reference=True,
                policy=KVPolicy(storage="gpu_cpu",selection="none",reuse="request_only",dtype="bf16",
                    page_size=16,attention_backend="reference_paged_exact",gpu_hot_budget_bytes=3*block,
                    gpu_high_watermark_bytes=3*block,gpu_low_watermark_bytes=2*block,cpu_budget_bytes=2*block),
                tier_tensor_factory=lambda shape,**k:torch.zeros(shape,dtype=k['dtype'],device="cpu")) as kv:
            p=TieredDenseRaggedPlan('cpu',7,64,7,11,4<<20,allow_ragged_prefill=True)
            _,_,_,s,_=self.model(kv,p,active=6,n=4,chunk=11,max_tokens=9,max_reqs=4,ctx=64)
            self.assertLess(s._schedule.total_reservation_pages,kv.page_pool.page_count)
            # The two reservations (three pages each) do not coexist on the
            # five physical slots, although there are 24 logical page IDs.
            for i in (1,2):s.submit(i,(2,)*35,SamplingConfig(top_k=1,max_new_tokens=2))
            self.assertEqual(s.admit(),[1]);self.assertEqual(s.admit(),[])
            self.assertEqual(s.requests[2].status,'queued')
            s.step();s.cancel(1)
            self.assertEqual(s.admit(),[2]);s.cancel(2)
            self.assertEqual(kv.page_pool.allocated_pages,0)
            self.assertEqual(len(kv.request_table),0)

    def test_historical_plan_stays_singleton_and_short_prompt_gated(self):
        p=TieredDenseRaggedPlan("cpu",2,64,16,16,4<<20)
        with make(dtype=torch.bfloat16,layers=1,d=4,hot=3,logical=20) as kv:
            _,_,_,s,b=self.model(kv,p,active=3,n=2,chunk=16,max_tokens=16,max_reqs=2,ctx=64)
            self.assertEqual(b.as_dict()["prefill_mode"],"full_singleton")
            with self.assertRaises(ValueError):s.submit(42,(1,)*17,SamplingConfig(top_k=1,max_new_tokens=1))
            self.assertEqual(len(kv.request_table),0)
        with make(dtype=torch.bfloat16,layers=1,d=4) as kv:
            with self.assertRaises(ValueError):replace(p,allow_ragged_prefill=1).bind(kv)


if __name__ == "__main__":
    # Readable strict qualification result separate from the regression test.
    # This checkout-only command returns 1 when HF gates fail; do not
    # interpret successful old-vs-new regression as HF qualification.
    import argparse,json
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('--hf-report',type=Path,required=True)
    args=parser.parse_args();fixture=RaggedPrefillSchedule()
    try:result=fixture.old_vs_new()
    finally:fixture.doCleanups()
    result.update(torch=str(torch.__version__))
    with args.hf_report.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
    raise SystemExit(0 if result['hf_strict_status']=='PASS' and result['disagreement']['new_old']['bitwise']==0 else 1)
