"""Independent live CPU scheduler versus complete-prefix HF; no CUDA qualification."""
import unittest
from unittest.mock import patch
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from layer_streaming import ContinuousBatchScheduler, Llama31DecodeExecutor, SamplingConfig
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.attention.paged.tiered_ragged_research import TieredDenseRaggedPlan
from tests.test_tiered_dense_ragged_research import make
from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime, ResidentWeights


class IndependentPhaseE2E(unittest.TestCase):
    def bundle(self):
        torch.manual_seed(3083)
        cfg=LlamaConfig(hidden_size=32,intermediate_size=64,num_attention_heads=4,num_key_value_heads=2,
                        num_hidden_layers=2,vocab_size=97,max_position_embeddings=64,torch_dtype='bfloat16')
        hf=LlamaForCausalLM(cfg).to(torch.bfloat16).eval(); w=ResidentWeights(hf.state_dict())
        r=make(dtype=torch.bfloat16,layers=2,h=4,k=2,d=8,logical=36,hot=4)
        self.addCleanup(r.close)
        plan=TieredDenseRaggedPlan(device='cpu',max_batch_requests=3,max_context_tokens=48,
                    max_work_item_tokens=11,max_prefill_tokens=8,workspace_bytes=4<<20,allow_ragged_prefill=True)
        scope=plan.bind(r)
        exe=Llama31DecodeExecutor(cfg,w,kv_cache=r,top_k=1,requestwise_linear=True);self.addCleanup(exe.close)
        class Record(ResidentCPUModelRuntime):
            def __init__(self,weights):super().__init__(weights);self.meta=[];self.fail=False
            def run(self,ex,state):
                snap=ex.kv_cache.work_item_meta
                self.meta.append((snap.phase,snap.request_ids,snap.starts,snap.query_lengths))
                val=super().run(ex,state)
                if self.fail:raise RuntimeError("injected after actual shared model computation")
                return val
        runner=Record(w)
        bind=scope.bind_service(resolve_backend_plan(cfg,'serve',device='cpu'),exe,runner)
        sch=ContinuousBatchScheduler(r,exe,runner,schedule_binding=bind,max_active=5,max_batch_size=3,
                      max_context_tokens=48,prefill_chunk_tokens=8)
        self.addCleanup(sch.close)
        return hf,r,runner,sch

    def test_true_chunked_ragged_prefill_q1_join_budget_and_serial_greedy(self):
        hf,r,runner,sch=self.bundle()
        inputs={7:(3,),41:tuple(2+(i*7)%87 for i in range(23)),29:tuple(3+(i*11)%83 for i in range(27)),
                19:tuple(4+(i*3)%79 for i in range(31)),53:tuple(2+(i*17)%89 for i in range(17))}
        sampling=SamplingConfig(top_k=1,max_new_tokens=8,temperature=0)
        actual=[];call=r.attend;leaf=r._tier_streaming_attention
        def recorded(states,layer,query,lengths,*args,**kw):
            result=call(states,layer,query,lengths,*args,**kw)
            m=result.provider_metrics
            actual.append((tuple(s.request_id for s in states),tuple(lengths),
                tuple(s.layer_lengths[layer] for s in states),m['actual_attention_provider'],m['attention_fence_id']))
            return result
        cancel_17=False
        with patch.object(r,'attend',side_effect=recorded),patch.object(leaf,'execute_ragged_dense',wraps=leaf.execute_ragged_dense) as op,torch.inference_mode():
            for rid in (7,41,29):sch.submit(rid,inputs[rid],sampling)
            for i in range(170):
                if i==1:
                    for rid in (19,53):sch.submit(rid,inputs[rid],sampling)
                if not cancel_17 and len(sch.requests[41].generated)>=2 and sch.requests[41].status=='active':
                    sch.cancel(41);cancel_17=True
                if not sch.queued and not sch.active:break
                sch.step()
            self.assertFalse(sch.active or sch.queued);self.assertTrue(cancel_17)
            self.assertEqual(len(actual),2*len(runner.meta));self.assertEqual(op.call_count,len(actual))
            self.assertEqual(len({e[-1] for e in actual}),len(actual))
            self.assertTrue(any(p=='prefill' and len(ids)>1 for p,ids,_,_ in runner.meta))
            self.assertTrue(any(p=='prefill' and any(s>0 for s in starts) for p,_,starts,_ in runner.meta))
            self.assertTrue(any(p=='prefill' and any(q==1 for q in qs) for p,_,_,qs in runner.meta))
            self.assertTrue(any(p=='decode' and len(ids)>1 for p,ids,_,_ in runner.meta))
            self.assertTrue(any(len(ids)>1 and len(set(starts))>1 for _,ids,starts,_ in runner.meta))
            seen={rid:0 for rid in inputs};cross=False
            for i,(phase,ids,starts,qs) in enumerate(runner.meta):
                self.assertLessEqual(len(ids),3);self.assertLessEqual(sum(qs),11)
                self.assertLessEqual(sum((s+q-1)//16-s//16+1 for s,q in zip(starts,qs))+1,4)
                for rid,start,q in zip(ids,starts,qs):
                    self.assertEqual(start,seen[rid]);end=start+q;seen[rid]=end
                    if phase=='prefill':self.assertLessEqual(end,len(inputs[rid]));self.assertLessEqual(q,8)
                    else:self.assertEqual(q,1);self.assertGreaterEqual(start,len(inputs[rid]))
                    cross|=start//16!=(end-1)//16
                for actual_ids,lens,stop,provider,_f in actual[2*i:2*i+2]:
                    self.assertEqual((actual_ids,lens,stop,provider),
                                     (ids,qs,tuple(s+q for s,q in zip(starts,qs)),'tiered_streaming_exact_torch'))
            self.assertTrue(any(x>16 for x in seen.values()))
            for rid,ids in inputs.items():
                got=sch.requests[rid]
                self.assertEqual(got.status,'cancelled' if rid==41 else 'finished')
                self.assertTrue(got.generated)
                if rid!=41:self.assertEqual(len(got.generated),8)
                for token in got.generated:
                    gold=int(hf(torch.tensor([ids])).logits[0,-1].argmax())
                    self.assertEqual(token,gold,(rid,ids));ids=(*ids,token)
            self.assertEqual(r.page_pool.allocated_pages,0)
            self.assertEqual(r.profile_stats()['total_pin_count'],0)

    def test_post_model_submission_error_not_replayed_or_published(self):
        hf,r,runner,sch=self.bundle()
        sampling=SamplingConfig(top_k=1,max_new_tokens=3,temperature=0)
        for rid in (7,13,17):sch.submit(rid,tuple(range(2,19)),sampling)
        runner.fail=True
        with torch.inference_mode():
            with self.assertRaisesRegex(RuntimeError,'after actual shared model computation'):sch.step()
            self.assertEqual(runner.calls,1);self.assertGreater(len(runner.meta[-1][1]),0)
            for rid in runner.meta[-1][1]:self.assertFalse(sch.requests[rid].generated)
            affected=set(runner.meta[-1][1])
            runner.fail=False
            for _ in range(120):
                if not sch.active and not sch.queued:break
                sch.step()
            self.assertTrue(all(not affected.intersection(m[1]) for m in runner.meta[1:]))
            self.assertFalse(sch.active or sch.queued);self.assertEqual(r.page_pool.allocated_pages,0)

    def test_external_and_cancelling_reservations_hold_queue_then_recover(self):
        from dataclasses import replace
        hf,r,model,sch=self.bundle()
        physical=sch._schedule.total_reservation_pages
        self.assertEqual(physical,36)
        external=[r.create_request(48,request_id=800+i) for i in range(11)] # 33 logical reservations; scheduler does not own them
        # 2 pages plus 2 pages cannot fit in the remaining three.
        cfg=SamplingConfig(top_k=1,max_new_tokens=4,temperature=0)
        for rid in (51,63):sch.submit(rid,(3,)*19,cfg)
        with torch.inference_mode():
            self.assertEqual(sch.admit(),[51]);sch.step()
        old=sch.requests[51].state
        with patch.object(r,'quiesce',side_effect=RuntimeError("busy until writer retires")):
            with self.assertRaisesRegex(RuntimeError,"busy until writer retires"):sch.cancel(51)
        self.assertEqual(sch.requests[51].status,'cancelling')
        self.assertIs(r.request_table.request(old.request_id),old)
        held=tuple(s.request_id for s in r.request_table.values())
        self.assertEqual(sch.admit(),[])
        self.assertEqual(sch.requests[63].status,'queued')
        # Inject stale LOWER schedule snapshot without forging/changing actual live ownership.
        # This exercises an otherwise inadmissible negative-free case; real runtime separately
        # rejects total reservations above its current physical capacity at create_request.
        frozen=sch._schedule
        with patch.object(sch,'_schedule',replace(frozen,total_reservation_pages=1)):
            decision=sch._admission_decision(sch.queued[0])
            self.assertFalse(decision.admitted);self.assertEqual(decision.available_pages,0)
            self.assertEqual(sch.admit(),[])
        self.assertEqual(tuple(s.request_id for s in r.request_table.values()),held)
        sch.cancel(51)
        self.assertEqual(sch.admit(),[63])
        self.assertEqual(sch.requests[51].status,'cancelled')
        self.assertTrue(all(r.request_table.request(s.request_id) is s for s in external))
        sch.cancel(63)
        for s in external:r.release(s)
        self.assertEqual(len(r.request_table),0);self.assertEqual(r.page_pool.allocated_pages,0)
