"""Real tiny-model CPU control for generic schedules; never grants Native GPU support."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch
import torch
from transformers import LlamaConfig,LlamaForCausalLM

from layer_streaming import BackendSelection,ExecutionPolicy,LlamaModelAdapter
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.chat import SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.mixed_runtime import MixedDtypeRuntime,_physical_linear_guard


class TinyHostChain(unittest.TestCase):
    def make(self,stack,seed=336):
        torch.manual_seed(seed)
        cfg=LlamaConfig(hidden_size=64,intermediate_size=96,num_attention_heads=4,num_key_value_heads=2,
                        num_hidden_layers=1,vocab_size=509,max_position_embeddings=128)
        ref=LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
        class Weights(dict):
            device=torch.device("cpu")
        weights=Weights(ref.state_dict())
        ep=LlamaModelAdapter().build_execution_plan(cfg,ExecutionPolicy(vocab_chunk_bytes=4096))
        bp=resolve_backend_plan(cfg,'serve',device='cpu')
        bp=bp.with_linear(ep,BackendSelection('bf16_linear','bf16_linear'),device='cpu',
                          prefill_m_values=(1,90),prefill_m_limit=90,decode_widths=tuple(range(1,10)))
        sc=bp.linear_for(ep,device='cpu')
        kv=stack.enter_context(PagedKVRuntime(layer_count=1,num_query_heads=4,num_kv_heads=2,head_dim=16,
             page_count=40,page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True))
        ex=bp.factory()(cfg,weights,kv_cache=kv,top_k=3)
        stack.callback(ex.close)
        class HostRuntime:
            device=torch.device("cpu")
            backend_phase_plan=sc
            def __init__(self): self.steps=[];self.fail=False
            def run(self,ex,state):
                meta=MixedDtypeRuntime._work_for_state(ex,state); shapes={}
                ex.set_linear_contract(_physical_linear_guard(ep,sc.backends_for_phase(meta.phase),
                                           meta.phase,sc.check_item(meta,False),shapes))
                try:
                    for unit in ep.units:
                        state=ex(unit,weights,state)
                    self.steps.append((meta,dict(shapes)))
                    if self.fail: raise RuntimeError("injected post-forward CPU error")
                    return state
                finally:ex.set_linear_contract(None)
        rt=HostRuntime()
        sch=ContinuousBatchScheduler(kv,ex,rt,max_queued=24,max_active=9,max_batch_size=9,prefill_chunk_tokens=20)
        stack.callback(sch.close)
        return cfg,ref,kv,rt,sch

    def test_real_n3_n5_n7_n9_then_cancel_join_and_owner_release(self):
        with ExitStack() as stack, torch.inference_mode():
            cfg,ref,kv,rt,sch=self.make(stack)
            att=[]
            source=kv.attend
            def witness(states,layer,query,lengths,**kwargs):
                result=source(states,layer,query,lengths,**kwargs)
                att.append((kwargs['phase'],tuple(s.request_id for s in states),tuple(lengths),result.provider_metrics.get('provider')))
                return result
            stack.enter_context(patch.object(kv,'attend',side_effect=witness))
            for width in (3,5,7,9):
                rt.steps.clear();att.clear()
                prompts={100*width+i:tuple(2+i+j for j in range(2+(i%4))) for i in range(width)}
                sampling=SamplingConfig(top_k=1,max_new_tokens=3)
                for rid,toks in prompts.items():sch.submit(rid,toks,sampling)
                sch.step()
                actual=sch.step()
                self.assertEqual(set(actual),set(prompts))
                meta,shapes=rt.steps[-1]
                self.assertEqual((meta.phase,meta.width),('decode',width))
                self.assertEqual(set(meta.request_ids),set(prompts))
                self.assertEqual(att[-1],('decode',meta.request_ids,(1,)*width,'reference_paged_exact'))
                self.assertEqual(sum(shapes.values()),7)
                self.assertEqual({m for m,n,k in shapes},{width})
                # Cross-check TWO output tokens for each row by independent serial eager HF, not mock outputs.
                for rid,ids in prompts.items():
                    first,second=sch.requests[rid].generated; ids=list(ids)
                    gold0=int(ref(torch.tensor([ids])).logits[0,-1].argmax())
                    gold1=int(ref(torch.tensor([ids+[gold0]])).logits[0,-1].argmax())
                    self.assertEqual((first,second),(gold0,gold1))
                cancelled=next(iter(prompts))
                sch.cancel(cancelled)
                late=9000+width;sch.submit(late,(20,21,22),SamplingConfig(top_k=1,max_new_tokens=2))
                for _ in range(8):
                    if not sch.active and not sch.queued:break
                    sch.step()
                self.assertFalse(sch.active or sch.queued)
                self.assertEqual(len(sch.requests[cancelled].generated),2)
                self.assertEqual(len(sch.requests[late].generated),2)
                self.assertEqual(kv.page_pool.allocated_pages,0)
                self.assertEqual(kv.profile_stats()["total_pin_count"],0)

    def test_injected_post_forward_failure_does_not_replay_finished_work(self):
        with ExitStack() as stack,torch.inference_mode():
            cfg,ref,kv,rt,sch=self.make(stack)
            for rid in range(3):sch.submit(rid,(2,3,4),SamplingConfig(top_k=1,max_new_tokens=3))
            sch.step();before=[tuple(sch.requests[i].generated) for i in range(3)];rt.fail=True
            with self.assertRaisesRegex(RuntimeError,'post-forward'):
                sch.step()
            self.assertEqual([tuple(sch.requests[i].generated) for i in range(3)],before)
            self.assertEqual([meta.phase for meta,_ in rt.steps],['prefill','decode'])
            self.assertFalse(sch.active or sch.queued)
            self.assertEqual(kv.page_pool.allocated_pages,0)
            self.assertEqual(kv.profile_stats()["total_pin_count"],0)
            self.assertEqual(sch.step(),{})
            self.assertEqual(len(rt.steps),2)
