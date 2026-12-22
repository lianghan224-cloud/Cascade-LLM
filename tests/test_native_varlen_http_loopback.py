"""Separate real localhost test. CPU reference exercises pacing, never qualifies Native."""
from contextlib import ExitStack
import threading
import unittest
from unittest.mock import patch
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from tests.test_tiny_ragged_batch_e2e import ResidentWeights, ResidentCPUModelRuntime
from layer_streaming import batch_scheduler, ContinuousBatchScheduler, Llama31DecodeExecutor
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.service import StreamingBatchService, make_http_server
from tools.native_varlen_http_capture import observe_transition, exercise_http
from tools.native_varlen_evidence import owners, scenario
from tools.qualify_native_varlen import example


class NativeVarlenHTTPLoopback(unittest.TestCase):
    def test_real_clients_share_scheduler_join_and_cancel(self):
        torch.manual_seed(5)
        spec=example(3); req,count=scenario(spec); mapping=owners(req)
        with ExitStack() as stack:
            cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_attention_heads=4,num_key_value_heads=2,
                            num_hidden_layers=1,vocab_size=64,max_position_embeddings=96)
            w=ResidentWeights(LlamaForCausalLM(cfg).to(torch.bfloat16).eval().state_dict())
            kv=stack.enter_context(PagedKVRuntime(layer_count=1,num_query_heads=4,num_kv_heads=2,head_dim=4,
                page_count=32,page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True))
            exe=Llama31DecodeExecutor(cfg,w,kv_cache=kv,top_k=1); stack.callback(exe.close)
            scheduler=ContinuousBatchScheduler(kv,exe,ResidentCPUModelRuntime(w),max_active=3,max_batch_size=3,
                                                prefill_chunk_tokens=32,max_context_tokens=64)
            svc=StreamingBatchService(scheduler);stack.callback(svc.close)
            http=make_http_server(svc,host="127.0.0.1",port=0)
            t=threading.Thread(target=http.serve_forever,daemon=True);t.start()
            def close_http():http.shutdown();http.server_close();t.join(5)
            stack.callback(close_http)
            gate=threading.Event();gate.set();join=threading.Event();cancel=threading.Event()
            calls=[]; responses={};control={};mode={"mode":"serial"};pump=svc.pump;run=batch_scheduler.run_batch_work_item
            def paced():
                if not gate.wait(15):raise TimeoutError("test service barrier expired")
                return pump()
            def observe(ex,rt,rids,inputs,positions):
                result=run(ex,rt,rids,inputs,positions)
                phase="decode" if all(len(row)==1 and row[0]>0 for row in positions) else "prefill"
                calls.append((phase,tuple(rids)))
                observe_transition(phase,rids,mode,gate,join,cancel)
                return result
            stack.enter_context(patch.object(svc,"pump",new=paced))
            stack.enter_context(patch.object(batch_scheduler,"run_batch_work_item",new=observe))
            exercise_http(http,svc,spec,15,calls,responses,control,mode,gate,join,cancel)
            victim=control["cancel_request_id"]
            self.assertFalse(svc.cleanup_errors);self.assertEqual(kv.page_pool.allocated_pages,0)
            self.assertEqual(set(responses),set(mapping))
            for rid,(arm,j) in mapping.items():
                self.assertEqual(responses[rid]["status"],"cancelled" if rid==victim else "finished")
                if rid!=victim:self.assertEqual(len(responses[rid]["token_ids"]),count)
            self.assertTrue(any(phase=="decode" and len(ids)==3 for phase,ids in calls))
            self.assertTrue(any(phase=="decode" and victim not in ids for phase,ids in calls[control["cancel_before"]:]))
            self.assertLess(control["join_before"],control["cancel_before"])
