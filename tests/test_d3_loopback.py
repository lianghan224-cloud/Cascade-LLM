"""Separate real network test: genuine tiny BF16 Llama inference, never uses GPU."""
from contextlib import ExitStack
import unittest
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from tests.test_tiny_ragged_batch_e2e import ResidentWeights,ResidentCPUModelRuntime
from layer_streaming import ContinuousBatchScheduler,Llama31DecodeExecutor
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.service import StreamingBatchService,make_http_server
from tools.d3_benchmark import measure
from tools.d3_score import validate_trial

def fixture(callback):
    torch.random.default_generator.manual_seed(7)
    cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_attention_heads=4,num_key_value_heads=2,
        num_hidden_layers=1,vocab_size=64,max_position_embeddings=128)
    w=ResidentWeights(LlamaForCausalLM(cfg).to(torch.bfloat16).eval().state_dict())
    with ExitStack() as st:
        kv=st.enter_context(PagedKVRuntime(layer_count=1,num_query_heads=4,num_kv_heads=2,head_dim=4,page_count=64,
            page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True))
        ex=Llama31DecodeExecutor(cfg,w,kv_cache=kv,top_k=1);st.callback(ex.close)
        sched=ContinuousBatchScheduler(kv,ex,ResidentCPUModelRuntime(w),max_active=3,max_batch_size=3,prefill_chunk_tokens=4,max_context_tokens=64)
        svc=StreamingBatchService(sched);st.callback(svc.close)
        http=make_http_server(svc,host="127.0.0.1",port=0);st.callback(http.server_close)
        callback(http,svc);http.serve_forever(poll_interval=.01)

def workload():
    return {"schema":"cascade.d3.workload.v1","requests":[{"id":f"r{i}","input_ids":([2,3,5]+[1]*i),"max_new_tokens":8} for i in range(3)]}

class D3Loopback(unittest.TestCase):
    def test_cpu_real_model_requests_same_outputs_and_disjoint_timing_diagnostics(self):
        spec=workload();outputs=[]
        for arm in ("sequential","batch"):
            r=measure(fixture,{"profile":"cpu_dense_reference"},spec,arm,"diagnostic","cpu-tiny",2,30)
            self.assertEqual(r["status"],"ok",r.get("error"))
            for t in [*r["warmups"],r["trial"]]:
                validate_trial(t,spec["requests"])
                self.assertIsNone(t["resources"]["whole_card_sampled_peak_bytes"])
            self.assertFalse(any(x["ticks"] for x in r["warmups"]))
            self.assertGreater(r["identity"]["weights"]["unique_weight_bytes"],0)
            w=[t["selected_width"] for t in r["trial"]["ticks"]]
            if arm=="sequential":self.assertEqual(max(w),1)
            else:self.assertGreater(max(w),1)
            self.assertTrue(any(e["op"]=="aten::mm" for t in r["trial"]["ticks"] for e in t["aten"]))
            outputs.append([q["token_ids"] for q in r["trial"]["requests"]])
        self.assertEqual(outputs[0],outputs[1])


    def test_client_cancel_and_followup_from_real_sse(self):
        import threading
        from tools.d3_capture import post
        out={};err=[]
        def listening(server,svc):
            def client():
                try:
                    url=f"http://127.0.0.1:{server.server_port}/v1/generate";events=[]
                    req={"id":"victim","input_ids":[2,3,7],"max_new_tokens":12}
                    out["cancel"]=post(url,req,threading.Barrier(1),10,on_event=lambda event,data:events.append((event,data)),cancel_after=1)
                    out["events"]=events
                    out["survivor"]=post(url,dict(req,id="next",max_new_tokens=2),threading.Barrier(1),10)
                except Exception as e:err.append(e)
                finally:server.shutdown()
            t=threading.Thread(target=client);t.start()
        fixture(listening)
        if err:raise err[0]
        self.assertEqual(out["cancel"]["finish_reason"],"client_cancelled")
        self.assertEqual(len(out["cancel"]["token_ids"]),1)
        self.assertEqual(out["events"][0][1]["request_id"],out["cancel"]["server_request_id"])
        self.assertEqual(out["survivor"]["status"],"finished")
