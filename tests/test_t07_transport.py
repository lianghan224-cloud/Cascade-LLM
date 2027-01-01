"""Exercise real loopback delivery and RST on CPU, with synthetic model output only."""
import copy
from contextlib import nullcontext
from types import SimpleNamespace as NS
import time
import unittest
from unittest.mock import patch

import torch
from layer_streaming import batch_scheduler as bs
from layer_streaming.batch_schedule import BatchSchedule, BatchScheduleCapability, RAGGED_CHUNKS
from layer_streaming.service import StreamingBatchService, BatchDemandPolicy
from tools import t07_service as target


class Tokenizer:
    chat_template = "test"
    def __len__(self): return 128
    def encode(self, text, **kwargs): return [15]
    def apply_chat_template(self, messages, **kwargs): return [19]
    def decode(self, ids, **kwargs): return "".join(chr(0x4e00+i) for i in ids if i != 99)


class Transport(unittest.TestCase):
    def test_concurrent_stop_disconnect_recovery(self):
        released = []
        workers = []
        class Policy:
            def window(self): return nullcontext(workers)
            def __call__(self, meta):
                workers.append(dict(phase=meta.phase,owners=list(meta.request_ids),
                                    starts=list(meta.starts),lengths=list(meta.query_lengths)))
        class Pages:
            active_tier_enabled = False
            selection = NS(name="dense")
            page_size = 16
            page_pool = NS(page_count=256,page_size=16,free_pages=256,reserved_free_pages=0)
            def create_request(self,limit,request_id):
                return NS(request_id=request_id,sequence_length=0,block_table=NS(handles=[]))
            def quiesce(self):
                return dict(active_requests=0,kv_pool_allocated_pages=0,total_pin_count=0,
                            pending_append_fences=0,pending_attention_fences=0,provider_fallback_count=0)
            _metrics = NS(_route_event_sink=None)
            def release(self,state): released.append(state.request_id)
            def profile_stats(self):
                return dict(actual_attention_execution_summary=None,provider_routing_summary=None)
        cap = BatchScheduleCapability(RAGGED_CHUNKS, range(1,5),128,512,512,2,16,
                phase_routes=(("prefill","synthetic"),("decode","synthetic")))
        def stats():
            return dict(failed_or_quarantined=False,capture_errors=[],owned_transfer_slots_live=0,
                        completed_work_items=len(workers))
        with patch.object(bs,"prepare_batch_schedule",return_value=BatchSchedule(cap,8,4,4,128,512,512,4)):
            sched = bs.ContinuousBatchScheduler(Pages(),NS(top_k=1,kv_cache=None,logits_observer=None,
                config=NS(vocab_size=128)),NS(device=torch.device("cpu"),_capture_transfers=False,
                                               transfer_stats=stats))
        sched.precision_policy = Policy()
        def step(executor,runtime,request_ids,tokens,positions):
            time.sleep(.006)
            out = {}
            for state,rid,chunk in zip(executor.kv_cache.states,request_ids,tokens,strict=True):
                item = sched.requests[rid]
                state.sequence_length += len(chunk)
                n = len(item.generated)
                t = 99 if item.prompt[0]==19 and n==2 else item.prompt[0]+n
                out[rid] = (torch.tensor([1.]),torch.tensor([t]))
            return out
        requests=[dict(prompt=[i], tokens=list(range(i,i+4))) for i in (3,6,8)]
        tok=Tokenizer()
        with patch.object(bs,"run_batch_work_item",side_effect=step):
            svc = StreamingBatchService(sched,tok,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(30),
                                        default_eos_token_ids=[99])
            svc.entry_identity = {"fixture":"transport"}
            try:
                row=target.run_http(svc,svc.entry_identity,dict(requests=requests))
            finally:
                svc.close()
        self.assertEqual(sorted(released),list(range(1,7)))
        ids,natural=target.verify_http(row,requests,tok,[99])
        entry=dict(limits=dict(max_batch_size=4,prefill_chunk_tokens=128),native=dict(prefill_batch_tokens=512))
        target.verify_workers(row,requests,ids,natural,tok,entry)
        for change in (lambda steps:steps.pop(),lambda steps:steps[0]["starts"].__setitem__(0,999),
                       lambda steps:steps[0].update(phase="decode")):
            bad=copy.deepcopy(row)
            change(bad["workers"])
            with self.assertRaises(ValueError):target.verify_workers(bad,requests,ids,natural,tok,entry)
        for mutate in (lambda e:e["cancellations"].clear(),
                       lambda e:e["natural"]["response"].pop(),
                       lambda e:e["cut"]["response"][0][1].update(token_id=True),
                       lambda e:e["group"][1]["response"][0][1].update(text="bad"),
                       lambda e:e["recovery"]["response"].update(request_id=5)):
            bad=copy.deepcopy(row)
            mutate(bad)
            with self.assertRaises((RuntimeError, ValueError)):
                target.verify_http(bad,requests,tok,[99])
