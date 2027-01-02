"""Guarded CPU-only D1 cases. No real GPU or localhost."""
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import unittest
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from layer_streaming import ContinuousBatchScheduler,Llama31DecodeExecutor,SamplingConfig
from layer_streaming.engine import DenseRankBudget
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.resource_accounting import RankEnvelope,capture_dense_resources,require_empty,validate_soak
from tests.test_tiny_ragged_batch_e2e import ResidentCPUModelRuntime,ResidentWeights


def setup(stack):
    torch.random.default_generator.manual_seed(123)
    c=LlamaConfig(hidden_size=16,intermediate_size=32,num_attention_heads=4,num_key_value_heads=2,
                  num_hidden_layers=1,vocab_size=64,max_position_embeddings=96,tie_word_embeddings=False)
    w=ResidentWeights(LlamaForCausalLM(c).to(torch.bfloat16).eval().state_dict())
    kv=stack.enter_context(PagedKVRuntime(layer_count=1,num_query_heads=4,num_kv_heads=2,head_dim=4,
        page_count=2,page_size=16,dtype=torch.bfloat16,device="cpu",allow_reference=True))
    executor=Llama31DecodeExecutor(c,w,kv_cache=kv,top_k=1);stack.callback(executor.close)
    s=ContinuousBatchScheduler(kv,executor,ResidentCPUModelRuntime(w),max_active=2,max_batch_size=2,
                               prefill_chunk_tokens=16,max_context_tokens=64)
    stack.callback(s.close)
    return s


class D1ResourceAccounting(unittest.TestCase):
    def test_exact_workspace_and_one_byte_short_rejects(self):
        e=DenseRankBudget(40,12,8,60,12,16,8,36,16,32,100)
        env=RankEnvelope(e,16,8,16)
        env.check_step(8,16);env.check_live(resident=12,transfers=16,workspace=8,kv=16,pinned=12,pageable=40)
        with self.assertRaises(BufferError): env.check_step(8,17)
        with self.assertRaises(BufferError): env.check_step(9,16)
        with self.assertRaises(BufferError): env.check_live(resident=12,transfers=16,workspace=9,kv=16,pinned=12,pageable=40)
        with self.assertRaises(ValueError): RankEnvelope(replace(e,gpu_total_bytes=99),16,8,16)
        with self.assertRaises(ValueError): RankEnvelope(replace(e,host_total_bytes=72),16,8,16)

    def test_exact_page_budget_cancel_failed_proof_then_retry_releases_one_owner(self):
        with ExitStack() as st,torch.inference_mode():
            s=setup(st);sm=SamplingConfig(top_k=1,max_new_tokens=2)
            s.submit(1,list(range(1,31)),sm);s.submit(2,[3],sm)
            self.assertEqual(s.admit(),[1]);s.step()
            live=capture_dense_resources(s)
            self.assertEqual(live["kv"]["reserved_request_pages"],2)
            self.assertGreater(live["kv"]["live_bytes"],0)
            self.assertEqual(live["ownership"]["queued"],1)
            self.assertFalse(s.admit())
            with patch.object(s.kv_runtime,"quiesce",side_effect=RuntimeError("fence proof unavailable")):
                with self.assertRaisesRegex(RuntimeError,"fence proof"):s.cancel(1)
            held=capture_dense_resources(s)
            self.assertEqual(held["ownership"]["cancelling"],1)
            self.assertEqual(held["kv"]["reserved_request_pages"],2)
            self.assertTrue(s.can_retry_cancel(1));self.assertFalse(s.admit())
            s.cancel(1);s.retire(1);self.assertEqual(s.admit(),[2])
            s.cancel(2);s.retire(2);end=capture_dense_resources(s)
            require_empty(end,gpu=False);self.assertIsNone(end["allocator"])
            with self.assertRaises(ValueError):require_empty(end,gpu=True)
            with self.assertRaises(ValueError):s.submit(3,list(range(1,32)),sm)

    def test_missing_counts_lost_outcomes_and_drift_fail_closed(self):
        with ExitStack() as st:
            s=setup(st);one=capture_dense_resources(s)
        c=dict(submitted=3,finished=2,cancelled=1,failed=0,replacements=1,cross_page=1,mixed_lengths=1)
        second={**one,"time":one["time"]+1}
        self.assertEqual(validate_soak([one,second],c,gpu=False),"CPU_LIFECYCLE_ONLY")
        with self.assertRaises(ValueError):validate_soak([one,second],dict(c,submitted=4),gpu=False)
        with self.assertRaises(ValueError):validate_soak([one,{**second,"ownership":{}}],c,gpu=False)
        with self.assertRaises(ValueError):validate_soak([one,{**second,"rss":one["rss"]+2**30}],c,gpu=False)
        growing=[{**one,"rss":one["rss"]+i,"time":one["time"]+i} for i in range(4)]
        with self.assertRaisesRegex(ValueError,"grows"):validate_soak(growing,c,gpu=False)
        with self.assertRaises(ValueError):validate_soak([one,second],c,gpu=True)

    def test_unbound_cuda_label_and_unbound_wave_counts_never_issue_qualification(self):
        from layer_streaming.resource_accounting import _LiveGPURun
        from types import SimpleNamespace
        with ExitStack() as st:
            s=setup(st);a=capture_dense_resources(s)
            with self.assertRaisesRegex(ValueError,"CPU"):
                _LiveGPURun(s,{}, {}, lambda: {}, lambda dev: {})
        c=dict(submitted=1010,finished=1000,cancelled=10,failed=0,replacements=10,cross_page=1,mixed_lengths=1)
        forged=[{**a,"device":"cuda:0","time":3600.0*i,"card":{"anything":True},
                   "allocator":{"active":1,"reserved":2,"peak_active":1,"peak_reserved":2}} for i in range(9)]
        with self.assertRaisesRegex(ValueError,"live receipts"):validate_soak(forged,c,gpu=True)
        with self.assertRaisesRegex(ValueError,"live receipts"):validate_soak(forged,c,gpu=True,live_run=SimpleNamespace())

    def test_wave_checker_requires_matching_scheduler_and_serial_tokens(self):
        from layer_streaming.resource_accounting import _LiveGPURun
        import threading
        from types import SimpleNamespace as S
        # Isolated event validator only; never construct a GPU qualification.
        check=object.__new__(_LiveGPURun); check.s=S(_lock=threading.RLock(),recent=[(2,"cancelled"),(3,"finished"),(4,"finished")])
        check.begin_waves({"a":[3,5],"b":[2,4]},("a","b"),1)
        def row(id,k,status,ts):return {"request_id":id,"sample_id":k,"status":status,"token_ids":ts}
        rows=[row(2,"a","cancelled",[3]),row(3,"b","finished",[2,4]),row(4,"a","finished",[3,5])]
        with self.assertRaisesRegex(ValueError,"replacement wave"):check.accept_wave(rows,True)
        check.s.active=[S(request_id=3,status="active")]
        w=check.begin_refill();w.submitted(2);w.submitted(3);w.cancelled(2);w.submitted(4);w.admitted([4])
        with self.assertRaisesRegex(ValueError,"same-work-item"):check.accept_wave(rows,True)
        w.work_completed([3,4],[(2,),(1,)],"decode")
        for bad in ([*rows[:2]], [rows[0],rows[1],dict(rows[2],request_id=3)],
                    [dict(rows[0],token_ids=[3,5]),*rows[1:]], [rows[0],dict(rows[1],token_ids=[1,4]),rows[2]]):
            with self.assertRaises(ValueError):check.accept_wave(bad,True)
        check.accept_wave(rows,True);self.assertEqual(check._counts["finished"],2)
        with self.assertRaises(ValueError):check.accept_wave(rows,True)

    def test_replacement_after_survivor_retires_never_counts_as_inflight(self):
        from types import SimpleNamespace as S
        from layer_streaming.qualification_refill import InFlightRefill
        s=S(active=[S(request_id=9,status="active")])
        w=InFlightRefill(s,2)
        w.submitted(8);w.submitted(9);w.cancelled(8)
        s.active=[]
        with self.assertRaisesRegex(ValueError,"after survivors retired"):w.submitted(10)
        with self.assertRaisesRegex(ValueError,"same-work-item"):w.verify([])
