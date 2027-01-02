"""Bounded CPU fixtures. Never represent a real allocation or GPU grade."""
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace as NS
import threading
from unittest import TestCase
from unittest.mock import patch
import torch

from layer_streaming import batch_scheduler as bs, dense_fusion, execution_precision as policy
from layer_streaming.batch_schedule import BatchSchedule, BatchScheduleCapability, RAGGED_CHUNKS
from layer_streaming.service import StreamingBatchService, BatchDemandPolicy
from tools import t06_control as control
from tools import l40s_rental as rental
from .test_batch_scheduler import FakeKVRuntime


def row():
    return dict(policy.contract()["required"],thread=threading.get_native_id(),pid=os.getpid(),
                cuda_autocast_dtype="torch.float16",cudnn_sdp=False,
                env=dict.fromkeys(policy.contract()["env"]))


class Execution(TestCase):
    def test_precision_policy_rejects_flag_drift_or_wrong_worker(self):
        item=row()
        step=dict(thread=item["thread"],precision=item)
        for k,v in policy.contract()["required"].items():
            forged=dict(step,precision=dict(item,**{k:not v if type(v) is bool else "other"}))
            with self.subTest(field=k),self.assertRaises(ValueError):
                policy.verify_observations([forged],item)
        for forged in (dict(step,thread=0),dict(step,precision=dict(item,pid=os.getpid()+1)),
                       dict(step,precision=dict(item,env=dict(item["env"],TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1")))):
            with self.assertRaises(ValueError):
                policy.verify_observations([forged],item,pid=os.getpid())
        with self.assertRaises(ValueError):
            policy.verify_observations([step],dict(item,bf16_reduced=False))

    def test_worker_scope_failure_must_reach_service_close(self):
        from contextlib import contextmanager
        for fail_in in ("open","close"):
            with dense_fusion.fusion_scope(["qkv"]):
                svc=StreamingBatchService(NS(close=lambda:None))
            @contextmanager
            def fault(names, observer=None):
                self.assertEqual(names, svc._worker_fusions)
                self.assertIsNone(observer)
                if fail_in=="open":
                    raise RuntimeError("open failure")
                yield
                raise RuntimeError("close failure")
            with patch.object(dense_fusion,"fusion_scope",fault):
                svc._start_background()
                with self.assertRaisesRegex(RuntimeError,fail_in+" failure"):
                    svc.close()
                self.assertFalse(svc.is_ready())
                self.assertIsNone(svc._pump_thread)
                self.assertIn(fail_in+" failure",svc.cleanup_errors[-1][1])

    def test_failed_or_live_observer_does_not_detach(self):
        from layer_streaming.kv.runtime import PagedKVRuntime
        sink=object()
        m=NS(_route_event_sink=sink,pending_attention_fence_ids=lambda:(),_route_event_ids={})
        k=NS(_check_open=lambda:None,_metrics=m,_lock=threading.Lock(),request_table={},
             page_pool=NS(allocated_pages=0))
        detach=PagedKVRuntime.detach_attention_route_events
        for where,key,x in [(m,"_route_event_ids",{2:4}),(m,"pending_attention_fence_ids",lambda:(1,)),
                            (k,"request_table",{1:2}),(k.page_pool,"allocated_pages",1)]:
            with patch.object(where,key,x),self.assertRaises(RuntimeError):
                detach(k,sink)
        with self.assertRaises(RuntimeError):
            detach(k,object())
        detach(k,sink)
        self.assertIsNone(m._route_event_sink)

    def test_ordinary_scheduler_serving_and_verification(self):
        rt=NS(device=torch.device("cpu"),_capture_transfers=False,steps=0)
        rt.transfer_stats=lambda:dict(completed_work_items=rt.steps,failed_or_quarantined=False,
                                     capture_errors=0,owned_transfer_slots_live=0)
        kv=FakeKVRuntime(64)
        kv._metrics=NS(_route_event_sink=None)
        kv.quiesce=lambda:dict(active_requests=0,kv_pool_allocated_pages=0,total_pin_count=0,
                                pending_append_fences=0,pending_attention_fences=0,provider_fallback_count=0)
        cap=BatchScheduleCapability(RAGGED_CHUNKS,range(1,3),2,16,16,2,2,
            phase_routes=(("prefill","fake"),("decode","fake")))
        ex=NS(top_k=1,kv_cache=None,logits_observer=None,config=NS(vocab_size=8))
        requests=[dict(prompt_ids=[4,2],forced_ids=[5,7]),dict(prompt_ids=[2],forced_ids=[5,7])]
        outputs={(i,t):torch.nn.functional.one_hot(torch.tensor(5),8).float()
                 for i in (1,2) for t in range(3)}
        steps=[dict(owners=[1,2],start_positions=pos,q_lengths=q,emitted=[[1,5],[2,5]],
                    thread=threading.get_native_id(),precision=row(),phase="prefill" if not j else "decode")
               for j,(pos,q) in enumerate([([0,0],[2,1]),([2,1],[1,1]),([3,2],[1,1])])]
        doc=dict(steps=steps,card=row(),binding=dict(pid=os.getpid()),logits_sha256="fixture",
                 identity=dict(configured_limits=dict(prefill_chunk_tokens=2)),vocab_size=8,
                 fusion_names=["qkv"])
        def work(ex,rt,owners,tok,pos):
            self.assertIsNone(dense_fusion.current().observer)
            self.assertEqual(dense_fusion.selected(),("qkv",))
            rt.steps+=1
            for state,ts in zip(ex.kv_cache.states,tok):
                state.sequence_length+=len(ts)
            return {i:(torch.tensor([1.]),torch.tensor([5])) for i in owners}
        with patch.object(bs,"prepare_batch_schedule",return_value=BatchSchedule(cap,8,2,2,2,16,4,2)), \
                patch.object(bs,"run_batch_work_item",side_effect=work),patch.object(policy,"observe",side_effect=row), \
                dense_fusion.fusion_scope(["qkv"],self.fail):
            s=bs.ContinuousBatchScheduler(kv,ex,rt)
            s.precision_policy=policy.WorkerPolicy()
            svc=StreamingBatchService(s,pull_delivery=True,batch_demand_policy=BatchDemandPolicy(15))
            try:
                actual=control.measure(svc,requests,doc,outputs,lambda:None)
                self.assertEqual(rt.steps,9)
                self.assertEqual(len(kv.released),4)
            finally:
                svc.close()
        for change in (lambda x:x["workers"][1].update(owners=[4,3]),
                       lambda x:x.update(scope="full_free"),
                       lambda x:x["service"][0]["request"]["sampling"].update(top_k=True),
                       lambda x:x["workers"][1].update(thread=9,precision=dict(row(),thread=9)),
                       lambda x:x["service"][1]["tokens"].__setitem__(0,3),
                       lambda x:x["service"][1].update(tpot_ns=float("nan")),
                       lambda x:x["service"][0]["workers"][0].update(fusions=[]),
                       lambda x:x["teacher"].pop(),
                       lambda x:x["workers"][0]["precision"].update(autocast_cpu=True)):
            bad=deepcopy(actual)
            change(bad)
            with self.assertRaises(ValueError):
                control.verify(bad,requests,doc,outputs)

    def test_synthetic_large_plus_guard(self):
        import json
        from tools.t06_large_plan import ARMS
        cfg=json.loads((Path(__file__).resolve().parents[1]/"deployment"/"l40s"/"site.template.json").read_text())
        cfg.update(run_large=True,run_large_plus=True,pins_sha256="p")
        gb=rental.GIB
        rank=dict(host_total_bytes=136*gb,host_pinned_bytes=2*gb,gpu_total_bytes=34*gb)
        service=dict(ranks=[dict(streaming_budget=rank)])
        plan=dict(sm="sm89",panels=dict(case=dict(service=service,minimum_free_disk_bytes=26*gb)),
                  large_plus=dict(hf_available_exclusive_min_bytes=200*gb,pins_sha256="p",
                                  controls={a:dict(receipt=service) for a in ARMS}))
        obs=dict(capacity=224*gb,available=200*gb+1,memlock=8*gb,cpu=4)
        self.assertEqual(rental.plus_reserve(),3690)
        self.assertEqual(rental.budget(cfg,plan,obs,80*gb,large=True)["min_available"],200*gb+1)
        for change in (dict(available=200*gb),dict(memlock=8*gb-1),dict(cpu=3)):
            with self.assertRaises(ValueError):
                rental.budget(cfg,plan,dict(obs,**change),80*gb,large=True)
        for change in (dict(pins_sha256="wrong"),dict(compute_compare=True),dict(run_large=False)):
            with self.assertRaises(ValueError):
                rental.budget(dict(cfg,**change),plan,obs,80*gb,large=True)
