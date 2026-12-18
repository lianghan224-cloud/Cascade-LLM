"""CPU proof of exact packing, scheduler control flow, and CLI plan gates.

No Torch required here. Native op PyTorch integration is tested separately
by test_native_b2_provider.py with real CPU tensors and mocked CUDA.
"""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from collections import deque
from dataclasses import dataclass, field, replace
from io import StringIO
import json
import math
import os
from pathlib import Path
import runpy
import sys
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PACK=ROOT/"layer_streaming/attention/paged/native_flash_sdpa_b2_pack.py"
SCHED=ROOT/"layer_streaming/batch_scheduler.py"
SCHEDULE=ROOT/"layer_streaming/batch_schedule.py"
COMPAT=ROOT/"layer_streaming/batch_schedule_compat.py"
CLI=ROOT/"tools/serve_gloo_pp_cpu.py"
NAME="native_flash_sdpa_decode_b2"


def selected_defs(path,names):
    source=ast.parse(path.read_bytes(),filename=str(path))
    source.body=[n for n in source.body if getattr(n,"name",None) in names]
    return compile(source,str(path),"exec")


class Backend:
    phase_separated_native_b2=True
    name=NAME
    workspace_bytes=4 << 20
    admission_profile=SimpleNamespace(
        prefill_provider="gather_sdpa_prefill", prefill_workloads=("full_prefill",),
        failure_fallback=False, max_visible_length=64, max_request_length=64, page_size=16,
        phase_provider=lambda workload: {"full_prefill":"gather_sdpa_prefill","decode":NAME}.get(workload),
    )


class BaseLlama:
    config=SimpleNamespace(vocab_size=128256,max_position_embeddings=131072)
    requestwise_linear=True
    top_k=10

    def __init__(self):
        self.kv_cache=object()


class MockRaggedCache:
    def __init__(self,runtime,states): self.states=states


class MockGenerator:
    def __init__(self,device): pass
    def manual_seed(self,seed): return self


@dataclass
class Sampling:
    max_new_tokens: int=3
    min_new_tokens: int=0
    top_k: int=10
    temperature: float=0
    top_p: float=1.0
    min_p: float=0
    repetition_penalty: float=1.0
    presence_penalty: float=0
    frequency_penalty: float=0
    repetition_window: int=0

    def as_dict(self): return vars(self)
    def validate(self): return self


class MockRuntime:
    active_tier_enabled=False
    selection=SimpleNamespace(name="dense")
    page_size=16
    page_pool=SimpleNamespace(page_count=8,free_pages=8,reserved_free_pages=0)

    def __init__(self,backend):
        self.attention_backend=backend
        self.live=set()
        self.released=[]

    def create_request(self,length,request_id):
        self.live.add(request_id)
        return SimpleNamespace(request_id=request_id,
                               sequence_length=0,block_table=SimpleNamespace(handles=[]))

    def quiesce(self): pass
    def release(self,state):
        self.live.remove(state.request_id)
        self.released.append(state.request_id)


def probe_modules():
    b=ModuleType("offline_b2_probe.attention.paged.native_flash_sdpa_b2")
    b.NativeFlashSDPAB2DecodeBackend=Backend
    l=ModuleType("offline_b2_probe.llama31")
    l.Llama31DecodeExecutor=BaseLlama
    return {m.__name__:m for m in (b,l)}


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.fail=False
        self.executor=BaseLlama()

        def invoke(executor, runtime, ids, tokens, pos):
            lens=tuple(map(len,tokens))
            self.calls.append((tuple(ids),lens,tuple(p[0] for p in pos)))
            if self.fail and lens==(1,1):
                raise RuntimeError("synthetic operator failure")
            for s,l in zip(executor.kv_cache.states,lens): s.sequence_length+=l
            return dict((i,(np.ones(10),np.arange(10))) for i in ids)

        module=ModuleType("offline_b2_probe.scheduler")
        module.__package__="offline_b2_probe"
        ns=dict(torch=SimpleNamespace(Generator=MockGenerator),deque=deque,threading=threading,
                dataclass=dataclass,field=field,run_batch_work_item=invoke,
                SamplingConfig=Sampling,select_next_token=lambda *a,**kw:np.int64(19),
                pages_for_tokens=lambda n,p:math.ceil(n/p),
                decide_admission=lambda *a:SimpleNamespace(admitted=True),
                RaggedBatchKVCache=MockRaggedCache)
        module.__dict__.update(ns)
        self.addCleanup(patch.stopall)
        schedule=ModuleType("offline_b2_probe.batch_schedule")
        compat=ModuleType("offline_b2_probe.batch_schedule_compat")
        compat.__package__="offline_b2_probe"
        patch.dict(sys.modules,{**probe_modules(),module.__name__:module,
                                schedule.__name__:schedule,compat.__name__:compat}).start()
        for source,target in ((SCHEDULE,schedule),(COMPAT,compat)):
            exec(compile(source.read_bytes(),str(source),"exec"),target.__dict__)
        module.prepare_batch_schedule=compat.prepare_batch_schedule
        exec(selected_defs(SCHED,{"ContinuousBatchScheduler","BatchRequest",
                                   "BatchAdmissionQueueFull"}),module.__dict__)
        self.cls=module.ContinuousBatchScheduler
        self.kv=MockRuntime(Backend())
        self.rt=SimpleNamespace(device="cpu")
        self.cache=self.executor.kv_cache

    def make(self):
        return self.cls(self.kv,self.executor,self.rt,max_active=2,
                        max_batch_size=2,prefill_chunk_tokens=64)

    def test_pair_then_cancel_and_clean_singleton_tick(self):
        s=self.make()
        s.submit(1,range(15))
        s.submit(2,range(17))
        self.assertEqual(s.step(),{1:19})
        self.assertEqual(s.step(),{2:19})
        self.assertEqual(s.step(),{1:19,2:19})
        self.assertEqual(self.calls[-1],((1,2),(1,1),(15,17)))
        s.cancel(2)
        self.assertEqual(s.step(),{1:19})
        self.assertEqual(self.calls[-1],((1,),(1,),(16,)))
        self.assertEqual(set(self.kv.released),{1,2})
        self.assertFalse(self.kv.live)
        self.assertIs(self.executor.kv_cache,self.cache)

    def test_failure_no_retry_releases_both_and_restores_cache(self):
        s=self.make()
        s.submit(1,range(15));s.submit(2,range(17))
        s.step();s.step()
        self.fail=True
        with self.assertRaisesRegex(RuntimeError,"synthetic operator failure"): s.step()
        self.assertEqual(len(self.calls),3)
        self.assertEqual(self.calls[-1][1],(1,1))
        self.assertFalse(self.kv.live)
        self.assertIs(self.executor.kv_cache,self.cache)
        self.assertEqual(s.step(),{})

    def test_unbounded_prefills_cannot_starve_survivor_and_limit_precedes_admit(self):
        s=self.make()
        with self.assertRaisesRegex(ValueError,"context"):
            s.submit(99,range(64),Sampling(max_new_tokens=1))
        self.assertFalse(self.kv.live)
        s.submit(1,range(15),Sampling(max_new_tokens=5))
        for r in (2,3,4,5): s.submit(r,(0,),Sampling(max_new_tokens=1))
        s.step();s.step();s.step()
        self.assertEqual(self.calls[:3],[((1,),(15,),(0,)),((2,),(1,),(0,)),((1,),(1,),(15,))])
        s.close()
        self.assertFalse(self.kv.live)

    def test_legacy_scheduler_still_batches_prefills(self):
        self.kv.attention_backend=object()
        s=self.make()
        s.submit(1,range(15));s.submit(2,range(17))
        self.assertEqual(s.step(),{1:19,2:19})
        self.assertEqual(self.calls[-1],((1,2),(15,17),(0,0)))
        s.close()


class PackTests(unittest.TestCase):
    def test_unequal_cross_page_bits_and_empty_slot_echo(self):
        p=runpy.run_path(str(PACK))
        d=p["DensePages"]((0,2,5),(6,2,4,1,5),(0,1,0,1,2),(16,1,16,16,3))
        snap=p["Snapshot"]((1,2),(1,1),(17,35),(1,1),(17,35),(0,1,2),(16,34),(1,3),
                           (),(),d,d,True,"dense")
        plan=p["build_lookup"](snap,8)
        self.assertEqual(plan.k_indptr,(0,17,52))
        for seed in (1,2):
            rng=np.random.default_rng(seed)
            x=rng.integers(0,2**16,(8,8,16,128),dtype=np.uint16)
            x[2,:,1:,:]=0x7fc1;x[5,:,3:,:]=0x7fc1
            packed=x.reshape(-1,128)[np.asarray(plan.flat,dtype=np.int64)].reshape(-1,32,128)
            expected=np.concatenate((x[6].transpose(1,0,2),x[2,:,:1].transpose(1,0,2),
                                     x[4].transpose(1,0,2),x[1].transpose(1,0,2),
                                     x[5,:,:3].transpose(1,0,2))).repeat(4,axis=1)
            np.testing.assert_array_equal(packed,expected)
        for snap_bad in (replace(snap,append_offsets=(0,2)),
                         replace(snap,positions=(15,34)),
                         replace(snap,selected=replace(d,physical=(6,2,4,1,2)))):
            with self.assertRaises(ValueError): p["build_lookup"](snap_bad,8)
        echoed=replace(snap,append_pages=(2,5),append_offsets=(0,2))
        self.assertEqual(p["build_lookup"](echoed,8),plan)


class CLIPlanTests(unittest.TestCase):
    def test_exact_cli_plan_tuples_and_negative_options(self):
        config=SimpleNamespace(model_type="llama",hidden_size=4096,intermediate_size=14336,
              num_hidden_layers=32,num_attention_heads=32,num_key_value_heads=8,vocab_size=128256,
              hidden_act="silu",rope_scaling={"rope_type":"llama3"},torch_dtype="bf16",
              tie_word_embeddings=False,max_position_embeddings=131072)
        record=[]
        def budget(*a,**kw):
            record.append(kw)
            return None,SimpleNamespace(as_dict=lambda:kw)
        fromenum=SimpleNamespace(RESIDENT=SimpleNamespace(value="resident"),
                                 STREAMED=SimpleNamespace(value="streamed"))
        ns=dict(argparse=argparse,json=json,os=os,Path=Path,
                torch=SimpleNamespace(bfloat16="bf16",tensor=lambda *a,**k:SimpleNamespace(element_size=lambda:2)),
                parse_cuda_device=lambda d:d,
                require_visible_cuda=lambda *a:self.fail("plan-only touched CUDA"),
                LlamaConfig=SimpleNamespace(from_pretrained=lambda *a,**k:config),
                ExecutionPolicy=lambda **k:SimpleNamespace(**k),PlacementMode=fromenum,
                LlamaModelAdapter=lambda:SimpleNamespace(build_execution_plan=lambda *a:SimpleNamespace(aliases={},weights={})),
                CheckpointManifest=SimpleNamespace(from_path=lambda *a,**k:SimpleNamespace(
                   validate=lambda *a,**k:SimpleNamespace(raise_for_error=lambda:None))),
                plan_pipeline_ranks=lambda p,d,l:(SimpleNamespace(rank=0,layer_start=0,layer_stop=32,
                   host_weight_bytes=0,resident_weight_bytes=0,kv_layer_ids=list(range(32))),),
                plan_dense_rank_budget=budget)
        exec(selected_defs(CLI,{"main"}),ns)
        base=["--checkpoint","unused","--mode","single","--device","cuda",
              "--max-active","2","--max-batch-size","2","--prefill-chunk-tokens","64","--plan-only"]
        paged=ModuleType("layer_streaming.attention.paged")
        registry=object()
        paged.default_paged_registry=lambda:registry
        resolver=ModuleType("layer_streaming.batch_service_plan")
        def resolve(source, *, decode, prefill):
            self.assertIs(source,registry)
            self.assertEqual((decode,prefill),(NAME,"gather_sdpa_prefill"))
            capability=SimpleNamespace(decode_widths=(1,2),full_prefill_tokens=64,
                                       reservation_tokens=64,page_size=16)
            return SimpleNamespace(capability=capability,min_pages=8,decode=decode,prefill=prefill,
                                   qualify_model=lambda config,**opts:SimpleNamespace(adapter=ns["LlamaModelAdapter"]()),
                                   decode_workspace_bytes=4 << 20,prefill_workspace_bytes=0)
        resolver.resolve_phased_batch_service=resolve
        modules={item.__name__:item for item in (paged,resolver)}
        for suffix,name in (("b2",NAME),("b2_2k",NAME+"_2k"),
                            ("b2_2k_serial",NAME+"_2k_serial_attention"),
                            ("b4_short","native_flash_sdpa_decode_b4_short")):
            item=ModuleType("layer_streaming.attention.paged.native_flash_sdpa_"+suffix)
            item.NAME=name
            modules[item.__name__]=item
        with patch.object(Path,"read_text",return_value='{"model_type":"llama"}'), \
             patch.dict(sys.modules,modules):
            for extra,cap in (([],128),(["--native-b2"],64)):
                out=StringIO()
                with redirect_stdout(out): ns["main"](base+extra)
                self.assertEqual(record[-1]["max_batch_tokens"],cap)
                report=json.loads(out.getvalue())
                self.assertEqual(("native_b2" in report), bool(extra))
                if extra:
                    self.assertEqual(report["native_b2"]["decode"],NAME)
                    self.assertEqual(report["lm_head"],"resident")
                    self.assertEqual(record[-1]["gpu_weight_budget_bytes"],3072 << 20)
                    self.assertTrue(record[-1]["requestwise_linear"])
            for override_args in (["--max-batch-size","4"],["--host","0.0.0.0"],
                                  ["--prefill-chunk-tokens","32"],["--aligned-bf16"],
                                  ["--kv-attention-backend","native_flash_sdpa_decode"]):
                with self.subTest(override_args=override_args),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                    ns["main"](base+["--native-b2"]+override_args)


if __name__=="__main__": unittest.main()
