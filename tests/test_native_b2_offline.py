"""CPU proof of exact packing, scheduler control flow, and CLI plan gates.

Scheduler/pack are CPU-only. CLI uses actual config resolution and plan construction.
Native op PyTorch integration is tested separately
by test_native_b2_provider.py with real CPU tensors and mocked CUDA.
"""
import argparse
import ast
from contextlib import redirect_stderr, redirect_stdout
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum
from inspect import getattr_static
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
    @classmethod
    def legacy(cls, runtime, states): return cls(runtime, states)
    def __init__(self,runtime,states): self.states=states


class MockGenerator:
    def __init__(self,device): pass
    def manual_seed(self,seed): return self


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
                getattr_static=getattr_static,Iterable=Iterable,Mapping=Mapping,
                dataclass=dataclass,field=field,run_batch_work_item=invoke,
                IntEnum=IntEnum, math=math, select_next_token=lambda *a,**kw:np.int64(19),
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
        legacy = ModuleType("offline_b2_probe.legacy_schedule_capability")
        legacy.__package__ = "offline_b2_probe"
        patch.dict(sys.modules, {legacy.__name__: legacy}).start()
        for source,target in ((SCHEDULE,schedule),(COMPAT.with_name("legacy_schedule_capability.py"),legacy),(COMPAT,compat)):
            exec(compile(source.read_bytes(),str(source),"exec"),target.__dict__)
        module.WorkItemMeta=schedule.WorkItemMeta
        module.RAGGED_CHUNKS=schedule.RAGGED_CHUNKS
        module.pack_prefill_chunks=schedule.pack_prefill_chunks
        module.prepare_batch_schedule=compat.prepare_batch_schedule
        exec(selected_defs(SCHED.with_name("chat.py"),
                           {"legal_candidates", "_eos_ids", "validated_stop_ids", "_Default",
                            "SamplingConfig"}), module.__dict__)

        @dataclass
        class Sampling(module.SamplingConfig):
            max_new_tokens: int = 3
            repetition_window: int = 0

        self.Sampling = module.SamplingConfig = Sampling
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
            s.submit(99,range(64),self.Sampling(max_new_tokens=1))
        self.assertFalse(self.kv.live)
        s.submit(1,range(15),self.Sampling(max_new_tokens=5))
        for r in (2,3,4,5): s.submit(r,(0,),self.Sampling(max_new_tokens=1))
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
        from tempfile import TemporaryDirectory
        from tools import serve_gloo_pp_cpu as cli
        from tests.test_batch_service_plan import checkpoint_config
        # Exercise the real parser, model resolver, service capability and
        # resource budget. Only checkpoint payload I/O is stubbed.
        with TemporaryDirectory() as directory:
            checkpoint_config().save_pretrained(directory)
            base=["--checkpoint",directory,"--mode","single","--device","cuda",
                  "--max-active","2","--max-batch-size","2","--prefill-chunk-tokens","64","--plan-only"]
            with patch.object(cli,"CheckpointManifest") as manifest, \
                 patch.object(cli,"require_visible_cuda",side_effect=AssertionError("plan-only touched CUDA")), \
                 patch.object(cli,"plan_dense_rank_budget",wraps=cli.plan_dense_rank_budget) as budget:
                for extra,cap in (([],128),(["--native-b2"],64)):
                    out=StringIO()
                    with redirect_stdout(out): cli.main(base+extra)
                    kw=budget.call_args.kwargs
                    self.assertEqual(kw["max_batch_tokens"],cap)
                    report=json.loads(out.getvalue())
                    self.assertEqual(("native_b2" in report),bool(extra))
                    if extra:
                        self.assertEqual(report["native_b2"]["decode"],NAME)
                        self.assertEqual(report["lm_head"],"resident")
                        self.assertEqual(kw["gpu_weight_budget_bytes"],3072 << 20)
                        self.assertTrue(kw["requestwise_linear"])
                self.assertEqual(manifest.from_path.call_count,2)
                for overrides in (["--max-batch-size","4"],["--host","0.0.0.0"],
                                  ["--prefill-chunk-tokens","32"],["--aligned-bf16"],
                                  ["--kv-attention-backend","native_flash_sdpa_decode"]):
                    with self.subTest(args=overrides),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                        cli.main(base+["--native-b2"]+overrides)


if __name__=="__main__": unittest.main()
