"""Device-free negative fixtures. A synthetic trace is never a GPU result."""
from copy import deepcopy
import unittest
from types import SimpleNamespace as NS

from tools import t07_device as device, t07_selection as s, t07_perf as perf
from tools.practical_bench import validate_physical


def entry():
    return dict(profile="native_practical_sdpa",limits=dict(prefetch_depth=2),
                native=dict(sm="sm89",prefill_batch_tokens=128))


def chrome():
    events=[]
    def add(cat,name,start,dur,**args):
        events.append(dict(ph="X",cat=cat,name=name,pid=7,tid=3,ts=start,dur=dur,args=args))
    for i,(label,target) in enumerate(device.EXPECTED.items(),1):
        t=i*20
        add("user_annotation",device.PREFIX+label,t,15)
        if target.startswith("aten::"):
            add("cpu_op",target,t+1,12,**{"Input Dims":[[2,32,3,128],[2,32,17,128],[2,32,17,128]]})
        launch="cuLaunchCooperativeKernel" if label=="head" else "cudaLaunchKernel"
        add("cuda_driver",launch,t+2,1,correlation=i)
        add("kernel",target,t+7,4,device=0,stream=5,correlation=i)
    return dict(traceEvents=events)


class Offline(unittest.TestCase):
    def test_selection_and_frozen_conflicts(self):
        base=entry()
        for key,(linear,attention) in s.ARMS.items():
            for depth in (0,2):
                self.assertEqual(s.selection(s.select(base,key,(),depth)),(linear,attention,(),depth))
        self.assertEqual(base,entry())
        complete=s.select(base,"D",s.FUSIONS)
        for name in s.KEYS:
            bad=deepcopy(complete)
            del bad["native"][name]
            with self.assertRaises(ValueError):s.selection(bad)
        for field,value in (("precision_sha256","1"*64),("sm","sm86"),("fusions",["bad"]),
                            ("fusions",["qkv","qkv"]),("dense_compute_mode","requestwise")):
            bad=deepcopy(complete)
            bad["native"][field]=value
            with self.assertRaises(ValueError):s.selection(bad)
        for key,names,depth in (("A",["qkv"],2),("C",["gate_up"],0),("D",[],False),("E",[],2)):
            with self.assertRaises(ValueError):s.select(base,key,names,depth)
        with self.assertRaises(ValueError):s.select(complete,"D")

    def test_g1_missing_gpu_wrong_mask_wrong_stream_and_correlations(self):
        self.assertEqual(set(device.activity(chrome(),7)),set(device.EXPECTED))
        for tamper in ("cpu_only","geometry","math","launch","device","thread","head","extra"):
            raw=chrome()
            events=raw["traceEvents"]
            if tamper=="cpu_only":raw["traceEvents"]=[e for e in events if e["cat"]!="kernel"]
            if tamper=="geometry":events[-3]["args"]["Input Dims"][0][0]=1
            if tamper=="math":events[-3]["name"]="aten::_scaled_dot_product_attention_math"
            if tamper=="launch":events[-2]["args"]["correlation"]=8
            if tamper=="device":events[-1]["args"]["device"]=1
            if tamper=="thread":events[-2]["tid"]=4
            if tamper=="head":events[-5]["name"]="aten::mm"
            if tamper=="extra":events.append(deepcopy(events[-1]))
            with self.assertRaises((KeyError,ValueError),msg=tamper):device.activity(raw,7)

    def test_suffix_probe_restores_original_owner_order(self):
        try:import torch
        except ImportError:self.skipTest("requires CPU torch")
        from contextlib import nullcontext
        from tools.t07_device import suffix_probe
        for dtype in (torch.float32,torch.bfloat16):
            actual,expect=suffix_probe(torch,dict(device="cpu",dtype=dtype),lambda key:nullcontext())
            torch.testing.assert_close(actual.float(),expect,rtol=0,atol=.009)

    def test_transfer_counter_is_not_a_dma_witness(self):
        def event(cat,name,t):
            return dict(ph="X",pid=2,tid=11,ts=t,dur=2,cat=cat,name=name,
                        args=dict(device=0,stream=1,correlation=9,bytes=4096))
        events=[event("cuda_runtime","cudaMemcpyAsync",10),event("gpu_memcpy","Memcpy HtoD",13)]
        self.assertEqual(perf._dma(dict(traceEvents=events),2,[4096],1)["bytes"],4096)
        for evs in ([events[0]],[events[1]],events+[events[1]]):
            with self.assertRaises(ValueError):perf._dma(dict(traceEvents=evs),2,[4096],1)

    def test_real_emit_rows_and_phase_timing(self):
        trials=dict(steps=[dict(elapsed_ns=(i+1)*5,emitted=[[1,i],[2,9+i]]) for i in range(4)])
        plan=NS(steps=[NS(phase="decode" if i else "prefill",selected=[(1,i),(2,i)]) for i in range(4)])
        req=[dict(tokens=list(range(start,start+4))) for start in (0,9)]
        result=perf._summary(trials,plan,req)
        self.assertEqual(result["ttft_ns"],[5,5])
        self.assertEqual(result["work_ns"],dict(prefill=5,decode=15))
        self.assertEqual(result["tpot_ns"],[5.,5.])
        for kind in ("drop","time","token","id"):
            bad=deepcopy(trials)
            last=bad["steps"][-1]
            if kind=="drop":bad["steps"].pop()
            if kind=="time":last["elapsed_ns"]=15
            if kind=="token":last["emitted"][0][1]=2
            if kind=="id":last["emitted"][0][0]=2
            with self.assertRaises(ValueError):perf._summary(bad,plan,req)

    def test_physical_widths_must_follow_independent_bucket_order(self):
        from unittest.mock import patch
        plan=NS(layers=2,steps=[NS(phase="prefill",starts=(0,0),lengths=(1025,17),owners=(2,3)),
                               NS(phase="decode",starts=(128,129),lengths=(1,1),owners=(2,3))])
        def row(widths):
            return dict(physical_widths=widths,physical_width=max(widths),
                        operator_calls=len(widths),max_scheduled_requests=2)
        proof=dict(prefill=row([1]*4),decode=row([2]*2))
        with patch("tools.t06_gemm_proof.plan_for_case",return_value=plan):
            validate_physical(proof,s.select(entry(),"C"),{},"teacher")
            for wrong in (entry(),s.select(entry(),"B")):
                with self.assertRaises(ValueError):validate_physical(proof,wrong,{},"teacher")
            proof["decode"]=row([1]*4)
            with self.assertRaises(ValueError):validate_physical(proof,s.select(entry(),"D"),{},"teacher")
