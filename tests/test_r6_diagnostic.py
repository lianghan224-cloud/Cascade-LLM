"""No hardware. Controller, transfer and synthetic kernel failure cases."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from layer_streaming.dense_fusion import NAMES,enabled,fusion_scope,record
from tools import r6_diagnostic as r6, r6_trace
from tools.practical_device_evidence import validate_gemm_shapes
from tools.l40s_compute import _run
from .test_compute89_evidence import fixture, fixture_plan


class Contracts(TestCase):
    def test_arms_only_d_control_and_frozen_order(self):
        arms,pairs,declared=r6.layout("sweep")
        self.assertEqual(len(arms),8)
        self.assertEqual(list(arms)[0],"D")
        self.assertEqual(pairs,tuple("D"+str(n) for n in range(1,8)))
        self.assertEqual([e["fusions"] for e in declared.values()],[[],*[[k] for k in NAMES],list(NAMES)])
        self.assertEqual(tuple(r6.layout(None)[0]),tuple("ABCD"))
        self.assertEqual(r6.variants("silu_mul+gate_up"),{"D":[],"1":["gate_up","silu_mul"]})
        for bad in ("","all+qkv","none","qkv+qkv","rope_kv+","qkv,gate_up",True):
            with self.assertRaises(ValueError):
                r6.layout(bad)
        with self.assertRaises(ValueError), patch("tools.l40s_compute.visible_identity",side_effect=AssertionError):
            _run(Path("."),dict(diagnostic=dict(factorial=True)),None,dict(arms=declared,fusion="sweep"))

    def test_bf16_contract_distinguishes_permission_from_measured_accumulation(self):
        for flag in (False,True):
            policy=r6.matmul_policy(flag)
            self.assertIs(policy["allow_bf16_reduced_precision_reduction"],flag)
            self.assertEqual(policy["exact_internal_reduction"],"not_observable_from_kineto")
        for bad in (None,0,1,"true"):
            with self.assertRaises(ValueError):
                r6.matmul_policy(bad)

    def test_no_cross_task_fusion_or_duplicate_scope(self):
        with self.assertRaises(ValueError):
            with fusion_scope(["invalid"]):
                pass
        self.assertFalse(enabled("residual_rms"))
        with self.assertRaisesRegex(RuntimeError,"intentional"):
            with fusion_scope(("residual_rms",)):
                self.assertTrue(enabled("residual_rms"))
                with self.assertRaises(ValueError),fusion_scope(["qkv"]):
                    pass
                with self.assertRaises(ValueError):
                    record("qkv","linear",(),(),layer=0,precision="bf16")
                raise RuntimeError("intentional")
        self.assertFalse(enabled("residual_rms"))

    def test_four_physical_projections_strictly_replace_seven(self):
        doc=fixture()
        names=["qkv","gate_up","final_head"]
        doc.update(fusion_names=names, intermediate_size=32, attention_mode="bucketed_sdpa")
        events=doc["events"]
        for i,count,op in ((4,2,"gate_up"),(0,3,"qkv")):
            first=events[i]
            first["n"]=sum(e["n"] for e in events[i:i+count])
            first["weight_shape"][0]=first["output_shape"][-1]=first["n"]
            first["operation"]=op
            del events[i+1:i+count]
        # Synthetic CUDA metadata only. Cooperative first tile cannot occur on CPU.
        plan=fixture_plan(fusions=names,device="cuda:0")
        doc["device"]="cuda:0"
        for event in events:
            event["device"]="cuda:0"
        events[4]["implementation"]="cooperative"
        result=validate_gemm_shapes(doc,"streamed",fusions=names,plan=plan)
        self.assertEqual((result["transformer_calls"],result["head_calls"]),(4,2))
        with self.assertRaises(ValueError):
            validate_gemm_shapes(doc,"streamed",plan=plan)
        for i,key,bad in [(0,"n",31),(2,"k",1),(1,"operation","q_proj"),
                          (2,"owner_ids",[7]),(4,"implementation",None),(5,"implementation","cooperative")]:
            modified=deepcopy(doc)
            modified["events"][i][key]=bad
            with self.subTest(i=i,key=key), self.assertRaises(ValueError):
                validate_gemm_shapes(modified,"streamed",fusions=names,plan=plan)

    def test_same_slot_and_same_weight_payload(self):
        shards=[["q","bf16",0,128,0],["k","bf16",128,64,128]]
        expected=dict(weight_layout=dict(units={"u":shards},payload=192))
        doc=dict(device="cuda:0",identity=dict(configured_limits=dict(slots=2)),storage="resident")
        entry=dict(unit="u",slot=0,shards=deepcopy(shards),commands=1,payload_bytes=192,
                   consumers={k:[[[7,1],3]] for k in ("q","k")},
                   events=["copy_record","compute_wait","compute_record","coordinator_drained"])
        transfer=dict(device="cuda:0",phase="prefill",scope="streamed_transformer_units_only",
                      request_ids=[7,1],starts=[0,1],store_mode="pinned_staging",resident_units=[],
                      entries=[entry],checked_physical_pcie=False,commands=1,payload_bytes=192,
                      actual_units=1,expected_units=1)
        step=dict(transfers=transfer,device_activity=dict(h2d=[dict(nbytes=192,stream=4)]),q_lengths=[2,1],phase="prefill",owners=[7,1],start_positions=[0,1])
        self.assertEqual(r6.check_transfers(doc,step,expected),192)
        for sizes in ([], [64,128], [192,192]):
            bad=deepcopy(step)
            bad["device_activity"]["h2d"]=[dict(nbytes=n,stream=4) for n in sizes]
            with self.assertRaises(ValueError):
                r6.check_transfers(doc,bad,expected)
        streamed=dict(doc,storage="streamed",hidden_size=8,vocab_size=11)
        panel=dict(weight_layout=dict(expected["weight_layout"],chunk_rows=4,slot_bytes=192,
                                       embedding="streamed",head="streamed"))
        observed=dict(step,vocab_chunk_rows=4,vocab_slot_bytes=192,selected_rows=[[7,1]],
            device_activity=dict(h2d=[dict(nbytes=n,stream=4) for n in (48,192,64,64,48)]))
        self.assertEqual(r6.check_transfers(streamed,observed,panel),192)
        observed["device_activity"]["h2d"].pop()
        with self.assertRaises(ValueError):
            r6.check_transfers(streamed,observed,panel)
        for k,v in [("commands",2),("slot",2),("consumers",{}),("shards",shards[::-1]),("events",[])]:
            bad=deepcopy(step)
            bad["transfers"]["entries"][0][k]=v
            with self.assertRaises(ValueError):
                r6.check_transfers(doc,bad,expected)

    def test_matrix_correlation_and_physical_operands(self):
        def event(cat,name,start,dur,**kw):
            return dict(cat=cat,name=name,ts=start,dur=dur,tid=7,pid=8,ph="X",args=kw)
        parent=event("user_annotation","cascade.device.step.1",1,70)
        dims=[[1,5,16],[32,16]]
        linear=event("cpu_op","aten::linear",5,36,**{"Input Dims":dims})
        rows=[event("user_annotation","cascade.r6.qkv.0",2,48),linear,
              event("cpu_op","aten::mm",7,23,**{"Input Dims":[[5,16],[16,32]]}),
              event("cuda_runtime","cudaLaunchKernel",9,4,correlation=10),
              event("kernel","ampere_bf16_gemm",12,30,device=0,stream=5,correlation=10)]
        step=dict(tick=1,fusions=[dict(name="qkv",operation="linear",layer=0,
            inputs=[dict(shape=s) for s in dims],detail={})])
        def check(values,extra=()):
            trace=dict(segment=dict(traceEvents=[parent,*extra]),linear=[linear],
                       r6=r6_trace.select(dict(traceEvents=values)))
            return r6_trace.replay(trace,step,8)
        self.assertEqual(check(rows)[0]["kernel_us"],30)
        for bad in (rows[:2]+rows[3:],rows[:-1]+[dict(rows[-1],name="fill_kernel")],
                    rows[:2]+[dict(rows[2],args={"Input Dims":[[6,16],[16,32]]})]+rows[3:]):
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check(rows,rows[-2:])

    def test_real_controller_on_synthetic_cupti_and_rejections(self):
        def event(cat,name,start,dur,**kw):
            return dict(cat=cat,name=name,ts=start,dur=dur,tid=7,pid=8,ph="X",args=kw)
        parent=event("user_annotation","cascade.device.step.1",1,70)
        symbol="cascade_cooperative_rms_head_bf16"
        rows=[event("user_annotation","cascade.r6.final_head.head",2,19),
              event("cuda_driver","cuLaunchCooperativeKernel",3,4,correlation=11),
              event("kernel",symbol,9,28,device=0,stream=6,correlation=11)]
        trace=dict(segment=dict(traceEvents=[parent]),r6=r6_trace.select(dict(traceEvents=rows)),linear=[])
        step=dict(tick=1, fusions=[dict(name="final_head",operation="norm_projection",layer=None,
                                  detail=dict(identity=dict(symbols=[symbol])))])
        self.assertEqual(r6_trace.replay(trace,step,8)[0]["kernel_us"],28)
        for i,key,v in [(2,"name","other"),(0,"name","cascade.r6.qkv.1"),
                        (1,"name","cuLaunchKernel"),(2,"dur",100),(1,"tid",9)]:
            wrong=deepcopy(trace)
            wrong["r6"][i][key]=v
            with self.assertRaises(ValueError):
                r6_trace.replay(wrong,step,8)
        with self.assertRaises(ValueError):
            r6_trace.replay(dict(trace,r6=rows[:2]),step,8)
        with self.assertRaises(ValueError):
            r6_trace.replay(trace,dict(step,fusions=[]),8)

    def test_cpu_rounds_before_weight_multiply_and_partial_row_projection(self):
        import torch
        from layer_streaming.fusion_math import residual_rms,silu_mul,selected_rms
        gen=torch.Generator().manual_seed(90210)
        with fusion_scope(["residual_rms","silu_mul","final_head"]):
            for n in (1,3,5,7):
                for width in (30,128,4096):
                    a,b=torch.randn(2,1,n,width,generator=gen).bfloat16().unbind()
                    w=torch.randn(width,generator=gen).bfloat16()
                    x,y=residual_rms(a,b,w,1e-5,site="next_input",layer=1)
                    ref=(a.float()+b.float()).bfloat16().float()
                    norm=(ref*torch.rsqrt(ref.square().mean(-1,keepdim=True)+1e-5)).bfloat16()*w
                    self.assertTrue(torch.equal(x,ref.bfloat16()) and torch.equal(y,norm))
                    ids=torch.arange(0,n,2)
                    self.assertTrue(torch.equal(selected_rms(x,ids,w,1e-5),norm[:,::2]))
                    gate,up=torch.stack((a,b),dim=2).flatten(2).chunk(2,-1)
                    self.assertTrue(torch.equal(silu_mul(gate,up,layer=0),torch.nn.functional.silu(a)*b))
                    for args in ((torch._neg_view(a),b,w),(a,b,torch._neg_view(w))):
                        with self.assertRaises(ValueError):
                            residual_rms(*args,1e-5,site="next_input",layer=1)
                    with self.assertRaises(ValueError):
                        residual_rms(a,b,w,float("nan"),site="next_input",layer=1)
