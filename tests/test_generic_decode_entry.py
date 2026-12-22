"""CPU-only fail-closed tests of the standalone B1 capture and comparator contract."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
from tools import qualify_generic_decode as g


class TestGenericDecodeEntry(unittest.TestCase):
    def fixture(self, value):
        d=tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        p=Path(d.name)/"case.json"; p.write_text(json.dumps(value)); return p

    def test_frozen_original_inputs_distinct(self):
        self.assertEqual(g.case_for("llama","forced",3)["prompt"],[128000,9906])
        c=g.case_for("olmoe","forced",3)
        self.assertEqual((c["prompt"],c["forced"]),([12092],[13]))
        with self.assertRaisesRegex(ValueError,"Qwen3 original"): g.case_for("qwen3","forced",3)

    def test_qwen_new_witness_not_claimed_historical(self):
        p=self.fixture({"prompt":[1],"forced":[2],"eos_ids":[3]})
        c=g.case_for("qwen3","forced",4,p)
        self.assertEqual(c["source"],"new_supplied_ids"); self.assertEqual(c["case_sha256"],g.digest(p))

    def test_bad_ids_and_nonfinite_gates_are_rejected(self):
        for obj in ({"prompt":[True],"forced":[1]},{"prompt":[],"forced":[1]},
                    {"prompt":[1],"forced":[]},{"prompt":[1],"forced":[151936]},
                    {"prompt":[1],"forced":[2],"max_tv":float("nan")},{"prompt":[1],"forced":[2],"atol":99}):
            with self.subTest(obj=obj),self.assertRaises(ValueError):
                g.case_for("qwen3","forced",2,self.fixture(obj))

    def test_fresh_greedy_uses_own_tokens_and_honors_eos(self):
        seen=[]
        def step(i,x,total):
            seen.append(x)
            y=torch.full((1,len(x),20),-10.); y[...,5+i]=1; return y
        c=g.case_for("llama","greedy",6,self.fixture({"prompt":[3,4],"eos_ids":[6]}))
        rows,log,tokens=g.trajectory(c,20,step)
        self.assertEqual((tokens,seen),([5,6],[[3,4],[5]]))
        self.assertEqual(tuple(rows.shape),(3,20)); self.assertEqual(log[1]["start"],2)

    def test_forced_does_not_masquerade_as_generation(self):
        c=g.case_for("olmoe","forced",2)
        rows,steps,out=g.trajectory(c,20,lambda i,t,n:torch.ones(1,len(t),20))
        self.assertEqual(out,[]); self.assertEqual([s["input_ids"] for s in steps],[[12092],[13]])
        self.assertEqual([s["phase"] for s in steps],["prefill","decode"])

    def test_corrupt_output_rows_rejected(self):
        c=g.case_for("llama","forced",2)
        for fn in (lambda i,t,n:torch.ones(1,1,20),lambda i,t,n:torch.full((1,len(t),20),float("nan"))):
            with self.assertRaises(ValueError): g.trajectory(c,20,fn)

    def test_recorded_trajectory_positions_predictions_and_width(self):
        c=g.case_for("llama","forced",2)
        v=g.PROFILES["llama"][-1]
        rows,steps,generated=g.trajectory(c,v,lambda i,t,n:torch.zeros(1,len(t),v))
        a={"case":c,"steps":steps,"generated_ids":generated}; g.validate_trajectory(a,rows)
        for k,v in (("stop",99),("prediction",8),("phase","prefill"),("input_ids",[100])):
            bad={**a,"steps":[steps[0],{**steps[1],k:v}]}
            with self.subTest(k=k), self.assertRaises(ValueError):g.validate_trajectory(bad,rows)
        with self.assertRaises(ValueError):g.validate_trajectory(a,rows[:-1])

    def test_combined_tolerance_not_pure_absolute(self):
        y=torch.arange(20,dtype=torch.float32).reshape(1,-1)
        x=y.clone();x[0,19]+=.125
        self.assertTrue(g.row_gates(x,y,{})[0]["ok"])
        x[0,0]=.051
        r=g.row_gates(x,y,{})[0]; self.assertEqual(r["first_outside"],0);self.assertFalse(r["ok"])

    def test_ordered_top10_eos_auxiliary_not_bypassed(self):
        y=torch.linspace(0,.018,20).reshape(1,-1)
        x=y.clone();x[0,10],x[0,11]=y[0,11],y[0,10]
        r=g.row_gates(x,y,{})[0];self.assertEqual(r["outside"],0)
        self.assertTrue(r["greedy_equal"]);self.assertFalse(r["ordered_top10"]);self.assertFalse(r["ok"])
        x=y.clone(); x[0,0]+=.0001
        self.assertFalse(g.row_gates(x,y,{"max_tv":0})[0]["ok"])
        self.assertFalse(g.row_gates(x,y,{"max_logprob_error":0})[0]["ok"])

    def test_gpu_not_queried_without_single_assigned_index(self):
        with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"-1"}),self.assertRaisesRegex(ValueError,"allocated"):
            g.gpu(None)
        with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"0,1"}),self.assertRaisesRegex(ValueError,"allocated"):
            g.gpu(None)

    def test_capture_shared_staging_remains_mutable_in_worker(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from layer_streaming.multi_dtype_store import MultiDtypeWeightStore, MultiDtypeStoreMode

        unit=SimpleNamespace(tensors=[SimpleNamespace(
            weight_name="w",device_offset=0,storage_bytes=4)],transfer_bytes=4)
        def allocate_cpu_store():
            # Exercise the real stage_unit mutation, on ordinary CPU bytes to
            # avoid pin allocation / CUDA initialization in the CPU profile.
            store=object.__new__(MultiDtypeWeightStore)
            store.mode=MultiDtypeStoreMode.PINNED_STAGING
            store.staging_slots=[torch.zeros(4,dtype=torch.uint8)]
            source=torch.tensor([1,2,3,4],dtype=torch.uint8)
            store.view=lambda name:source
            return store
        with ThreadPoolExecutor(max_workers=1) as worker:
            with torch.inference_mode():
                old=allocate_cpu_store()
            with self.assertRaisesRegex(RuntimeError,"Inplace update to inference tensor"):
                worker.submit(old.stage_unit,unit,0).result(timeout=5)
            for arm in ("generic","native"):
                with self.subTest(arm=arm), torch.inference_mode(), g.capture_context(torch,arm):
                    self.assertFalse(torch.is_inference_mode_enabled())
                    self.assertFalse(torch.is_grad_enabled())
                    store=allocate_cpu_store()
                    self.assertFalse(store.staging_slots[0].is_inference())
                    with torch.inference_mode():
                        result=worker.submit(store.stage_unit,unit,0).result(timeout=5)
                    self.assertEqual(result.tolist(),[1,2,3,4])
            for arm in ("hf-cpu","hf-cuda"):
                with g.capture_context(torch,arm):
                    self.assertTrue(torch.is_inference_mode_enabled())
                    self.assertFalse(torch.is_grad_enabled())

    def test_reference_or_native_cannot_substitute_for_generic(self):
        p=self.fixture({"schema":1,"arm":"native","status":"CAPTURED_NOT_QUALIFIED"})
        d=p.parent;(d/"report.json").write_text(p.read_text())
        with self.assertRaisesRegex(ValueError,"producer"):g.artifact(d,{"generic"})
        (d/"report.json").write_text(json.dumps({"schema":1,"arm":"generic","status":"INCOMPLETE"}))
        with self.assertRaisesRegex(ValueError,"producer"):g.artifact(d,{"generic"})

    def test_raw_digest_rejected_before_deserialization(self):
        p=self.fixture({"schema":1,"arm":"generic","status":"CAPTURED_NOT_QUALIFIED","raw_sha256":"0"*64})
        d=p.parent;(d/"report.json").write_text(p.read_text());(d/"raw.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"raw bytes"):g.artifact(d,{"generic"})

    def test_real_tiny_hf_residual_and_attention_taps(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from tools.generic_decode_trace import hf_taps,required_stages
        cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=4,
                        num_key_value_heads=2,vocab_size=32)
        cfg._attn_implementation="eager"
        model=LlamaForCausalLM(cfg).eval(); step=[0];buf={}
        with hf_taps(model,step,buf),torch.inference_mode():
            out=model(torch.tensor([[1,2]]),use_cache=True);step[0]=1
            model(torch.tensor([[3]]),past_key_values=out.past_key_values,use_cache=True)
        for i,count in ((0,2),(1,1)):
            for key in required_stages(i,2):
                self.assertEqual(buf[key].shape[:2],(1,count));self.assertEqual(buf[key].device.type,"cpu")

    def test_exact_bytes_and_zero_ownership(self):
        self.assertFalse(g.bitwise_equal(torch.tensor([0.]),torch.tensor([-0.])))
        for inv in (None,{},{"active_requests":1,"kv_pool_allocated_pages":0},{"active_requests":0,"kv_pool_allocated_pages":False}):
            with self.assertRaises(ValueError): g.checked_cleanup({"cleanup":inv})
        g.checked_cleanup({"cleanup":{"active_requests":0,"kv_pool_allocated_pages":0}})

    def test_native_control_65_rejected_before_device_or_weight_open(self):
        p=self.fixture(dict(prompt=[1]*64,forced=[2]))
        with self.assertRaisesRegex(ValueError,"above 64"):
            g.main(["--arm","native","--model","llama","--checkpoint",str(p.parent/"unused"),
                    "--case",str(p),"--output",str(p.parent/"out")])

    def test_synthetic_compare_cli_repeat_positive_and_negative_no_cuda(self):
        """Entire offline CLI including actual receipt validator; manufactured fixture, NOT GPU evidence."""
        from safetensors.torch import save_file
        from tools.generic_decode_trace import required_stages
        from tools.generic_decode_route import SOURCE_SHA256
        from copy import deepcopy
        import math
        path=self.fixture({}).parent
        case=g.case_for("llama","forced",2)
        n,h,k,v=g.PROFILES["llama"][1:]
        logits,steps,ids=g.trajectory(case,v,lambda i,t,q:torch.zeros(1,len(t),v))
        traces={}; route_rows=[]; schedule=[]; visibility=[]
        for st in steps:
            i=st["index"]; T=len(st["input_ids"]); S=st["stop"]; phase=st["phase"]
            for key in required_stages(i,n):
                kh=k if key.endswith(("k_proj","v_proj")) else h
                traces[key]=torch.zeros(1,T,kh*128,dtype=torch.bfloat16)
            for stage,shape in (("sdpa_q",(1,h,T,128)),("visible_k",(1,k,S,128)),("visible_v",(1,k,S,128))):
                traces[f"{i}/layer0/{stage}"]=torch.zeros(shape,dtype=torch.bfloat16)
            visibility.append(dict(step=i,q_len=T,seq_len=S,full_causal_verified=True))
            schedule.append(dict(step_index=i,phase=phase,query_len=T,sequence_len=S))
            for layer in range(n):
                target=g.GENERIC if i else "reference_paged_exact"
                physical=(dict(kind="nvrtc_driver_launch",source_sha256=SOURCE_SHA256,retained_ptx_buffer_sha256="b"*64,
                               symbol="paged_attention_bf16",architecture="sm86",grid=[1,1,h],block=[256,1,1]) if i else
                          dict(kind="prefill_provider_call",provider_class="ReferencePagedExactBackend",aten_operator_counts={"aten.mv.default":T*h},compiled_kernel="NOT_ATTRIBUTED_FOR_PREFILL"))
                route_rows.append(dict(layer=layer,step_index=i,phase=phase,query_len=T,sequence_len=S,requested=g.GENERIC,
                       workload="decode" if i else "full_prefill",completion="cuda_event_on_observed_stream",view="host_v1",
                       stream=0,device="cuda:0",query_heads=h,kv_heads=k,head_dim=128,softmax_scale=1/math.sqrt(128),
                       logical_blocks=[0],page_ids=[0],physical_slots=[0],valid_tokens=[S],selected=target,returned=target,
                       selection_mode="direct" if i else "fallback",fallback_reason=None if i else
                       "generic_cuda has no full_prefill kernel; using correctness prefill fallback reference_paged_exact",physical=physical))
        receipt=dict(schema="generic-decode-route-v1",prefill_provider="reference_paged_exact",layer_count=n,steps=schedule,
                     observed_decode_launches=n,rows=route_rows)
        source={"head":"b"*40,"tree":"a"*40,"dirty":False,"sources":{k:"a"*64 for k in [
            "tools/qualify_generic_decode.py","tools/generic_decode_trace.py","tools/generic_decode_route.py",
            "layer_streaming/providers/generic_cuda/cuda_source.py","layer_streaming/providers/generic_cuda/paged_attention.py","layer_streaming/kv/runtime.py"]}}
        weights={f.split("/")[1]:sha for sha,f in (l.split() for l in g.MANIFEST.read_text().splitlines()) if f.startswith("Llama-3.1-8B-Instruct/")}
        common=dict(schema=1,status="CAPTURED_NOT_QUALIFIED",case=case,steps=steps,generated_ids=ids,synthetic_fixture=True,
                    weights=weights,device="cuda:0",sm=[8,6],torch="2.4.1+cu121",cuda_build="12.1",transformers="fixture",
                    source=source,executed_sources=source["sources"],numeric_env=dict(gpu_name="SYNTHETIC",torch_git="a"*40,driver_version=12010,pci="00:00.0",gpu_uuid="1"*32,tf32_matmul=False,tf32_cudnn=True,bf16_reduced=True,flash_sdp=True,math_sdp=True,memory_efficient_sdp=True),GPU="EXECUTED_UNQUALIFIED")
        def emit(name,meta):
            out=path/name;out.mkdir()
            save_file({"logits":logits.clone(),**traces},str(out/"raw.safetensors"))
            g.dump(out/"report.json",dict(common,**meta,run_id=name,raw_sha256=g.digest(out/"raw.safetensors")))
        generic=dict(arm="generic",requested=g.GENERIC,requested_prefill="reference_paged_exact",generic_witness=receipt,
                     cleanup={"active_requests":0,"kv_pool_allocated_pages":0})
        emit("c",generic);emit("r",generic)
        emit("h",dict(arm="hf-cuda",hf_class="LlamaForCausalLM",hf_source_sha256="f"*64,hf_implementation="sdpa",hf_ops=[{"aten::_scaled_dot_product_flash_attention":n}]*2,
                      hf_layer0_visibility=visibility))
        args=["--arm","compare","--candidate",str(path/"c"),"--reference",str(path/"h"),"--repeat",str(path/"r")]
        code=g.main(args+["--output",str(path/"pass")])
        report=json.loads((path/"pass"/"comparison.json").read_text())
        self.assertEqual(code,2);self.assertEqual(report["status"],"SYNTHETIC_MATCH_NOT_QUALIFIED")
        self.assertTrue(report["reference_gpu_environment_match"]);self.assertTrue(report["b1_bitwise"])
        self.assertEqual(report["decode_ptx_buffer_sha256"],"b"*64)
        for name,why in (("ptx_change","source/PTX mismatch"),("device_mix","Host-V1")):
            other=deepcopy(generic)
            for row in other["generic_witness"]["rows"]:
                if row["phase"]!="decode": continue
                if name=="ptx_change":
                    # The repeat is internally consistent but differs from the first process.
                    row["physical"]["retained_ptx_buffer_sha256"]="c"*64
                else:
                    row["view"]="device"
            emit(name,other)
            with self.assertRaisesRegex(ValueError,why):
                g.main(args[:-1]+[str(path/name),"--output",str(path/(name+"_result"))])
        logits[0,10]=-0.
        emit("rn",generic); args[-1]=str(path/"rn")
        self.assertEqual(g.main(args+["--output",str(path/"fail")]),2)
        report=json.loads((path/"fail"/"comparison.json").read_text())
        self.assertEqual(report["status"],"FAIL");self.assertFalse(report["b1_bitwise"])
        bad=deepcopy(generic);bad["generic_witness"]["rows"][0]["kv_heads"]=4
        emit("bad",bad);args[-1]=str(path/"bad")
        with self.assertRaises((ValueError,RuntimeError)):g.main(args+["--output",str(path/"badout")])

    def test_real_tiny_hf_sdpa_input_and_page_visibility_cpu(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from tools.generic_decode_trace import hf_sdpa_input_tap
        cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,vocab_size=32)
        cfg._attn_implementation="sdpa"
        mdl=LlamaForCausalLM(cfg).eval().to(torch.bfloat16); i=[0];traces={};seen=[]
        with torch.inference_mode(),hf_sdpa_input_tap(mdl,i,traces,4,2,seen):
            out=mdl(torch.tensor([[1,2,3]]),use_cache=True);i[0]=1
            mdl(torch.tensor([[4]]),past_key_values=out.past_key_values,use_cache=True)
        self.assertEqual([(r["q_len"],r["seq_len"]) for r in seen],[(3,3),(1,4)])
        self.assertTrue(all(r["full_causal_verified"] for r in seen))
        self.assertEqual(tuple(traces["1/layer0/sdpa_q"].shape),(1,4,1,4))
        self.assertTrue(torch.equal(traces["0/layer0/visible_k"],traces["1/layer0/visible_k"][:,:,:3]))
        self.assertTrue(torch.equal(traces["0/layer0/visible_v"],traces["1/layer0/visible_v"][:,:,:3]))
