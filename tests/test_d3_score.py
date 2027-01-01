import copy
import unittest
import torch
from tools.d3_capture import workload
from tools.d3_observe import loaded_weights,h2d
from tools.d3_score import score,historical

def fixtures():
    spec={"schema":"cascade.d3.workload.v1","requests":[{"id":"a","input_ids":[2,1],"max_new_tokens":2}]}
    ident={"device_type":"cpu","card":None,"weights":{"unique_weight_bytes":48},"executor":"cpu","source_sha256":"x"}
    rec=[]
    for arm in ("sequential","batch"):
        for mode,n in (("diagnostic",1),("timing",3)):
            for i in range(n):
                duration=1.0 if arm=="sequential" else .8
                row={"sample_id":"a","request_id":12,"server_request_id":12,"handler_interval":[1,2],"token_ids":[0,3],"status":"finished","error":None,
                     "start":1.0,"end":1.+duration,"token_delivered":[1.2,1.4],"ttft":.2,"tpot":.2,"queue_seconds":.1}
                trial={"requests":[row],"wall_seconds":duration,"offered_concurrency":1,"observed_http_concurrency":1,
                  "service_cleanup_errors":[],"ticks":[],"routes":[],"resources":{"whole_card_sampled_peak_bytes":None}}
                warm=copy.deepcopy(trial)
                if mode=="diagnostic":trial["ticks"]=[{"phase":"decode","selected_width":1,"aten":[{"op":"aten::mm","lhs":[1,4],"calls":2}]}]
                rec.append({"schema":"cascade.d3.receipt.v1","status":"ok","arm":arm,"mode":mode,"repeat_id":str(i),
                  "process_run_id":str(len(rec)),"identity":copy.deepcopy(ident),"workload":spec,"trial":trial,"warmups":[warm,copy.deepcopy(warm)]})
    return rec

class D3Contracts(unittest.TestCase):
    def test_completion_witness_survives_real_metrics_lifetime_cpu(self):
        from tools.d3_capture import CudaCompletionWitnesses
        from layer_streaming.kv.fence import KVOperationFence
        from layer_streaming.kv.metrics import KVMetrics
        class Event:
            device = "test-device"
            def query(self): return True
        m=KVMetrics(); w=CudaCompletionWitnesses(Event,"test-device")
        f=KVOperationFence("op1",1,"attention",cuda_event=Event())
        self.assertTrue(w.capture(f)); self.assertEqual(w.completed_count(),0)
        m.record_attention_execution(engine="native",workload="decode",
            execution_path="paged_dispatcher",status="submitted",completion_fence=f)
        self.assertTrue(m.confirm_attention_execution("op1"))
        self.assertIsNone(f.cuda_event)
        self.assertEqual(w.completed_count(),1)

    def test_completion_witness_rejects_missing_duplicate_and_failed_cpu(self):
        from tools.d3_capture import CudaCompletionWitnesses
        from layer_streaming.kv.fence import KVOperationFence
        class Event:
            device = "test-device"
            ready = True
            def query(self): return self.ready
        w=CudaCompletionWitnesses(Event,"test-device")
        e=Event(); f=KVOperationFence("op1",1,"attention",cuda_event=e)
        self.assertTrue(w.capture(f))
        self.assertFalse(w.capture(f))
        self.assertFalse(w.capture(KVOperationFence("op2",1,"attention",cuda_event=e)))
        for val in (None,object()):
            self.assertFalse(w.capture(KVOperationFence("op3",1,"attention",cuda_event=val)))
        wrong=Event();wrong.device="wrong"
        self.assertFalse(w.capture(KVOperationFence("op4",1,"attention",cuda_event=wrong)))
        f.mark_completed(); self.assertEqual(w.completed_count(),0)
        f.cuda_event=None; e.ready=False; self.assertEqual(w.completed_count(),0)
        e.ready=True
        for attr,val in (("cancelled",True),("query_error",ValueError()),("error",ValueError()),("status","failed"),("operation_id","changed")):
            original=getattr(f,attr);setattr(f,attr,val)
            self.assertEqual(w.completed_count(),0);setattr(f,attr,original)
        self.assertEqual(w.completed_count(),1)

    def test_over_vram_gate_independent_payloads_and_physical_capacity(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        from safetensors.torch import save_file
        from tools.over_vram_qualification import weight_inventory,assess
        from layer_streaming.benchmarking import BenchmarkCheckpointIdentity
        import json
        with TemporaryDirectory() as t:
            root=Path(t);x=torch.zeros([768,1024],dtype=torch.bfloat16)
            (root/"config.json").write_text('{"model_type":"llama"}')
            shard="part.safetensors";save_file({"weight":x},str(root/shard),metadata={"alias":"weight"})
            (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"weight":shard}}))
            pinned={f.name:sha256(f.read_bytes()).hexdigest() for f in root.iterdir()}
            w=BenchmarkCheckpointIdentity.capture(root)
            e={"weights_sha256":w.weights_sha256,"model_config_sha256":w.model_config_sha256}
            inv=weight_inventory(root,pinned=pinned,entry=e)
            actual=loaded_weights([("weight",x),("alias",x)])
            uid="GPU-11111111-1234-4321-8234-123456789abc"
            card=dict(uuid=uid,physical_vram_bytes=1<<20,nvidia_smi_mib=1,
                physical_source="NVML whole device total bytes; UUID cross-checked with nvidia-smi")
            # Parser-only simulated capacity; never GPU evidence or an emitted graded run.
            self.assertTrue(assess(inv,actual,card,uid,qualified=True)["claim"])
            self.assertFalse(assess(inv,actual,card,uid,qualified=False)["claim"])
            for cap in (inv["payload_bytes"],2<<20):
                self.assertFalse(assess(inv,actual,{**card,"physical_vram_bytes":cap,"nvidia_smi_mib":2},uid,qualified=True)["claim"])
            for change in ({"unique_weight_bytes":2<<20},{"unique_payload_multiset_sha256":"0"*64},
                           {"method":"file_size"},{"dtype_bytes":{"torch.float16":inv["payload_bytes"]}}):
                with self.assertRaisesRegex(ValueError,"loaded tensor"):
                    assess(inv,{**actual,**change},card,uid,qualified=True)
            for change in ({"uuid":"other"},{"physical_source":"budget"},{"nvidia_smi_mib":9}):
                with self.assertRaisesRegex(ValueError,"whole-card"):assess(inv,actual,{**card,**change},uid,qualified=True)
            with self.assertRaisesRegex(ValueError,"frozen"):weight_inventory(root,pinned={})
            with self.assertRaisesRegex(ValueError,"actual D3"):weight_inventory(root,entry={**e,"weights_sha256":"0"*64})
            with self.assertRaisesRegex(ValueError,"actual hardware"):score(fixtures(),over_vram_checkpoint=root)
            with self.assertRaisesRegex(ValueError,"loaded tensor"):
                assess(inv,loaded_weights([("weight",x),("undeclared",x)]),card,uid,qualified=True)
            with self.assertRaisesRegex(ValueError,"straddle"):
                assess(inv,actual,{**card,"physical_vram_bytes":(1<<20)+100,"nvidia_smi_mib":2},uid,qualified=True)
            # Same shape and aggregate byte/content inventory is insufficient for swapped logical K/V.
            y=x+1
            save_file({"k_proj":x,"v_proj":y},str(root/shard))
            (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"k_proj":shard,"v_proj":shard}}))
            changed={f.name:sha256(f.read_bytes()).hexdigest() for f in root.iterdir()}
            kv=weight_inventory(root,pinned=changed)
            self.assertTrue(assess(kv,loaded_weights([("k_proj",x),("v_proj",y)]),card,uid,qualified=True)["claim"])
            with self.assertRaisesRegex(ValueError,"loaded tensor"):
                assess(kv,loaded_weights([("k_proj",y),("v_proj",x)]),card,uid,qualified=True)
            (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"weight":shard}}))
            # Same size/shape but changed checkpoint must not bind the previous experiment.
            save_file({"weight":x+1},str(root/shard))
            with self.assertRaisesRegex(ValueError,"SHA"):weight_inventory(root,pinned=pinned)
    def test_real_tensors_exclude_padding_deduplicate_alias(self):
        x=torch.arange(12,dtype=torch.float32)
        wt=loaded_weights([("tied",x[:3]),("other",x[8:]),("in",x[:3])])
        self.assertEqual(wt["unique_weight_bytes"],28);self.assertEqual(wt["unique_tensors"],2)
        with self.assertRaises(ValueError):loaded_weights([("a",x[:3]),("b",x[2:4])])
    def test_actual_value_change_changes_identity(self):
        x=torch.zeros(2);a=loaded_weights([("x",x)]);x[0]=1
        self.assertNotEqual(a["binding_content_sha256"],loaded_weights([("x",x)])["binding_content_sha256"])
    def test_strict_workload(self):
        x=fixtures()[0]["workload"];x["requests"]*=2
        with self.assertRaises(ValueError):workload(x)
    def test_cpu_score_never_gpu_and_small_tail(self):
        r=score(fixtures());self.assertFalse(r["hardware_speedup_claim"]);self.assertIsNone(r["actual_weights_exceed_card"])
        self.assertEqual(r["paired_fractional_gains"],[.25]*3);self.assertIsNone(r["by_arm"]["batch"]["ttft_p95"])
        self.assertEqual(r["by_arm"]["batch"]["ttft_n"],3)
    def test_incomparable_config_and_checkpoint(self):
        for key,val in (("weights",{"unique_weight_bytes":49}),("executor","other")):
            x=fixtures();x[-1]["identity"][key]=val
            with self.assertRaisesRegex(ValueError,"incomparable"):score(x)
    def test_reject_changes_missing_short_warmup_duplicate_trial(self):
        for field,val in (("mode","other"),("process_run_id","0"),("repeat_id","0"),("warmups",[])):
            x=fixtures();x[-1][field]=val
            with self.assertRaises(ValueError):score(x)
        with self.assertRaises(ValueError):score(fixtures()[:-1])
    def test_oom_drift_and_invalid_clock_rejected(self):
        for field,val in (("token_ids",[1,3]),("status","OOM"),("end",.2),("queue_seconds",None)):
            x=fixtures();x[-1]["trial"]["requests"][0][field]=val
            with self.assertRaises(ValueError):score(x)
    def test_missing_operator_evidence_never_uses_width_of_other_observations(self):
        from tools.d3_score import inspect_diag
        from layer_streaming.service import StreamingBatchService
        svc=object.__new__(StreamingBatchService);svc.peak_emitted_rows=7
        self.assertEqual(svc.peak_batch_width,7)
        x=inspect_diag({"observed_http_concurrency":8,"ticks":[{"phase":"decode","selected_width":3,
             "aten":[{"op":"aten::mm","lhs":[9,4],"calls":1}]}],"routes":[]},"cpu","batch",1,{})
        self.assertEqual((x["observed_http_concurrency"],x["selected_decode_widths"],x["gemm"][0]["m"]),(8,[3],9))
        self.assertEqual(x["physical_width_evidence"],"NOT_OBSERVED")
        self.assertEqual(x["physical_decode_widths"],[])
        with self.assertRaises(ValueError):
            inspect_diag({"observed_http_concurrency":8,"ticks":[{"phase":"decode","selected_width":3,"aten":[]}],
                          "routes":[]},"cuda","batch",1,{})

    def test_link_not_run_on_cpu_or_timing_and_no_payload_byte_inference(self):
        from tools.d3_observe import LinkRates
        for card,diag in ((None,True),({"uuid":"not-a-device"},False)):
            with LinkRates(card,diagnostic=diag) as obs:pass
            self.assertEqual(obs.result["status"],"NOT_RUN")
            self.assertIsNone(obs.result["integrated_physical_pcie_bytes"])
        a={"failed_or_quarantined":0,"cumulative_completed_copy_payload_bytes":100}
        b={**a,"cumulative_completed_copy_payload_bytes":184}
        h=h2d(a,b,{},3,steps=4)
        self.assertEqual(h["software_weight_h2d_bytes_per_output_token"],28)
        self.assertEqual(h["software_weight_h2d_bytes_per_step"],21)
        self.assertIsNone(h["physical_pcie_bytes"])
        forged=fixtures();forged[0]["trial"]["pcie_link_observation"]={"status":"SAMPLED_WHOLE_DEVICE_ONLY","samples":[[1,2,3]]}
        with self.assertRaisesRegex(ValueError,"PCIe rate"):score(forged)

    def test_guarded_copy_counter_failure_and_scope(self):
        a={"cumulative_completed_copy_payload_bytes":2,"failed_or_quarantined":False}
        b=dict(a,cumulative_completed_copy_payload_bytes=12)
        h=h2d(a,b,{"embedding":4},2);self.assertEqual(h["software_weight_h2d_bytes_per_output_token"],7)
        self.assertIsNone(h["physical_pcie_bytes"])
        self.assertIsNone(h2d(a,dict(b,failed_or_quarantined=True),{},2)["software_weight_h2d_bytes"])
    def test_regression_and_initial_measurement(self):
        x=score(fixtures());y=copy.deepcopy(x)
        self.assertEqual(historical(x,None)["status"],"first_measurement")
        y["by_arm"]["batch"]["ttft_median"]*=.5
        self.assertEqual(historical(x,y)["status"],"regression_reproduce_and_investigate")
        y["identity"]["executor"]="new";self.assertEqual(historical(x,y)["status"],"incomparable")


    def test_diagnostic_rejects_missing_or_serialized_physical_receipt(self):
        from layer_streaming.attention.paged.native_varlen_research import NAME,TICK,PREFILL
        from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP
        from tools.d3_score import inspect_diag
        providers={"decode":NAME,"prefill":PREFILL}
        b=[NAME,NAME,"native_decode",False,"cuda_event",NAME,NAME,"decode",3,TICK,VARLEN_OP,3,1]
        t={"ticks":[{"phase":"decode","request_ids":[1,2,3],"selected_width":3,
            "aten":[{"op":"aten::mm","lhs":[3,8],"calls":1},{"op":VARLEN_OP,"lhs":[],"calls":1}]}],
           "routes":[{"tick":0,"layer":0,"request_ids":[1,2,3],"path":"paged_dispatcher","engine_invoked":True,
                      "status":"submitted","fallback":None,"binding":b}],"cuda_events_completed":1}
        tick=t["ticks"][0];qkv=[[3,4,16],[14,4,16],[14,4,16]]
        tick.update(input_lengths=[1,1,1],sequence_lengths=[4,7,3],
            operands=[dict(layer=0,owners=[1,2,3],leaf=VARLEN_OP,qkv=qkv,offsets=[[4],[4]],
                           cuq=[0,1,2,3],cuk=[0,4,11,14])],
            leaf_events=[dict(layer=0,op=VARLEN_OP,shapes=qkv+[[4],[4]])])
        # Pure artificial ledger to test the validator; no device query or hardware evidence.
        self.assertEqual(inspect_diag(t,"cuda","batch",1,providers,geometry=[4,2,16])["physical_decode_widths"],[3])
        for field,idx,value in (("leaf_events","shapes",[]),("leaf_events","shapes",[[1,4,16]]+qkv[1:]+[[4],[4]]),
                               ("leaf_events","shapes",[qkv[0],qkv[1],[13,4,16],[4],[4]]),
                               ("operands","cuq",[0,2,2,3]),("operands","cuk",[0,7,11,14]),
                               ("operands","owners",[2,1,3]),("operands","layer",1)):
            bad=copy.deepcopy(t);bad["ticks"][0][field][0][idx]=value
            with self.subTest(field=field,idx=idx,value=value),self.assertRaises(ValueError):
                inspect_diag(bad,"cuda","batch",1,providers,geometry=[4,2,16])
        for key,value in (("layer",5),("request_ids",[1,2,4]),("engine_invoked",False),("fallback","unexpected")):
            bad=copy.deepcopy(t);bad["routes"][0][key]=value
            with self.assertRaises(ValueError):inspect_diag(bad,"cuda","batch",1,providers,geometry=[4,2,16])
        for pos,value in ((11,1),(5,"other"),(4,"host")):
            bad=copy.deepcopy(t);bad["routes"][0]["binding"][pos]=value
            with self.assertRaises(ValueError):inspect_diag(bad,"cuda","batch",1,providers,geometry=[4,2,16])
        bad=copy.deepcopy(t);bad["ticks"][0]["aten"].pop()
        with self.assertRaises(ValueError):inspect_diag(bad,"cuda","batch",1,providers,geometry=[4,2,16])
    def test_layer_attributed_cpu_aten_sdpa_operands_not_hardware(self):
        from tools.d3_operand_proof import event_witness
        q=torch.arange(32,dtype=torch.float32).reshape(1,2,2,8)
        k=torch.arange(48,dtype=torch.float32).reshape(1,2,3,8)
        with torch.autograd.profiler.profile(use_cpu=True,use_device=None,use_kineto=False,record_shapes=True) as p:
            with torch.autograd.profiler.record_function("cascade.d3.layer.5"):
                torch.ops.aten._scaled_dot_product_attention_math.default(q,k,k)
        hits=[event_witness(e) for e in p.function_events if e.name=="aten::_scaled_dot_product_attention_math"]
        self.assertEqual(hits,[dict(layer=5,op="aten::_scaled_dot_product_attention_math",
                                    shapes=[[1,2,2,8],[1,2,3,8],[1,2,3,8]])])
    def test_worker_dispatch_collector_preserves_real_operator_owners_cpu(self):
        from concurrent.futures import ThreadPoolExecutor
        from tools.d3_capture import diagnostic_profiler, physical_witness
        def probe():
            q=torch.ones((1,2,3,16))
            # Only select the production diagnostic collector, never initialize CUDA.
            with diagnostic_profiler("cuda") as p:
                for layer in range(32):
                    with torch.autograd.profiler.record_function(f"cascade.d3.layer.{layer}"):
                        torch.ops.aten._scaled_dot_product_attention_math.default(q,q,q)
            return [v for e in p.function_events
                    if (v:=physical_witness(e,p.function_events,{})) is not None]
        with ThreadPoolExecutor(max_workers=1) as pool:
            got=pool.submit(probe).result()
        self.assertEqual(got,[dict(layer=i,op="aten::_scaled_dot_product_attention_math",
                                   shapes=[[1,2,3,16]]*3) for i in range(32)])

    def test_worker_dispatch_collector_rejects_actual_unscoped_op_cpu(self):
        from concurrent.futures import ThreadPoolExecutor
        from tools.d3_capture import diagnostic_profiler, physical_witness
        def probe():
            row={};q=torch.ones((1,2,3,16))
            with diagnostic_profiler("cuda") as p:
                with torch.autograd.profiler.record_function("cascade.d3.layer.5"):
                    torch.ops.aten._scaled_dot_product_attention_math.default(q,q,q)
                torch.ops.aten._scaled_dot_product_attention_math.default(q,q,q)
            good=[]
            with self.assertRaisesRegex(ValueError,"unattributed physical Attention"):
                for e in p.function_events:
                    v=physical_witness(e,p.function_events,row)
                    if v is not None:good.append(v["layer"])
            return good,row["unattributed_event"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            good,raw=pool.submit(probe).result()
        self.assertEqual(good,[5])
        self.assertEqual(raw["event"]["name"],"aten::_scaled_dot_product_attention_math")
        self.assertEqual([x["name"] for x in raw["layer_markers"]],["cascade.d3.layer.5"])
        self.assertEqual(raw["input_shapes"][:3],[[1,2,3,16]]*3)

    def test_external_missing_weight_binding_never_matches(self):
        from tools.d3_external_score import compare
        x=fixtures()
        for r in x:r["identity"]["manifest_sha256"]="test"
        self.assertEqual(compare(x,{"status":"oom"})["status"],"incomparable")

    def test_score_refuses_cuda_label_without_card_or_real_entry(self):
        z=fixtures()
        for f in z:
            f["identity"].update(device_type="cuda",layer_count=1,entry_identity={"phase_providers":{"prefill":"p","decode":"d"}})
            f["identity"]["weights"]["logical_content_sha256"]="a"*64
        with self.assertRaisesRegex(ValueError,"physical card identity"):score(z)

    def test_d3_binds_inputs_by_http_owner_and_requires_all_phases(self):
        from tools.d3_score import bind_work
        from tools.native_varlen_evidence import NAME,PREFILL,TICK,VARLEN_OP
        routes={"prefill":PREFILL,"decode":NAME}
        p=[NAME,PREFILL,"configured_prefill",False,"cuda_event",PREFILL,PREFILL,"prefill",1,None,None,None,None,2]
        d=[NAME,NAME,"native_decode",False,"cuda_event",NAME,NAME,"decode",2,TICK,VARLEN_OP,2,1,1]
        req=[{"id":"a","input_ids":[9,2]},{"id":"b","input_ids":[6]}]
        t={"requests":[{"request_id":3,"token_ids":[5,0]},{"request_id":4,"token_ids":[7,0]}],
           "work_owners":[{"request_id":3,"prefill":[9,2],"decode":[5],"prefill_chunks":1},
                          {"request_id":4,"prefill":[6],"decode":[7],"prefill_chunks":1}],
           "route_counter":{"rows":[p,d],"work_items":3,"phase_widths":[["prefill",1,2],["decode",2,1]]}}
        # Parser-only records: no GPU was queried and no measurement is graded.
        bind_work(t,req,"batch",1,routes)
        bad=copy.deepcopy(t);bad["route_counter"]["rows"]=[list(d[:-1])+[3]]
        with self.assertRaisesRegex(ValueError,"phase, width"):bind_work(bad,req,"batch",1,routes)
        for ph in ("prefill","decode"):
            bad=copy.deepcopy(t);bad["work_owners"][0][ph]=bad["work_owners"][1][ph]
            with self.assertRaisesRegex(ValueError,"owner trajectory"):bind_work(bad,req,"batch",1,routes)
        bad=copy.deepcopy(t);bad["route_counter"]["phase_widths"]=[["decode",2,3]]
        with self.assertRaisesRegex(ValueError,"phase, width"):bind_work(bad,req,"batch",1,routes)
        with self.assertRaisesRegex(ValueError,"width"):bind_work(t,req,"sequential",1,routes)

    def test_diagnostic_prefill_requires_per_row_sdpa_operators(self):
        from tools.d3_score import inspect_diag
        from tools.native_varlen_evidence import NAME,PREFILL
        providers={"decode":NAME,"prefill":PREFILL}
        binding=[NAME,PREFILL,"configured_prefill",False,"cuda_event",PREFILL,PREFILL,"prefill",2,None,None,None,None]
        diag={"ticks":[{"phase":"prefill","selected_width":2,"request_ids":[7,3],"aten":[{"op":"aten::mm","lhs":[2,8],"calls":1}]}],
              "routes":[{"tick":0,"layer":0,"request_ids":[7,3],"path":"paged_dispatcher","engine_invoked":True,
                         "status":"submitted","fallback":None,"binding":binding}],"cuda_events_completed":1}
        with self.assertRaisesRegex(ValueError,"Gather SDPA"):inspect_diag(diag,"cuda","batch",1,providers,geometry=[4,2,16])
        diag["ticks"][0]["aten"].append({"op":"aten::_scaled_dot_product_attention_math","lhs":[],"calls":2})
        d=diag["ticks"][0];op="aten::_scaled_dot_product_attention_math"
        qkvs=[[[1,4,2,16],[1,4,3,16],[1,4,3,16]],[[1,4,1,16],[1,4,1,16],[1,4,1,16]]]
        d.update(input_lengths=[2,1],sequence_lengths=[3,1],
                 operands=[dict(layer=0,leaf="gather",owners=[rid],qkv=q) for rid,q in zip([7,3],qkvs)],
                 leaf_events=[dict(layer=0,op=op,shapes=q) for q in qkvs])
        bad=copy.deepcopy(diag);bad["ticks"][0]["operands"].reverse()
        with self.assertRaisesRegex(ValueError,"Gather owner"):
            inspect_diag(bad,"cuda","batch",1,providers,geometry=[4,2,16])
        self.assertFalse(inspect_diag(diag,"cuda","batch",1,providers,geometry=[4,2,16])["physical_decode_widths"])
        diag["ticks"][0]["aten"][-1]["calls"]=1
        with self.assertRaisesRegex(ValueError,"Gather SDPA"):inspect_diag(diag,"cuda","batch",1,providers,geometry=[4,2,16])

    def test_external_each_trial_has_its_own_two_warmups(self):
        from tools.d3_external_score import independent_rounds
        ids=["p1","p2","p3"]
        def row(p,k,n):return dict(process_run_id=p,measurement_kind=k,measurement_index=n)
        e={"independent_process_ids":ids,"warmups":[row(i,"warmups",j) for i in ids for j in range(2)],
           "trials":[row(i,"trials",0) for i in ids]}
        self.assertTrue(independent_rounds(e))
        for k,v in (("warmups",[]),("warmups",e["warmups"][1:]+[e["warmups"][-1]]),
                    ("trials",e["trials"][:-1]+[e["trials"][0]]),("independent_process_ids",["p1","p2","p2"])):
            self.assertFalse(independent_rounds(dict(e,**{k:v})))
