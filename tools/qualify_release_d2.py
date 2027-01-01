"""Legacy Varlen D2 plus independent HF/plan for the practical SDPA controller.

Practical Native has six arms including separate ordinary projections. Its
controller is practical_campaign and its offline grade is practical_score.
Five-arm legacy receipts cannot qualify that path.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from contextlib import redirect_stdout, nullcontext
from pathlib import Path
from .release_d2_evidence import case_check,demand,grade_numbers,validate_runs,check_ordinary_projection
from layer_streaming.device_domains import device_decision
from .release_d2_routes import validate_routes
from .release_d2_evidence import independent_trajectory
from .d2_coverage import evaluate as evaluate_coverage
from .native_d2_identity import native_identity, check_loaded, validate_work, expected_executor
from .qualify_generic_decode import digest,source_id,checked_sources,observed_sources,MANIFEST
from .qualify_native_varlen import freeze_checkpoint

def build_args(case,ckpt,sm,workspace,weight):
    lim=case["limits"]
    return ["--research-sm",sm,"--research-max-requests",str(lim["max_batch_requests"]),
        "--research-max-context",str(lim["max_context_tokens"]),"--research-workspace-mib",str(workspace),
        "--research-prefill-batch-tokens",str(lim["max_batch_tokens"]),"--","--checkpoint",str(ckpt),
        "--max-active",str(lim["max_active"]),"--max-batch-size",str(lim["max_batch_requests"]),
        "--prefill-chunk-tokens",str(lim["prefill_chunk_tokens"]),"--page-size",str(lim["page_size"]),
        "--page-count",str(lim["page_count"]),"--gpu-weight-budget-mib",str(weight),
        "--safety-margin-mib","1024","--pinned-budget-mib","512","--port","0"]

def tokenizer_pin(ckpt):
    names=("tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt",
           "tokenizer.model","added_tokens.json","chat_template.jinja","generation_config.json")
    pin={f:digest(ckpt/f) for f in names if (ckpt/f).is_file()}
    demand("tokenizer.json" in pin or "tokenizer.model" in pin or {"vocab.json","merges.txt"}<=set(pin),"no tokenizer payload")
    return pin

def wheel_pin(wheel):
    import zipfile
    import layer_streaming
    root=Path(layer_streaming.__file__).resolve().parent
    actual={str(p.relative_to(root.parent)):digest(p) for folder in (root,root.parent/"tools")
            for p in folder.rglob("*.py")}
    with zipfile.ZipFile(wheel) as z:
        names=[n for n in z.namelist() if n.endswith(".py")]
        demand(len(names)==len(set(names)) and set(names)==set(actual),"wheel vs checkout Python payload")
        demand(all(hashlib.sha256(z.read(n)).hexdigest()==actual[n] for n in names),"wheel/source mismatch")
    return {"sha256":digest(wheel),"checked_python_files":len(actual)}

def write_json(path,value):
    with path.open("x") as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)

def load_arm(directory):
    import torch
    report=json.loads((directory/"receipt.json").read_text());raw=directory/"raw.pt"
    demand(report["scope"]=="REAL_CUDA_DIAGNOSTIC_NOT_PRODUCTION" and digest(raw)==report["raw_sha256"],"incomplete/changed raw")
    value=torch.load(raw,weights_only=True,map_location="cpu")
    demand(value["run_id"]==report["run_id"] and value["arm"]==report["arm"] and
           value["identity"]==report["identity"],"unbound run metadata")
    return report,value["data"]

def actual_geometry(ident):
    """The exact config bytes must match the frozen checkpoint, not an inferred logit width."""
    raw=ident.get("checkpoint_config_utf8")
    demand(isinstance(raw,str) and hashlib.sha256(raw.encode("utf-8")).hexdigest()==ident["checkpoint"].get("config.json"),
           "missing or changed frozen config bytes")
    cfg=json.loads(raw)
    layers,vocab=cfg.get("num_hidden_layers"),cfg.get("vocab_size")
    demand(type(layers) is int and layers>0 and type(vocab) is int and vocab>=10 and
           type(ident.get("layers")) is int and layers==ident["layers"],"invalid checkpoint geometry")
    return layers,vocab

def bind_geometry(arm,b,layers,vocab):
    if arm=="hf":
        groups=[s["logits"] for g in ("teacher","free") for s in b[g].values()]
    else:
        demand(type(b.get("layers")) is int and b["layers"]==layers,"actual layer count vs frozen config")
        groups=list(b["raw"].values())
    demand(groups and all(m.ndim==2 and m.shape[1]==vocab for m in groups),"not full frozen vocabulary")

def validate_identity(ident,runs):
    """Credential-free offline gate: a CPU/mock receipt, dirty tree or unpinned package cannot qualify."""
    import re
    from layer_streaming.attention.paged.native_varlen_abi import VARLEN_SCHEMA
    from .qualify_generic_decode import ROOT
    h=ident.get("device",{})
    def sha(v):return isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) is not None
    demand(ident.get("source")==source_id() and checked_sources(ident["source"]), "grade in exact clean checkout")
    demand(re.fullmatch("[0-9a-f]{32}",str(h.get("gpu_uuid",""))) and int(h["gpu_uuid"],16)!=0 and
           type(h.get("driver_version")) is int and h["driver_version"]>0 and
           re.fullmatch("[0-9a-fA-F]+:[0-9a-fA-F]+:[0-9a-fA-F]+[.][0-9a-fA-F]+",str(h.get("pci",""))) and
           h.get("device_name") and h.get("torch")=="2.4.1+cu121" and h.get("cuda_build")=="12.1" and
           device_decision(h.get("sm"), "d2_probe").allowed and ident.get("abi")==VARLEN_SCHEMA and
           ident.get("dtype")=="bf16","missing physical card/software ABI identity")
    demand(sha(ident.get("wheel",{}).get("sha256")) and ident["wheel"].get("checked_python_files",0)>0 and
           {"config.json","model.safetensors.index.json"}<=set(ident.get("checkpoint",{})) and
           any(n.endswith(".safetensors") for n in ident["checkpoint"]) and
           all(sha(v) for v in ident["checkpoint"].values()) and ident.get("tokenizer") and
           all(sha(v) for v in ident["tokenizer"].values()) and sha(ident.get("case_sha256")),"checkpoint/wheel/tokenizer identity")
    demand(ident.get("native")==native_identity(h["sm"]), "missing or changed Native v2 identity")
    checked={}
    for run in runs:
        check_loaded(ident,run)
        for name,value in run["runtime_sources"].items():
            path=(ROOT/name).resolve()
            demand(not Path(name).is_absolute() and path.is_relative_to(ROOT) and path.is_file(),"foreign runtime source")
            if name not in checked:checked[name]=digest(path)
            demand(checked[name]==value,"runtime source fingerprint mismatch")
        demand("tools/release_d2_capture.py" in run["runtime_sources"],"missing actual capture module")

def check_entry(m,case,ckpt,sm,workspace,weight):
    from layer_streaming.entry_manifest import NATIVE, SDPA
    l=case["limits"]; controls=dict(m.limits)
    native = dict(m.native)
    if m.profile == SDPA:
        from .t07_selection import KEYS, runtime_selection
        from .t07_formal_capture import capture_selection
        if capture_selection(m.profile, native, controls) is not None:
            runtime_selection(m.profile, native, controls)
            native = {k:v for k,v in native.items() if k not in KEYS and k != "attention_mode"}
    demand(m.profile in (NATIVE,SDPA) and m.checkpoint==ckpt and native==dict(sm=sm,workspace_mib=workspace,
           max_context=l["max_context_tokens"],prefill_batch_tokens=l["max_batch_tokens"]), "entry target/plan mismatch")
    for key,wanted in dict(page_size=l["page_size"],page_count=l["page_count"],max_active=l["max_active"],
            max_batch_size=l["max_batch_requests"],prefill_chunk_tokens=l["prefill_chunk_tokens"],
            gpu_weight_budget_mib=weight).items():
        demand(controls[key]==wanted,"entry/case mismatch: "+key)

def frozen_inventory(ident,manifest):
    name=ident.get("checkpoint_name")
    demand(type(name) is str and Path(name).name==name and name,"missing checkpoint inventory key")
    inv={}
    for line in manifest.read_text().splitlines():
        if line.strip():
            value,path=line.split();parts=Path(path).parts
            if len(parts)==2 and parts[0]==name:
                demand(parts[1] not in inv,"duplicate frozen inventory name")
                inv[parts[1]]=value
    demand(inv and inv==ident["checkpoint"],"raw weights/config differ from independently supplied frozen inventory")

def reference_calibration(dirs,target,manifest):
    """Same-family resident-fit checkpoint, same card/ABI, independent separate arms."""
    from .d2_reference_execution import RESIDENT,OFFLOAD,verify_reference,compare_reference_rows
    demand(dirs and len(dirs)==2,"offload requires paired resident/offload calibration directories")
    (r,a),(s,b)=[load_arm(d) for d in dirs]
    ident=r["identity"]
    demand(r["arm"]==s["arm"]=="hf" and ident==s["identity"] and r["run_id"]!=s["run_id"]
           and r["pid"]!=s["pid"] and r["started_ns"]<r["ended_ns"] and s["started_ns"]<s["ended_ns"]
           and (r["ended_ns"]<=s["started_ns"] or s["ended_ns"]<=r["started_ns"]),"non-independent calibration")
    validate_identity(ident,[r,s]);frozen_inventory(ident,manifest)
    fields=("device","source","wheel","abi","dtype","transformers","python")
    demand(all(ident[k]==target[k] for k in fields),"calibration target environment differs")
    cfg,tgt=[json.loads(x["checkpoint_config_utf8"]) for x in (ident,target)]
    demand(cfg.get("model_type") and cfg["model_type"]==tgt["model_type"] and cfg.get("architectures")
           and cfg["architectures"]==tgt["architectures"],"foreign calibration model family")
    demand(ident["case"]["panel"]=="primary","need full primary calibration")
    layers,vocab=actual_geometry(ident)
    for run,cap,mode in ((r,a,RESIDENT),(s,b,OFFLOAD)):
        demand("tools/d2_reference_execution.py" in run["runtime_sources"],"missing reference runtime source")
        verify_reference(cap["reference_execution"],expected_mode=mode,ident=ident)
    demand(a["reference_execution"]["owners"]==b["reference_execution"]["owners"] and
           a["reference_execution"]["calls"]==b["reference_execution"]["calls"],"placement changed actual model execution")
    counts=compare_reference_rows(ident["case"],a,b,layers=layers,vocab=vocab,require_cuda=True,
                                  config_utf8=ident["checkpoint_config_utf8"],transformers_version=ident["transformers"])
    return {"case_sha256":ident["case_sha256"],"raw_sha256":[r["raw_sha256"],s["raw_sha256"]],"rows":counts,
            "checkpoint":ident["checkpoint_name"],"hf_class":b["class"],"hf_source":b["hf_source"],"accelerate":b["reference_execution"]["accelerate"]}

def grade_directories(case,dirs,*,case_sha256,manifest,entry_sha256=None,reference_mode="resident",calibration_dirs=None,over_vram_checkpoint=None,coverage_contract=None):
    reports=[];data=[]
    for path in dirs:
        a,b=load_arm(path);reports.append(a);data.append(b)
    demand([a["arm"] for a in reports]==["teacher","hf","serial","serial","free"],"incorrect arm producer")
    ident=reports[0]["identity"]
    demand(ident.get("argv_schema") == "native_varlen_ragged_v1",
           "legacy D2 requires Varlen captures, use tools.practical_score for SDPA")
    demand(all(a["identity"]==ident and a["runtime_sources"] and a["started_ns"]<a["ended_ns"] for a in reports)
           and len({a["run_id"] for a in reports})==5 and len({a["raw_sha256"] for a in reports})==5,
           "not independent identical-environment runs")
    demand(reports[2]["pid"]!=reports[3]["pid"] and (reports[2]["ended_ns"]<=reports[3]["started_ns"] or reports[3]["ended_ns"]<=reports[2]["started_ns"]),
           "singleton reruns must run separately")
    validate_identity(ident,reports)
    from .d2_reference_execution import verify_reference,verify_hf_implementation
    hf_provenance=verify_hf_implementation(data[1],ident["checkpoint_config_utf8"],ident["transformers"])
    reference=verify_reference(data[1].get("reference_execution"),expected_mode=reference_mode,ident=ident)
    demand("tools/d2_reference_execution.py" in reports[1]["runtime_sources"],"missing HF placement source")
    calibration=None
    if reference_mode=="cpu_weight_offload":
        calibration=reference_calibration(calibration_dirs,ident,manifest)
        demand(data[1]["class"]==calibration["hf_class"] and data[1]["hf_source"]==calibration["hf_source"],"different HF source/class from calibration")
        demand(reference["accelerate"]==calibration["accelerate"],"different Accelerate version from calibration")
    else:
        demand(not calibration_dirs,"unrequested reference calibration")
    frozen_inventory(ident,manifest)
    demand(ident.get("entry_manifest_sha256")==entry_sha256,"different frozen entry manifest")
    layers,vocab=actual_geometry(ident)
    demand(ident["case"]==case and ident["case_sha256"]==case_sha256,"case substitution")
    placements = [b["placement"] for r,b in zip(reports,data) if r["arm"]!="hf"]
    demand(all(p==placements[0] for p in placements),"changed resident/streamed placement")
    assembled=[]
    storage="streamed" if expected_executor(ident).stream_lm_head else "resident"
    for a,b in zip(reports,data):
        bind_geometry(a["arm"],b,layers,vocab)
        if a["arm"]!="hf":
            if ident.get("entry_manifest_sha256"):assembled.append(b["entry_identity"])
            from .release_d2_routes import NAME
            validate_routes(b["calls"],b["events"],layers,provider=NAME)
            validate_work(b,layers,ident["native"]["writer"],vocab,storage)
            if a["arm"] in ("free","teacher"):
                normal=b["ordinary_control"]
                demand(b["placement"]==normal["placement"],"different ordinary placement")
                if ident.get("entry_manifest_sha256"):assembled.append(normal["entry_identity"])
                bind_geometry(a["arm"],normal,layers,vocab)
                validate_routes(normal["calls"],normal["events"],layers,provider=NAME)
                check_ordinary_projection(b,normal)
                validate_work(normal,layers,ident["native"]["writer"],vocab,storage)
        else:
            for group in ("teacher","free"):
                for r in case["requests"]:
                    seq=b[group][r["id"]]
                    demand(len(seq["ops"])==len(r["forced_ids"])+1 and all(x==
                        [{"layer":i,"ops":{"aten::_scaled_dot_product_flash_attention":1}} for i in range(ident["layers"])] for x in seq["ops"]),"HF physical path")
    if ident.get("entry_manifest_sha256"):
        demand(len(assembled)==6 and all(x==assembled[0] for x in assembled) and
               assembled[0]["profile"]=="native_varlen_research" and assembled[0]["device"]=="cuda:0" and
               assembled[0]["phase_providers"]==dict(prefill="gather_sdpa_prefill",decode=NAME) and
               assembled[0]["writer"]==ident["native"]["writer"] and
               assembled[0]["checkpoint_sha256"]==ident["entry_checkpoint_sha256"],"unified entry mismatch")
    result=grade_numbers(case,*data)
    result["independent"]=independent_trajectory(case,*data,result)
    result["coverage"]=evaluate_coverage(case,dict(teacher=data[0],s1=data[2],s2=data[3],free=data[4]),
                                         coverage_contract,case_sha256,entry_sha256)
    result["complete_pass"]=(result["strict"] and result["practical"] and result["independent"]["passed"]
                             and result["coverage"]["passed"])
    result.update(entry_scope="unified_manifest_observed" if assembled else "private_launcher_only_not_unified",
        identity=ident,verified_hf_implementation=hf_provenance,reference_execution=reference,reference_calibration=calibration,entry_identity=assembled[0] if assembled else None,
        practical_status="PRACTICAL_PASS" if result["practical"] else "PRACTICAL_FAIL",
        strict_status="STRICT_PASS_THIS_PANEL" if result["strict"] else "STRICT_FAIL")
    result["over_vram_qualification"]={"status":"NOT_RUN","claim":False}
    if over_vram_checkpoint is not None:
        from .over_vram_qualification import weight_inventory,assess
        demand(reference_mode==OFFLOAD and calibration is not None,"over-VRAM D2 requires calibrated independent weight offload")
        inv=weight_inventory(over_vram_checkpoint,pinned=ident["checkpoint"])
        result["over_vram_qualification"]=assess(inv,data[1].get("offload_weight_proof",{}),data[1].get("whole_card"),
            "GPU-"+str(uuid.UUID(hex=ident["device"]["gpu_uuid"])),qualified=result["complete_pass"])
    result["runs"]=[{"arm":a["arm"],"raw_sha256":a["raw_sha256"],"run_id":a["run_id"]} for a in reports]
    result["scope"]="this case/checkout/device/checkpoint only; diagnostic instrumentation is NOT a timing benchmark"
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument("arm",choices=("plan","hf","teacher","serial","free","grade"))
    p.add_argument("--case",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--manifest",type=Path,default=MANIFEST);p.add_argument("--wheel",type=Path)
    p.add_argument("--coverage-contract",type=Path,help="grade: predeclared capacity contract. Without it, scores only")
    p.add_argument("--entry-manifest",type=Path,help="explicit validated unified Native service; must match this case")
    from .d2_reference_execution import MODES,RESIDENT,OFFLOAD,prepare,observe,fingerprint
    p.add_argument("--reference-mode",choices=MODES,default=RESIDENT,help="HF producer or expected grade placement; no automatic fallback")
    p.add_argument("--reference-calibration",nargs=2,type=Path,metavar=("FIT_HF_RESIDENT","FIT_HF_OFFLOAD"))
    p.add_argument("--over-vram-checkpoint",type=Path,help="grade only: independently rehash BF16 tensor payloads and require > actual NVML physical VRAM")
    p.add_argument("--sm");p.add_argument("--workspace-mib",type=int,default=128);p.add_argument("--gpu-weight-mib",type=int,default=4096)
    p.add_argument("--timeout",type=float,default=300);p.add_argument("--inputs",nargs=5,type=Path,metavar=("TEACHER","HF","SERIAL_1","SERIAL_2","HTTP_FREE"))
    a=p.parse_args(argv); case=json.loads(a.case.read_text());case_check(case);out=a.output;out.mkdir(parents=True,exist_ok=False)
    if a.reference_mode!=RESIDENT and a.arm not in ("hf","grade"):
        p.error("--reference-mode is only for hf/grade")
    if a.over_vram_checkpoint and a.arm!="grade":p.error("--over-vram-checkpoint is grade-only")
    if a.arm=="grade":
        if a.entry_manifest is not None:
            from layer_streaming.entry_manifest import NATIVE, load_manifest
            if load_manifest(a.entry_manifest).profile != NATIVE:
                p.error("legacy D2 grade is Varlen only. Use tools.practical_score for SDPA six-arm grading")
        if not a.inputs:p.error("--inputs TEACHER HF SERIAL_1 SERIAL_2 HTTP_FREE")
        report=grade_directories(case,a.inputs,case_sha256=digest(a.case),manifest=a.manifest,reference_mode=a.reference_mode,calibration_dirs=a.reference_calibration,
            entry_sha256=digest(a.entry_manifest) if a.entry_manifest else None,over_vram_checkpoint=a.over_vram_checkpoint,
            coverage_contract=json.loads(a.coverage_contract.read_text()) if a.coverage_contract else None);write_json(out/"report.json",report)
        return 0 if report["complete_pass"] and (not a.over_vram_checkpoint or report["over_vram_qualification"]["claim"]) else 1
    if not a.checkpoint or not a.sm or a.timeout<=0:p.error("explicit --checkpoint and --sm are required")
    from tools.serve_native_varlen_research import main as serve
    ckpt=a.checkpoint.resolve(); cfg=json.loads((ckpt/"config.json").read_text());case_check(case,cfg["vocab_size"])
    entry=None;entry_sha=None
    practical=False
    if a.entry_manifest is not None:
        from layer_streaming.entry_manifest import load_manifest,serve_manifest,service_arguments
        entry=load_manifest(a.entry_manifest);entry_sha=digest(a.entry_manifest);check_entry(entry,case,ckpt,a.sm,a.workspace_mib,a.gpu_weight_mib)
        from layer_streaming.entry_manifest import SDPA
        if entry.profile == SDPA:
            practical=True
            demand(a.arm in ("hf","plan"), "practical candidate requires native_sdpa_capture")
            if a.arm=="hf":
                from .practical_device import active
                binding = active(os.environ)
                demand(binding["sm"] == a.sm, "HF device authorization and manifest disagree")
                if "dense_compute_mode" in dict(entry.native):
                    demand(os.environ.get("CASCADE_DIAGNOSTIC_EVIDENCE") == "1",
                           "formal reference requires captured device evidence")
                if "CASCADE_DIAGNOSTIC_EVIDENCE" in os.environ:
                    from .practical_cuda_capture import CudaObservation, enabled
                    demand(enabled() and isinstance(binding.get("diagnostic"), dict) and binding["diagnostic"]
                           and a.reference_mode == RESIDENT, "missing resident diagnostic HF authorization")
        argv=service_arguments(entry.profile,entry.checkpoint,entry.limits,entry.native)
    else:
        argv=build_args(case,ckpt,a.sm,a.workspace_mib,a.gpu_weight_mib)
    with (out/"plan.json").open("x") as f,redirect_stdout(f):
        serve(argv+["--plan-only"],_manifest=entry)
    if entry is not None:
        def serve(_args,*,on_listening):
            entry.verify()
            return serve_manifest(entry,on_listening=on_listening)
    if a.arm=="plan":
        write_json(out/"receipt.json",{"scope":"PLAN_ONLY_GPU_NOT_RUN","case":case,"argv":argv,"entry_manifest_sha256":entry_sha});return 0
    import torch,transformers
    from layer_streaming.attention_target import AttentionTarget
    from tools.research_old_model_replay import research_hw
    from .qwen4_artifact_identity import checkpoint_identity
    src=source_id();demand(checked_sources(src) and a.wheel is not None,"require clean source and matching --wheel")
    weight,stats,stamps=freeze_checkpoint(ckpt,a.manifest,full=True);tok=tokenizer_pin(ckpt); extra=checkpoint_identity(ckpt)
    hw=research_hw(torch,AttentionTarget(a.sm))
    if practical:
        from .practical_device import verify_driver
        verify_driver(binding, hw, a.sm, hw["device_name"])
        schema = str(torch.ops.aten.scaled_dot_product_attention.default._schema)
        argv_schema = "native_practical_sdpa_hf_v1"
    else:
        from layer_streaming.attention.paged.native_varlen_abi import native_varlen_flash_op
        schema = str(native_varlen_flash_op()._schema)
        argv_schema = "native_varlen_ragged_v1"
    wid=wheel_pin(a.wheel)
    ident={"case":case,"case_sha256":digest(a.case),"args":argv,"abi":schema,"source":src,"wheel":wid,
       "checkpoint":weight,"checkpoint_meta":extra,"tokenizer":tok,"device":hw,"dtype":"bf16","layers":cfg["num_hidden_layers"],
       "transformers":str(transformers.__version__),"python":sys.version,"argv_schema":argv_schema}
    if practical:
        ident.update(reference_profile=entry.profile, session_id=binding["session_id"],
                     policy_sha256=binding["policy_sha256"])
    ident.update(native=native_identity(a.sm),checkpoint_name=ckpt.name,checkpoint_config_utf8=(ckpt/"config.json").read_bytes().decode("utf-8"),entry_manifest_sha256=entry_sha, entry_checkpoint_sha256=entry.sha256 if entry else None)
    rid=str(uuid.uuid4());started=time.time_ns()
    collector = None
    if a.arm=="hf":
        from .release_d2_capture import hf_capture
        hf=transformers.AutoModelForCausalLM.from_pretrained(ckpt,local_files_only=True,trust_remote_code=False,
            torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map=("cpu" if a.reference_mode==OFFLOAD else "cuda:0")).eval()
        demand(hf.config._attn_implementation=="sdpa" and next(hf.parameters()).dtype==torch.bfloat16,"wrong HF precision/implementation")
        if a.reference_mode==OFFLOAD:
            from .d3_observe import loaded_weights,card_identity
            host_weights=loaded_weights(hf.named_parameters(remove_duplicate=False))
            physical_card=card_identity(torch.device("cuda:0"))
        prepare(hf,a.reference_mode,"cuda:0")
        if practical and "CASCADE_DIAGNOSTIC_EVIDENCE" in os.environ:
            heads = hf.config.num_attention_heads
            geometry = (heads, hf.config.num_key_value_heads,
                        getattr(hf.config,"head_dim",None) or hf.config.hidden_size // heads)
            collector = CudaObservation(out, "hf", card=hw, run_id=rid, session_id=ident["session_id"],
                case_sha256=ident["case_sha256"], entry_sha256=entry_sha, layers=ident["layers"],
                geometry=geometry, hidden_size=hf.config.hidden_size, vocab_size=hf.config.vocab_size)
        with (collector.journal.protect() if collector is not None else nullcontext()), observe(hf,a.reference_mode,"cuda:0") as ref:
            data=hf_capture(hf,case,"cuda:0",cuda=True,offloaded=a.reference_mode==OFFLOAD,diagnostic=collector)
        import importlib.metadata as metadata
        ref.update(card=research_hw(torch,AttentionTarget(a.sm)),checkpoint_fingerprint=fingerprint(weight),
                   transformers=str(transformers.__version__),torch=str(torch.__version__),
                   accelerate=metadata.version("accelerate") if a.reference_mode==OFFLOAD else None)
        data["reference_execution"]=ref
        if a.reference_mode==OFFLOAD:data.update(offload_weight_proof=host_weights,whole_card=physical_card)
    else:
        from .release_d2_http import service_capture
        data=service_capture(serve,argv,case,a.arm,a.timeout)
        validate_runs(case,data,a.arm)
        if a.arm in ("teacher","free"):
            # Fresh private service, same scheduled inputs, untouched ordinary LM-head finish.
            normal=service_capture(serve,argv,case,a.arm,a.timeout,selected_only=True)
            check_ordinary_projection(data,normal);data["ordinary_control"]=normal
    demand(src==source_id() and stamps()==stats and tokenizer_pin(ckpt)==tok and checkpoint_identity(ckpt)==extra,
           "source/checkpoint changed during run")
    demand(ident["native"]==native_identity(a.sm),"Native sources changed during run")
    if practical:
        demand(active(os.environ) == binding, "reference authorization changed")
    with collector.journal.protect() if collector is not None else nullcontext():
        if collector is not None:
            collector.seal(data)
        raw=out/"raw.pt";torch.save(dict(arm=a.arm,run_id=rid,identity=ident,data=data),raw)
        raw_sha = digest(raw)
        proof = {} if collector is None else collector.publish(raw_sha)
    write_json(out/"receipt.json",dict(scope="REAL_CUDA_DIAGNOSTIC_NOT_PRODUCTION",arm=a.arm,run_id=rid,identity=ident,
        pid=os.getpid(),started_ns=started,ended_ns=time.time_ns(),runtime_sources=observed_sources(),raw_sha256=raw_sha,**proof))
    return 0

if __name__=="__main__":raise SystemExit(main())
