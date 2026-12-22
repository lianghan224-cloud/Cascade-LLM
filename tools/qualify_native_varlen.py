"""Parameterised GPU acceptance for explicit Native varlen. Never a performance run or production switch.

First --emit-scenario PATH --width N, edit prompt IDs, then run --plan-only.
Run --reference-only and --cuda-execute (with --reference <HF dir>/hf_reference.pt) on the same reserved card.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path

from .native_varlen_evidence import scenario, compare_capture, NAME
from .research_old_model_replay import (research_hw, check_hf_run, load_reference, produce_hf_reference, verify_route_ledger)
from .qualify_generic_decode import digest, source_id, observed_sources, MANIFEST, checked_sources
from .qwen4_artifact_identity import checkpoint_identity


def freeze_checkpoint(path, manifest, *, full):
    inventory={}
    for line in manifest.read_text().splitlines():
        if not line.strip():continue
        value,filename=line.split()
        parts=Path(filename).parts
        if len(parts)!=2 or parts[0]!=path.name:continue
        if len(value)!=64 or any(v not in "0123456789abcdef" for v in value) or parts[1] in inventory:
            raise ValueError("invalid or duplicate pinned hash")
        inventory[parts[1]]=value
    meta={"model.safetensors.index.json","config.json"}
    shards=set(json.loads((path/"model.safetensors.index.json").read_text())["weight_map"].values())
    if any(Path(s).name!=s or not s.endswith(".safetensors") for s in shards) or set(inventory)!=shards|meta:
        raise ValueError("manifest does not bind indexed payload and model configuration")
    def stamps():
        return {k:((path/k).stat().st_ino,(path/k).stat().st_size,(path/k).stat().st_mtime_ns) for k in inventory}
    first=stamps()
    if any(digest(path/k)!=inventory[k] for k in (inventory if full else meta)) or stamps()!=first:
        raise ValueError("immutable checkpoint mismatch or payload changed during verification")
    return inventory,first,stamps


def example(n):
    if n<2:raise ValueError("qualification requires at least two requests")
    return {"max_new_tokens":2*n+8,"requests":[{"id":i+1,"prompt":[17+(j+i)%23 for j in range(12+i)],
            "join":"late" if i==n-1 else "initial","cancel":i==n-1} for i in range(n)]}


def main(argv=None):
    from .serve_native_varlen_research import main as serve
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=p.add_mutually_exclusive_group(required=True)
    for k in ("plan-only","reference-only","cuda-execute"):mode.add_argument("--"+k,action="store_true")
    mode.add_argument("--emit-scenario",type=Path)
    p.add_argument("--width",type=int,default=5)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--manifest",type=Path,default=MANIFEST)
    p.add_argument("--scenario",type=Path);p.add_argument("--output",type=Path);p.add_argument("--reference",type=Path)
    p.add_argument("--research-sm");p.add_argument("--max-width",type=int);p.add_argument("--max-context",type=int)
    p.add_argument("--workspace-mib",type=int,default=128);p.add_argument("--gpu-weight-mib",type=int);p.add_argument("--gpu-memory-mib",type=int)
    p.add_argument("--page-size",type=int,default=16);p.add_argument("--timeout",type=float,default=300)
    a=p.parse_args(argv)
    if a.emit_scenario:
        with a.emit_scenario.open("x") as f:json.dump(example(a.width),f,indent=2)
        return 0
    if (not all((a.checkpoint,a.scenario,a.output,a.research_sm,a.max_width,a.max_context))
            or a.cuda_execute!=bool(a.reference) or a.timeout<=0 or (a.gpu_weight_mib is not None and a.gpu_weight_mib<0) or (a.gpu_memory_mib is not None and a.gpu_memory_mib<=0)):
        p.error("supply checkpoint, scenario, output, explicit SM/width/context and --reference only in CUDA execute mode")
    ckpt=a.checkpoint.resolve(); cfg=json.loads((ckpt/"config.json").read_text()); spec=json.loads(a.scenario.read_text())
    req,count=scenario(spec,vocab=cfg["vocab_size"]); prompts=[r["prompt"] for r in req];n=len(req)
    if n>a.max_width or max(map(len,prompts))+count>a.max_context or a.page_size<=0:
        p.error("scenario exceeds configured width or context")
    a.output.mkdir(parents=True,exist_ok=False)
    h,stamp,stamps=freeze_checkpoint(ckpt,a.manifest,full=not a.plan_only)
    ident=checkpoint_identity(ckpt)
    from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_SCHEMA,native_varlen_flash_op
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan
    from layer_streaming.model_config import load_local_model_config
    from layer_streaming.model_registry import resolve_model
    config=load_local_model_config(ckpt); model=resolve_model(config); geom=model.adapter().build_geometry(config)
    assembly=model.family.serve_assembly
    if assembly=="single_expert":
        if a.gpu_weight_mib is not None:p.error("expert assembly needs --gpu-memory-mib, not a weight cap")
        budget=["--gpu-memory-budget-mib",str(a.gpu_memory_mib if a.gpu_memory_mib is not None else 22528)]
    elif assembly in ("single_dense","dense_rank"):
        if a.gpu_memory_mib is not None:p.error("Dense assembly takes --gpu-weight-mib, not total memory")
        budget=["--gpu-weight-budget-mib",str(a.gpu_weight_mib if a.gpu_weight_mib is not None else 4096)]
    else:p.error("unqualified service assembly for Native varlen replay: "+str(assembly))
    pre=max(map(len,prompts))
    plan=NativeVarlenResearchPlan(target=AttentionTarget(a.research_sm),device_index=0,
         geometry=(geom.num_attention_heads,geom.num_key_value_heads,geom.head_dim),page_size=a.page_size,
         max_batch_requests=a.max_width,max_visible_length=a.max_context,max_prefill_tokens=pre,workspace_bytes=a.workspace_mib*(1024**2))
    layers=geom.num_hidden_layers
    args=["--research-sm",a.research_sm,"--research-max-context",str(a.max_context),"--research-max-requests",str(a.max_width),
          "--research-workspace-mib",str(a.workspace_mib),"--","--checkpoint",str(ckpt),"--max-active",str(a.max_width),
          "--max-batch-size",str(a.max_width),"--prefill-chunk-tokens",str(pre),"--page-size",str(a.page_size),
          "--page-count",str(a.max_width*((a.max_context+a.page_size-1)//a.page_size)+2),
          *budget,"--safety-margin-mib","1024","--pinned-budget-mib","512","--port","0"]
    src=source_id()
    scope=dict(serve_assembly=assembly,service_budget=budget,geometry=list(plan.geometry),page_size=a.page_size,max_width=a.max_width,context=a.max_context,prefill=pre,
               workspace_bytes=plan.workspace_bytes,scenario_sha256=digest(a.scenario),checkpoint_manifest_sha256=digest(a.manifest),
               expected_aten_schema=VARLEN_SCHEMA,route=NAME,target=a.research_sm,source_tree=src["tree"],
               prompt_identity=ident,payload_sha256=h)
    report={"status":"NOT_QUALIFIED","GPU":"NOT_RUN","scope":scope,"source":src,"service_argv":args}
    def save(): (a.output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    save()
    with (a.output/"plan.json").open("x") as f,redirect_stdout(f): serve(args+["--plan-only"])
    if a.plan_only:return 0
    if not checked_sources(src):raise ValueError("real qualification requires a clean frozen executable checkout")
    import torch,transformers
    hw=research_hw(torch,plan.target);plan.check_device("cuda:0")
    op=native_varlen_flash_op()
    reference_identity=dict(scope=scope,hardware=hw,transformers=str(transformers.__version__),source=src["head"],
                            actual_aten_schema=str(op._schema))
    report.update(runtime_identity=reference_identity,GPU="STARTED_NOT_QUALIFIED");save()
    if a.reference_only:
        a.model=cfg["model_type"];a.reference_gpu=True;a.reference_attn="sdpa"
        produce_hf_reference(a,ckpt,ident,prompts,count,research_ident=reference_identity,original_stamps=stamp,stamps=stamps)
        report.update(GPU="HF_REFERENCE_ONLY",status="HF_REFERENCE_ONLY",reference_sha256=digest(a.output/"hf_reference.pt"));save()
        return 0
    ref,refsha=load_reference(a.reference,model=cfg["model_type"],prompts=prompts,count=count,identity=ident,
                                attention="sdpa",vocab_size=cfg["vocab_size"])
    if ref["device"]!="cuda:0" or ref["torch"]!=hw["torch"] or ref["transformers"]!=reference_identity["transformers"]:
        raise ValueError("independent reference not generated on this runtime")
    check_hf_run(ref["research_witness"],reference_identity,requests=n,steps=count,layers=layers)
    report["reference_sha256"]=refsha
    from .native_varlen_http_capture import capture
    result=capture(serve,args,spec,a.timeout);blob=a.output/"raw_replay.pt";torch.save(result,blob)
    report.update(GPU="EXECUTED_UNQUALIFIED",raw_sha256=digest(blob),errors=result["errors"],executed_sources=observed_sources())
    save()
    if result["errors"] or stamp!=stamps() or checkpoint_identity(ckpt)!=ident or source_id()!=src:
        raise RuntimeError("incomplete replay or changed checkpoint/source; retained raw evidence")
    summary=compare_capture(spec,result["calls"],result["events"],result["transitions"],result["responses"],result["raw"],
                            ref["reference"],layers)
    widths=Counter()
    for c in result["calls"]: widths[("full_prefill" if c["phase"]=="prefill" else "decode",len(c["request_ids"]))]+=layers
    verify_route_ledger(result["stats"],NAME,require_cuda=True,scheduled_widths=widths,dynamic=True)
    report.update(status="PASS_BOUNDED_SCENARIO_ONLY",GPU="REAL_CUDA",summary=summary,
                  scope_note="last prompt row and each decode full vocabulary; actual prefill/decode, HTTP SSE, service.cancel; no throughput claim")
    save();return 0


if __name__=="__main__": raise SystemExit(main())
