"""Execute frozen attention boundaries. CPU reference is a separate mode, not a CUDA receipt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from tools.a4_operator_fixture import default_paged_registry, require, run_case
from layer_streaming.attention.paged import native_varlen_research as native
from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16Research
from layer_streaming.attention.paged.flash2_physical import Flash2PagedResearchPlan


def guard(arm,execute):
    if arm=="cpu-reference":
        require(not execute,"--cuda-execute is incompatible with CPU fixtures")
    else:
        require(arm in ("native","fa2") and execute and
                re.fullmatch(r"[0-9]+",os.environ.get("CUDA_VISIBLE_DEVICES","")) is not None,
                "CUDA execution requires --cuda-execute and exactly one explicit visible ordinal")


def validate(matrix):
    require(matrix["schema"]=="cascade.acceptance.matrix.v1","unknown matrix schema")
    s=matrix["scope"]; lm=s["limits"]; p=lm["page_size"]; m=s["max_context"]
    h,k,d=s["geometry"]
    require(all(type(x) is int and x>0 for x in (h,k,d,p,m)) and h%k==0 and m>=2
            and s["dtype"]=="bf16" and m==lm["max_context_tokens"] and m<=s["model_context"]
            and s["geometry_class"]==("MHA" if h==k else "MQA" if k==1 else "GQA"),"invalid matrix scope")
    gates=matrix["gates"]["strict"]
    require(gates["atol"]==gates["rtol"]==.05,"frozen .05/.05 gate required")
    expected={p-1,p,p+1,63,64,65,m,m+1}
    if m>=2048: expected.update(range(2047,2052))
    cases=matrix["attention_boundaries"]
    require([c["visible_tokens"] for c in cases]==sorted(x for x in expected if x>=1),
            "incomplete/changed physical boundary matrix")
    for c in cases:
        v=c["visible_tokens"]
        require(c["prompt_tokens"]==v-1 and c["decode_input_tokens"]==1 and c["max_new_tokens"]==2
                and c["reservation_tokens"]==v+1 and c["last_page_valid"]==(v-1)%p+1
                and c["physical_operator_expected"]==("ACCEPT" if 2<=v<=m else "REJECT")
                and c["service_expected"]==("ACCEPT" if 2<=v and v+1<=m else "REJECT")
                and c["require_fragmented_physical_pages"]==(v>p) and c["require_causal_mask"] is True,
                "service reserve and physical domains cannot be substituted")
    return s,cases


def plans(matrix,arm):
    s,cases=validate(matrix); lm=s["limits"]; hkd=tuple(s["geometry"])
    params=(lm["page_size"],lm["max_batch_requests"],s["max_context"],lm["prefill_chunk_tokens"])
    if arm=="fa2":
        require(s["target_sm"]=="sm86" and matrix["fa2"]["enabled"] is True and
                matrix["fa2"]["status"]=="PLAN_ONLY_NOT_QUALIFIED","not an admitted SM86 FA2 plan")
        reg=Flash2PagedResearchPlan(0,hkd,*params,s["decode_workspace_bytes"]).registry()
        names=(Flash2PagedBF16Research.name,)*2
    else:
        plan=native.NativeVarlenResearchPlan(native.AttentionTarget(s["target_sm"]),device_index=0,
            geometry=hkd,page_size=params[0],max_batch_requests=params[1],max_visible_length=params[2],
            max_prefill_tokens=params[3],max_prefill_batch_tokens=lm["max_batch_tokens"],
            workspace_bytes=s["decode_workspace_bytes"])
        reg=plan.registry(); plan.resolve_service(reg); names=(native.NAME,native.PREFILL)
    admission=reg.get(names[0]).attention_backend.admission
    rejected=[]
    for c in cases:
        v=c["visible_tokens"]
        if c["physical_operator_expected"]=="ACCEPT":
            admission.validate_request_length(v)
        else:
            try: admission.validate_request_length(v)
            except (ValueError,RuntimeError) as e: rejected.append({"visible":v,"cause":str(e)})
            else: raise ValueError("real provider admitted out-of-range request")
    if arm=="cpu-reference": reg=default_paged_registry(load_cuda=False); names=("reference_paged_exact",)*2
    return s,cases,reg,names,rejected


def save(path,obj):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(obj,stream,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
        stream.write("\n")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--matrix",type=Path,required=True)
    p.add_argument("--matrix-sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=("cpu-reference","native","fa2"),required=True)
    p.add_argument("--cuda-execute",action="store_true")
    a=p.parse_args(argv)
    guard(a.arm,a.cuda_execute)  # Before any CUDA discovery, init, or tensor allocation.
    data=a.matrix.read_bytes(); digest=hashlib.sha256(data).hexdigest()
    require(digest==a.matrix_sha256,"frozen matrix hash mismatch")
    matrix=json.loads(data); s,cases,reg,names,rejected=plans(matrix,a.arm)
    from tools.qualify_generic_decode import source_id
    identity=source_id()
    if a.arm!="cpu-reference":
        original=matrix["identity"]["source"]
        require(not original["dirty"] and not identity["dirty"] and (original["head"],original["tree"])==
                (identity["head"],identity["tree"]), "CUDA case must run at the exact clean matrix source")
    a.out.mkdir(parents=True,exist_ok=False)
    report={"schema":"cascade.a4.operator.v1","arm":a.arm,"matrix_sha256":digest,"source":identity,
        "scope":s,"cases":[],"host_admission_rejected_before_runtime":rejected,"coverage_scope":
        "Synthetic operator inputs only; no model logits, production service, performance or transfer qualification",
        "GPU":"NOT_RUN","production_qualification":"NOT_QUALIFIED"}
    try:
        for c in cases:
            if c["physical_operator_expected"]!="ACCEPT": continue
            gpu=None
            if a.arm!="cpu-reference":
                from tools.a4_cuda_observation import GPUWitness
                gpu=GPUWitness(a.arm,s)
            v=c["visible_tokens"]
            result=run_case(s,v,reg,names,gpu)
            path=a.out/f"visible-{v}.json";save(path,result)
            report["cases"].append({"visible_tokens":v,"service_expected_not_tested_here":c["service_expected"],
                "file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        report["status"]="PASS_CPU_REFERENCE_AND_OPERANDS" if a.arm=="cpu-reference" else "PASS_PHYSICAL_OPERATOR_ONLY"
        if a.arm!="cpu-reference": report["GPU"]="TESTED_ONLY_RECORDED_OPERATOR_INPUTS"
    except BaseException as e:
        report.update(status="FAIL",error=f"{type(e).__name__}: {e}")
        if a.arm!="cpu-reference": report["GPU"]="INCOMPLETE_DO_NOT_QUALIFY"
        raise
    finally:
        save(a.out/"result.json",report)
    print(report["status"],len(report["cases"]),"operator cases")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
