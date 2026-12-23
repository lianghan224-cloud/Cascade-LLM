"""Offline B1/teacher-forced D2 numerical panel for the original Generic arm only.
Outputs numerical, route and replay evidence; no runs are launched and no profile is promoted.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from .release_d2_evidence import case_check,demand,score
from .qualify_generic_decode import artifact,compare,digest,PROFILES

def _combine(parts):
    n=sum(p["rows"] for p in parts)
    demand(n>0,"empty phase")
    hit=sum(p["top1_hits"] for p in parts);k=sum(p["top5_hits"] for p in parts)
    kl=math.fsum(p["mean_kl_hf_to_cascade_nats"]*p["rows"] for p in parts)/n
    cosine=min(p["min_raw_cosine"] for p in parts)
    return dict(rows=n,top1_hits=hit,top1_rate=hit/n,top5_hits=k,top5_overlap=k/(5*n),
                mean_kl_hf_to_cascade_nats=kl,min_raw_cosine=cosine,max_abs=max(p["max_abs"] for p in parts),
                practical_pass=(100*hit>=99*n and 100*k>=98*5*n and kl<=.001 and cosine>=.995),
                strict_pass=all(p["strict_pass"] for p in parts),
                element_fails=sum(p["element_fails"] for p in parts),
                stable_top10_fails=sum(p["stable_top10_fails"] for p in parts),
                ordered_top10_fails=sum(p["ordered_top10_fails"] for p in parts))

def arm_identity(request,actual,reference,repeat,comparison):
    c=actual["case"]
    demand(actual["arm"]==repeat["arm"]=="generic" and reference["arm"]=="hf-cuda"
           and not any(m.get("synthetic_fixture") for m in (actual,reference,repeat)),
           "expected actual original Generic, separate repeat and official same-card HF")
    demand(c==reference["case"]==repeat["case"] and c["mode"]=="forced" and
           (c["prompt"],c["forced"])==(request["prompt_ids"],request["forced_ids"]),"foreign panel inputs")
    demand(comparison["same_input_trajectory"] and comparison["reference_gpu_environment_match"]
           and comparison["b1_bitwise"] is True and comparison["generic_raw_sha256"]==actual["raw_sha256"]
           and comparison["hf_raw_sha256"]==reference["raw_sha256"],"unverified producer/runtime/repeat evidence")
    pin={k:actual[k] for k in ("weights","source","numeric_env","requested","requested_prefill","torch",
                                "cuda_build","transformers","sm","executed_sources")}
    pin.update(model=c["model"],hf_source=reference["hf_source_sha256"],
               kernel= [comparison["decode_source_sha256"],comparison["decode_ptx_buffer_sha256"]])
    return pin

def evaluate(case,manifest,out,sm):
    rs=case_check(case)
    demand(case["panel"]=="primary" and set(manifest)=={r["id"] for r in rs},"incomplete or non-primary panel")
    parts={"prefill":[],"decode":[]};per={};baseline=None;seen=set()
    for idx,r in enumerate(rs):
        paths=manifest[r["id"]]
        demand(set(paths)=={"candidate","reference","repeat"},"wrong arms")
        paths={k:Path(v) for k,v in paths.items()}
        output=out/f"owner-{idx}";output.mkdir(exist_ok=False)
        compare(SimpleNamespace(**paths,target_sm=sm,output=output,native_control=None))
        cmp=json.loads((output/"comparison.json").read_text())
        a,x=artifact(paths["candidate"],{"generic"});b,y=artifact(paths["reference"],{"hf-cuda"})
        rep,z=artifact(paths["repeat"],{"generic"});del z
        pin=arm_identity(r,a,b,rep,cmp)
        ids=[m["run_id"] for m in (a,b,rep)]
        demand(len(set(ids))==3 and not seen.intersection(ids),"reused run");seen.update(ids)
        if baseline is None:baseline=pin
        demand(pin==baseline,"cannot pool different checkpoint/source/GPUs/ABIs")
        x,y=x["logits"],y["logits"];p=len(r["prompt_ids"]);f=len(r["forced_ids"])
        demand(x.shape==y.shape==(p+f,PROFILES[a["case"]["model"]][-1]),"missing rows/vocabulary")
        for phase,ar,br in (("prefill",x[:p],y[:p]),("decode",x[p:],y[p:])):
            parts[phase].append(score(zip(ar,br)))
        per[r["id"]]={"phase_scores":{k:v[-1] for k,v in parts.items()},"run_ids":ids,
                      "comparison_sha256":digest(output/"comparison.json"),"first_stage":cmp["first_observed_stage_difference"],
                      "first_stage_outside":cmp["first_observed_stage_outside"],"actual_status":cmp["status"]}
    phases={k:_combine(v) for k,v in parts.items()}
    demand((phases["prefill"]["rows"],phases["decode"]["rows"])==(128,256),"missing primary panel rows")
    return {"provider":"generic_cuda","scope":"B1 forced prefixes; reference Prefill + original Generic Decode. Not a service, free-running, or batch qualification.",
            "candidate_release":"NOT_QUALIFIED","phase_scores":phases,"owners":per,"identity":baseline,
            "all_owner_strict_controls_pass":all(v["actual_status"]=="SAMPLE_PASS" for v in per.values())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","grade"));p.add_argument("--case",required=True,type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--arms",type=Path);p.add_argument("--sm")
    a=p.parse_args();case=json.loads(a.case.read_text());rs=case_check(case)
    demand(case["panel"]=="primary","primary panel required");a.out.mkdir(parents=True,exist_ok=False)
    if a.action=="prepare":
        for i,r in enumerate(rs):
            (a.out/f"owner-{i}.json").write_text(json.dumps({"prompt":r["prompt_ids"],"forced":r["forced_ids"]})+"\n")
        (a.out/"owners.json").write_text(json.dumps([r["id"] for r in rs])+"\n");return 0
    demand(a.arms is not None and a.sm,"explicit raw arm manifest and target required")
    result=evaluate(case,json.loads(a.arms.read_text()),a.out,a.sm)
    result.update(case_sha256=digest(a.case),arm_manifest_sha256=digest(a.arms))
    (a.out/"report.json").write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return 0 if result["all_owner_strict_controls_pass"] and all(p["strict_pass"] and p["practical_pass"]
              for p in result["phase_scores"].values()) else 2
if __name__=="__main__":raise SystemExit(main())
