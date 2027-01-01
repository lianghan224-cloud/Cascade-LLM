"""Freeze the complete six-arm campaign in a masked CPU process before device selection."""
import argparse
from pathlib import Path
import os
import re
import subprocess
import sys

from .practical_bench import checkout
from .practical_campaign import ROOT, digest, load, save
from .practical_device import RUNTIME_ENV, require
from .practical_diagnostic_plan import G2, check_panel, native_bound, rank_plan
from .t07_scenes import CASES, MODELS, ROLES, prepare as prepare_suite, verify_text
from .t07_selection import ARMS, FUSIONS, POLICY, digest as fingerprint, selection

SCHEMA = "cascade.t07.g5.plan.v1"
GIB = 1 << 30
# Admission estimates, not predictions of card time. Never override the cleanup timer.
ESTIMATES = dict(mixed1025=480, late=720, wide5=360, wide7=480, reorder7=480, blind=300)


def request(config, *, live):
    spec = config.get("g5")
    require(config.get("matrix")=="g5" and config.get("mode")=="rental" and
            config.get("sm")=="sm89" and config.get("gpu_name")=="NVIDIA L40S"
            and config.get("compute_compare") is True and config.get("run_large") is False
            and config.get("run_large_plus", False) is False and type(spec) is dict
            and set(spec)=={"arm","fusions","prefetch_depth","resident_prefix_layers","seconds"},
            "G5 requires isolated dual 8B controls on a dedicated L40S")
    names = spec["fusions"]
    require(type(spec["arm"]) is str and spec["arm"] in ARMS and type(names) is list
            and names==[n for n in FUSIONS if n in names] and (not names or spec["arm"]=="D")
            and config.get("fusion")==("+".join(names) if names else None)
            and all(type(spec[k]) is int for k in ("seconds","prefetch_depth","resident_prefix_layers"))
            and spec["seconds"]>600 and spec["prefetch_depth"]==2 and spec["resident_prefix_layers"]==0,
            "G5 requires one approved frozen combination")
    if live:
        require(config["authorization"].get("target")=="l40s"
                and fingerprint(config["authorization"].get("g5"))==fingerprint(spec),
                "missing explicit G5 permit or different time/selection")
    return spec


def _estimate(scene):
    from .practical_diagnostic import ESTIMATES as legacy
    return ESTIMATES[scene] if scene in ESTIMATES else legacy[scene]


def _capacity(case, cfg, geometry, selected):
    """Allow for observed rows, retained pre-append BF16 and full-row diagnostic projections."""
    from layer_streaming.kv.rope_kv_source import rope_kv_workspace
    h, kv, d = geometry
    layers, vocab, inner = (cfg[k] for k in ("num_hidden_layers","vocab_size","intermediate_size"))
    rows = sum(len(r["prompt_ids"])+len(r["forced_ids"]) for r in case["requests"])
    history = rows * 4 * layers * kv * d
    total = case["limits"]["max_batch_tokens"]
    extra = dict(qkv=2*total*(h+2*kv)*d, gate_up=4*total*inner, residual_rms=4*total*h*d,
                 silu_mul=2*total*inner, rope_kv=rope_kv_workspace(total,h,kv,d,mirror=True)["total_bytes"],
                 final_head=2*total*(h*d+vocab))
    return dict(requests=len(case["requests"]), full_rows=rows, history_bytes=history,
                gpu_extra_bytes=max(GIB, 2*history)+(5*sum(extra[k] for k in selected)+3)//4,
                evidence_bytes=8*4*vocab*rows+GIB)


def _panel(suite, model, scene, spec):
    from .t06_gemm_proof import plan_for_case, plan_receipt
    from .qualify_release_d2 import check_entry
    from layer_streaming.entry_manifest import load_manifest
    panel = suite/model/scene
    case, entry, cfg = check_panel(panel,model,scene,"sm89")
    checkpoint = Path(entry["checkpoint"])
    require(selection(entry)==(*ARMS[spec["arm"]],tuple(spec["fusions"]),2), "mixed G5 entry")
    if scene=="blind":
        from .practical_long_inputs import local_tokenizer
        tokenizer, _ = local_tokenizer(checkpoint)
        verify_text(model,tokenizer)
    if scene=="p128":
        manifest = load_manifest(panel/"entry.json")
        check_entry(manifest, case, checkpoint, "sm89", entry["native"]["workspace_mib"],
                    entry["limits"]["gpu_weight_budget_mib"])
    provider = native_bound(case,entry,cfg)
    service = rank_plan(entry,checkpoint,provider)
    budget = service["ranks"][0]["streaming_budget"]
    proofs = {}
    for role in ROLES:
        proof = plan_for_case(entry,case,role=role,budget=budget)
        proofs[role] = dict(sha256=fingerprint(plan_receipt(proof)),steps=len(proof.steps),
                            projected_rows=sum(sum(step.outputs) for step in proof.steps))
    result = dict(model=model, scene=scene, service=service, provider=provider, gemm=proofs,
                  checkpoint=str(checkpoint), estimate_seconds=_estimate(scene),
                  files={k:digest(panel/k) for k in ("entry.json","case.json","contract.json")},
                  **_capacity(case,cfg,provider["geometry"],spec["fusions"]))
    if scene=="p128":
        alt = dict(entry, limits=dict(entry["limits"], prefetch_depth=0))
        receipt = rank_plan(alt,checkpoint,provider)
        pair = plan_for_case(alt,case,role="free-ordinary",budget=receipt["ranks"][0]["streaming_budget"])
        require(receipt["prefetch_depth"]==0 and service["prefetch_depth"]==2
                and receipt["scheduler"]==service["scheduler"] and receipt["kv"]==service["kv"]
                and len(pair.steps)==proofs["free-ordinary"]["steps"], "unmatched prefetch comparison")
        result["prefetch_zero"] = dict(service=receipt, gemm_sha256=fingerprint(plan_receipt(pair)))
    return result


def cuda_software(record):
    """The original masked preflight and the supervised G2 worker must agree exactly."""
    require(not record.get("cpu_plan_only") and record["torch"]=="2.4.1+cu121" and record["cuda"]=="12.1"
            and record["packages"]["torch"] in ("2.4.1","2.4.1+cu121")
            and record["packages"]["transformers"]=="4.51.3" and record["python"]
            and set(record["libraries"])=={"nvrtc","cupti"}
            and all(re.fullmatch(r"12\.1(?:\.\d+)*",item["version"]) and item["source"]
                    and re.fullmatch("[0-9a-f]{64}",item["sha256"]) and Path(item["path"]).is_absolute()
                    for item in record["libraries"].values()),"G5 requires the original CUDA 12.1 stack")
    return record


def software(*,live):
    from .practical_diagnostic import check_software
    if not live:
        import torch
        from importlib.metadata import version
        if torch.version.cuda is None:
            packages=dict(torch=version("torch"),transformers=version("transformers"))
            require(str(torch.__version__) in ("2.4.1","2.4.1+cpu") and
                    packages["transformers"]=="4.51.3","unrecognized CPU-only rehearsal stack")
            return dict(cpu_plan_only=True,packages=packages,libraries={},torch=str(torch.__version__),
                        cuda=None,python=sys.version)
    return cuda_software(check_software())


def build(config, paths, base, suite, *, live=False, verify=False, recorded=None):
    spec = request(config,live=live)
    require(verify==(recorded is not None) and not (live and verify),"invalid G5 replay context")
    stack=cuda_software(recorded) if verify else software(live=live)
    diag = load(base)
    require(diag["cases"]==[list(k) for k in G2] and diag["qualification"] is False
            and diag["d1"]==list(MODELS) and set(diag["comparison"])==set(MODELS)
            and diag["version"]==config["version"]==checkout(ROOT)
            and config["suite_sha256"]==diag["suite_sha256"]
            and diag["wheel"]["sha256"]==config["wheel_sha256"]==digest(paths["wheel"])
            and ("r6" in diag)==bool(spec["fusions"]) and fingerprint(diag["precision"])==POLICY,
            "incomplete or changed prerequisite plan")
    suite_sha=prepare_suite(paths["inputs"],config["suite_sha256"],suite,spec["arm"],spec["fusions"],
                            verify=verify)
    panels = {m+"/"+s:_panel(suite,m,s,spec) for m,s in CASES}
    require(checkout(ROOT)==diag["version"] and digest(suite/"inputs.json")==suite_sha,
            "checkout or input changed during preflight")
    return dict(schema=SCHEMA, scope="G5_PLAN_ONLY", qualification=False, selected=spec,
                version=diag["version"], wheel=str(paths["wheel"]), wheel_sha256=config["wheel_sha256"],
                base_suite=str(paths["inputs"]), parent_sha256=config["suite_sha256"],
                suite_sha256=suite_sha, diagnostic_plan_sha256=digest(base), models=diag["models"],
                precision=diag["precision"], software=stack, panels=panels,
                order=[list(k) for k in CASES], roles=list(ROLES),
                denominator=dict(cases=len(CASES), requests=sum(p["requests"] for p in panels.values()),
                                 formal_roles=len(CASES)*len(ROLES),hf=len(CASES),
                                 service_panels=len(MODELS),performance_panels=len(MODELS)))


def allowances(config,plan):
    spec=request(config,live=False)
    require(plan["schema"]==SCHEMA and plan["qualification"] is False and plan["selected"]==spec
            and plan["order"]==[list(k) for k in CASES] and plan["roles"]==list(ROLES)
            and set(plan["panels"])=={m+"/"+s for m,s in CASES}, "incomplete formal G5 plan")
    ranks, disk = [], 0
    for model,scene in CASES:
        p=plan["panels"][model+"/"+scene]
        require(set(p["gemm"])==set(ROLES) and p["estimate_seconds"]==_estimate(scene)
                and p["model"]==model and p["scene"]==scene and p["evidence_bytes"]>=GIB
                and p["gpu_extra_bytes"]>=GIB and ("prefetch_zero" in p)==(scene=="p128"),
                "unreserved G5 panel")
        disk+=p["evidence_bytes"]
        for data in ([p,p["prefetch_zero"]] if scene=="p128" else [p]):
            rank=data["service"]["ranks"][0]["streaming_budget"]
            ranks.append(dict(rank,gpu_total_bytes=rank["gpu_total_bytes"]+p["gpu_extra_bytes"]))
    return ranks,disk


def masked(env):
    cpu=dict(env,**RUNTIME_ENV,CUDA_VISIBLE_DEVICES="-1",NVIDIA_VISIBLE_DEVICES="void")
    for name in ("CASCADE_DEVICE_BINDING","CASCADE_DEVICE_SHA256","CASCADE_DIAGNOSTIC_EVIDENCE",
                 "CASCADE_GPU_AUTHORIZED","ALLOCATED_GPU_UUID","CASCADE_G5_AUTHORIZED"):
        cpu.pop(name,None)
    return cpu


def prepare(config,source,paths,folder,setup,parent,window,resume):
    """Run before the first site device sample. A plan never creates a live binding."""
    spec = request(config,live=window is not None)
    plan = folder/"g5-plan.json"
    root = paths["out"]/"04_g5"/folder.name
    require(not root.exists() and not root.is_symlink() and not (root.parent.is_symlink()),
            "new formal session required")
    argv = [sys.executable,"-B","-m","tools.t07_campaign_plan","--config",source,"--folder",folder]
    if window is not None:
        argv.append("--live-contract")
    if resume is not None:
        require(not resume.is_symlink() and resume.resolve(strict=True).parent==root.parent.resolve(),
                "resume must identify an existing G5 session in this installation")
        argv+=["--resume",resume.resolve(strict=True)]
    with (folder/"g5-preflight.log").open("xb") as stream:
        subprocess.run(argv,env=masked(parent),stdout=stream,stderr=subprocess.STDOUT,check=True,
                       timeout=window.check() if window else None)
    frozen=load(plan)
    require(frozen["diagnostic_plan_sha256"]==setup["plan_sha256"] and frozen["selected"]==spec
            and frozen["version"]==config["version"] and frozen["wheel_sha256"]==config["wheel_sha256"]
            and frozen["suite_sha256"]==digest(root/"suite"/"inputs.json"), "G5 identity drift")
    allowances(config,frozen)
    previous = folder/"resume.json"
    if window:
        cuda_software(frozen["software"])
        from .practical_diagnostic import ESTIMATES as baseline
        # Both D1 runs and the complete small controls precede the first risky group.
        required=2*baseline["d1"]+sum(baseline[s] for _,s in G2)+840+(840 if spec["fusions"] else 0)
        completed=len(load(previous)["completed"]) if resume else 0
        require(completed<len(CASES) and window.check()>=required+_estimate(CASES[completed][1]),
                "insufficient time for mandatory controls and first remaining formal panel")
    print("G5 plan",plan,"selection",spec,"denominator",frozen["denominator"],"out",root,flush=True)
    return dict(**spec,plan=str(plan),plan_sha256=digest(plan),out=str(root),
                resume_sha256=digest(previous) if resume else None)


def main(argv=None):
    from .practical_launch import paths_for
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--live-contract",action="store_true",help="strict CUDA inventory, still CPU-masked")
    args=parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("NVIDIA_VISIBLE_DEVICES")=="void"
            and "CASCADE_DEVICE_BINDING" not in os.environ,
            "G5 preflight requires a masked CPU process")
    config=load(args.config)
    paths=paths_for(config,args.config.parent)
    stage=paths["out"]/"04_g5"/args.folder.name
    require(args.folder.parent==paths["out"]/"00_environment" and not stage.exists(), "invalid G5 destination")
    plan=build(config,paths,args.folder/"diagnostic-plan.json",stage/"suite",live=args.live_contract)
    allowances(config,plan)
    with (args.folder/"g5-site.json").open("xb") as out:
        out.write(args.config.read_bytes())
    save(args.folder/"g5-plan.json",plan)
    if args.resume is not None:
        from .t07_campaign import review
        prior=review(args.resume,allow_partial=True)
        require(prior["plan_sha256"]==digest(args.folder/"g5-plan.json") and prior["completed"]
                and len(prior["completed"])<len(CASES), "no reusable prefix or frozen plan differs")
        save(args.folder/"resume.json",prior)


if __name__=="__main__":
    main()
