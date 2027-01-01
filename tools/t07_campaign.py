"""Foreground G5 orchestration and CPU replay. Only the site launcher can issue a live step."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
from types import SimpleNamespace

from .practical_bench import check_suite, checkout
from .practical_campaign import ROOT, digest, load, save
from .practical_device import active, require
from .practical_diagnostic import capture_panel, event
from .practical_diagnostic_plan import Window
from .practical_launch_diagnostic import work_time
from .t07_campaign_plan import GIB, SCHEMA, request, cuda_software
from .t07_campaign_review import (actions, args_for, certificate, command, directory, files, label,
                                  original, pair, prerequisites, progress, resume_record, review, summary)
from .t07_scenes import CASES
from .t07_selection import digest as fingerprint


def _step(binding,model,scene,action):
    return dict(session_id=binding["session_id"],plan_sha256=binding["g5"]["plan_sha256"],
                model=model,scene=scene,action=action)


def authorized(*,panel,formal,out,action):
    """A short-lived per-action grant, never infer permission from GPU visibility."""
    binding=active(os.environ)
    grant=binding.get("g5")
    require(isinstance(grant,dict) and binding["mode"]=="rental" and binding["sm"]=="sm89"
            and binding["name"]=="NVIDIA L40S" and binding["authorization"]["uuids"]==[binding["uuid"]],
            "missing G5 lease")
    stage=Path(grant["out"])
    folder=directory(stage)
    step=folder/"g5-live.json"
    model,scene=panel.parent.name,panel.name
    require(Path(os.environ["CASCADE_DEVICE_BINDING"])==folder/"binding.json" and stage.name==binding["session_id"]
            and (model,scene) in CASES and action in actions(scene)
            and dict(panel=panel,formal=formal,out=out)==args_for(stage,model,scene,action)
            and all(p.resolve()==p for p in (panel,formal,out))
            and not step.is_symlink() and digest(step)==os.environ.get("CASCADE_G5_AUTHORIZED")
            and load(step)==_step(binding,model,scene,action)
            and (os.environ.get("CASCADE_DIAGNOSTIC_EVIDENCE")=="1" if action=="formal"
                 else "CASCADE_DIAGNOSTIC_EVIDENCE" not in os.environ),
            "inactive, unbound or mixed G5 worker")
    Window(**binding["diagnostic"]["window"]).check()
    cfg=load(folder/"g5-site.json")
    spec=request(cfg,live=True)
    plan=load(folder/"g5-plan.json")
    cuda_software(plan["software"])
    header=load(stage/"prerequisites.json")
    require(grant["plan"]==str(folder/"g5-plan.json") and plan["schema"]==SCHEMA
            and plan["selected"]==spec==binding["authorization"]["g5"]
            and all(grant[k]==v for k,v in spec.items())
            and digest(folder/"g5-site.json")==binding["policy_sha256"]
            and digest(folder/"g5-plan.json")==grant["plan_sha256"]==header["plan_sha256"]
            and digest(folder/"binding.json")==header["binding_sha256"] and Path.cwd()==ROOT
            and checkout(ROOT)==plan["version"] and digest(Path(plan["wheel"]))==plan["wheel_sha256"]
            and not (stage/"summary.json").exists() and not (stage/"failure.json").exists(),
            "changed or closed G5 authorization")
    check_suite(stage/"suite",plan["suite_sha256"])
    frozen=plan["panels"][model+"/"+scene]
    require(all(digest(panel/name)==sha for name,sha in frozen["files"].items()),"G5 panel changed")
    if action!="formal":
        require(load(formal/"run.json")["allocation"]==binding and load(formal/"complete.json")["status"]=="PASS"
                and load(formal/"device-review.json")["numerical_and_quality_pass"] is True,
                "ordinary action requires same-session passed formal p128")
    return binding,plan


def capture(panel,formal,out):
    def guard():
        return authorized(panel=panel,formal=formal,out=out,action="formal")
    binding,plan=guard()
    stage=Path(binding["g5"]["out"])
    model,scene=panel.parent.name,panel.name
    args=SimpleNamespace(inputs=stage/"suite",wheel=Path(plan["wheel"]),sha256=plan["suite_sha256"])
    identity=load(stage/"prerequisites.json")["identity"]
    require(not formal.exists() and not formal.is_symlink(),"formal destination exists")
    capture_panel(model,scene,args=args,panel=panel,folder=formal,plan=plan,identity=identity,
                  binding=binding,guard=guard,formal=True)
    require(guard()[0]==binding,"lease changed after G5 capture")
    save(formal/"worker.json",dict(pid=os.getpid(),model=model,scene=scene,
         plan_sha256=binding["g5"]["plan_sha256"],session_id=stage.name))


def _seal(stage,index,row):
    final=certificate(stage,index)
    temp=final.with_suffix(".pending")
    with temp.open("x",encoding="utf8") as stream:
        json.dump(row,stream,indent=2,allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temp,final)
    temp.unlink()


def _reuse(stage,grant,identity,plan):
    prior=resume_record(stage,grant,identity,plan)
    if prior is None:
        return []
    rows=[]
    for i,row in enumerate(prior["completed"]):
        model,scene=CASES[i]
        origin=stage.parent/row["session_id"]
        require(directory(origin).is_dir() and origin!=stage and row["model"]==model and row["scene"]==scene
                and load(certificate(origin,i))==row and row["sha256"]==fingerprint(files(origin/model/scene)),
                "formal result changed after preflight replay")
        _seal(stage,i,row)
        rows.append(row)
    return rows


def _workers(supervise,config,source,parent,env,binding,folder,window,model,scene):
    from .l40s_rental import _drain,host_resources
    from .practical_launch import idle,sample
    stage=Path(binding["g5"]["out"])
    budget=load(folder/"host-budget.json")
    for action in actions(scene):
        window.check()
        observed=host_resources()
        require(observed["available"]>=budget["min_available"] and observed["cpu"]>=budget["min_cpu"]
                and (observed["memlock"] is None or observed["memlock"]>=budget["min_memlock"])
                and shutil.disk_usage(stage).free>22*GIB, "G5 host or disk allowance lost")
        step=folder/"g5-live.json"
        name=label(model,scene,action)
        save(step,_step(binding,model,scene,action))
        try:
            child=dict(env,CASCADE_G5_AUTHORIZED=digest(step))
            if action=="formal":
                child["CASCADE_DIAGNOSTIC_EVIDENCE"]="1"
            else:
                child.pop("CASCADE_DIAGNOSTIC_EVIDENCE",None)
            supervise(command(stage,model,scene,action),config,source,parent,child,binding,folder,name)
        finally:
            step.unlink(missing_ok=True)
        window.check()
        save(folder/(name+"-drain.json"),_drain(config,binding,sample,idle))


def run(supervise,config,source,parent,env,binding,folder,window):
    """Only the site launcher calls this while owning the dedicated device lock."""
    grant=binding["g5"]
    stage=Path(grant["out"])
    require(directory(stage)==folder and binding["diagnostic"]["window"]==asdict(window)
            and digest(source)==binding["policy_sha256"] and digest(folder/"g5-plan.json")==grant["plan_sha256"],
            "unbound G5 session")
    plan=load(folder/"g5-plan.json")
    rows=[]
    status="FAILED"
    identity={}
    current=None
    try:
        with work_time(window):
            header=prerequisites(stage,config,binding,plan,offline=False)
            identity=header["identity"]
            (stage/"verified").mkdir()
            save(stage/"prerequisites.json",header)
            rows=_reuse(stage,grant,identity,plan)
        for i,(model,scene) in enumerate(CASES):
            if i<len(rows):
                continue
            current=(model,scene)
            frozen=plan["panels"][model+"/"+scene]
            estimate=frozen["estimate_seconds"]+(600 if scene=="p128" else 0)
            left=window.check()
            if left<estimate:
                status="STOPPED_BUDGET"
                raise TimeoutError("G5 stopped before the next panel and cleanup reserve")
            with work_time(window):
                require(digest(source)==binding["policy_sha256"] and
                        digest(folder/"g5-plan.json")==grant["plan_sha256"] and
                        shutil.disk_usage(stage).free>frozen["evidence_bytes"]+22*GIB,
                        "plan, policy or space changed")
                event(stage/"progress.jsonl","START",model=model,scene=scene,index=i,remaining=left,
                      estimate_seconds=estimate)
                _workers(supervise,config,source,parent,env,binding,folder,window,model,scene)
                row=original(stage,model,scene,plan,binding,identity,replay=False)
                pair(stage,rows,row)
                window.check()
                _seal(stage,i,row)
                rows.append(row)
                event(stage/"progress.jsonl","VERIFIED",model=model,scene=scene,index=i,
                      receipt_sha256=digest(certificate(stage,i)))
        with work_time(window):
            require(checkout(ROOT)==plan["version"] and digest(source)==binding["policy_sha256"]
                    and digest(folder/"g5-plan.json")==grant["plan_sha256"], "final execution identity changed")
            check_suite(stage/"suite",plan["suite_sha256"])
            progress(stage,rows,"PASS")
            for row in rows:
                origin=stage.parent/row["session_id"]/row["model"]/row["scene"]
                require(fingerprint(files(origin))==row["sha256"], "a completed G5 capture changed before closure")
            result=summary(stage,plan,binding,identity,rows,"PASS")
        save(stage/"summary.json",result)
        print("G5 complete",stage,result["actual"],flush=True)
    except BaseException:
        if not (stage/"failure.json").exists():
            save(stage/"failure.json",dict(status=status,current=current,reason=traceback.format_exc()))
        if not (stage/"summary.json").exists():
            save(stage/"summary.json",summary(stage,plan,binding,identity,rows,status))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    sub=parser.add_subparsers(dest="action",required=True)
    live=sub.add_parser("capture",allow_abbrev=False)
    for key in ("panel","formal","out"):
        live.add_argument("--"+key,type=Path,required=True)
    for key in ("review","review-all"):
        sub.add_parser(key,allow_abbrev=False).add_argument("--root",type=Path,required=True)
    args=parser.parse_args(argv)
    if args.action=="capture":
        return capture(args.panel,args.formal,args.out)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.environ.get("NVIDIA_VISIBLE_DEVICES")=="void"
            and not args.root.is_symlink(),"review requires a GPU-masked CPU environment")
    for stage in ([args.root] if args.action=="review" else sorted(args.root.iterdir())):
        if not (stage/"prerequisites.json").is_file():
            inactive=load(stage/"summary.json") if (stage/"summary.json").is_file() else None
            require(args.action=="review-all" and not list((stage/"verified").glob("*.json")) and
                    (inactive is None or inactive["status"]=="FAILED" and not inactive["completed"]
                     and inactive["qualification"] is False), "no formal evidence or incomplete G5 header")
            print("No formal result",stage)
            continue
        result=review(stage,allow_partial=True)
        print(json.dumps({k:result[k] for k in ("session_id","status","qualification","expected",
                                              "actual","not_run","counts")},allow_nan=False),flush=True)


if __name__=="__main__":
    main()
