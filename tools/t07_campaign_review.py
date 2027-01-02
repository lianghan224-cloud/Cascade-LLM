"""Offline review of a sealed G5 prefix. No scheduler, driver, network, or launch queries."""
from pathlib import Path
import json
import re

from .practical_bench import check_binding, check_card, checkout
from .practical_campaign import GROUPS, ROOT, digest, load
from .practical_device import require
from .practical_diagnostic_plan import G2, rank_receipt
from .t07_campaign_plan import SCHEMA, build, request, cuda_software
from .t07_scenes import CASES, MODELS, ROLES
from .t07_selection import digest as fingerprint

REPORT = "cascade.t07.g5.results.v1"
SCOPE = "G5_DUAL_8B_SINGLE_COMBINATION"
PAIR = {"whole":"p128", "reorder7":"wide7"}


def directory(stage):
    require(stage.is_absolute() and stage.resolve()==stage and stage.parent.name=="04_g5" and
            re.fullmatch("[0-9a-f]{32}",stage.name) and not stage.is_symlink(),
            "invalid G5 session path")
    return stage.parents[1]/"00_environment"/stage.name


def files(root):
    require(root.is_dir() and not root.is_symlink(),"missing or linked formal capture")
    result={}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink() and (p.is_dir() or p.is_file()), "unsupported G5 member")
        if p.is_file():
            require(p.name!="failure.json" and ".partial" not in p.name,"failed or partial G5 member")
            result[p.relative_to(root).as_posix()]=digest(p)
    return result


def check_launch(folder, label, binding):
    row=load(folder/(label+"-launch.json"))
    auth=binding["authorization"]
    end=binding["diagnostic"]["window"]["end"]-binding["diagnostic"]["reserve_seconds"]
    require(row["session_id"]==binding["session_id"] and row["label"]==label and row["completed"] is True
            and type(row["pid"]) is int and row["pid"]>0 and row["exit_code"]==0
            and auth["starts_at"]<=binding["issued_at"]<=row["start"]<row["end"]<=end<=auth["expires_at"]
            and digest(folder/(label+".log"))==row["log_sha256"], "unverified or expired worker exit")
    return row


def check_drain(folder,name,binding,launch):
    from .practical_launch import idle
    row=load(folder/(name+"-drain.json"))
    end=binding["diagnostic"]["window"]["end"]-binding["diagnostic"]["reserve_seconds"]
    require(launch["end"]<=row["at"]<=end and all(row["device"][k]==binding[k]
            for k in ("uuid","name","minor","pci")) and
            idle(binding,binding["limits"],row["device"],row["reading"]),
            "missing same-device context drain before cleanup reserve")
    return row["at"]


def prerequisites(stage, config, binding, plan, *, offline):
    """Check the same G0/G1, D1 pair, G2 and direct HF controls for this exact session."""
    from . import l40s_rental as rental
    from .practical_diagnostic import check_d1_log
    from .practical_bench import timing_input
    folder=directory(stage)
    grant=binding["g5"]
    base=binding["diagnostic"]
    spec=request(config,live=True)
    check_binding(binding,binding["uuid"])
    require(grant["out"]==str(stage) and binding["session_id"]==stage.name
            and binding["schema"]=="cascade.native.device.v1" and binding["mode"]=="rental"
            and binding["name"]=="NVIDIA L40S" and binding["sm"]=="sm89" and
            binding["authorization"]["uuids"]==[binding["uuid"]] and
            binding["authorization"]=={k:v for k,v in config["authorization"].items() if k!="evidence"}
            and digest(folder/"g5-site.json")==binding["policy_sha256"] and
            Path(grant["plan"])==folder/"g5-plan.json" and grant["plan_sha256"]==digest(folder/"g5-plan.json")
            and plan["schema"]==SCHEMA and all(grant[k]==v for k,v in spec.items()) and plan["selected"]==spec
            and base["matrix"]=="g2" and base["run_large"] is False and base["compute_compare"] is True
            and base["factorial"] is True and base.get("fusion")==config.get("fusion")
            and base["seconds"]==spec["seconds"] and base["reserve_seconds"]==base["window"]["reserve"]>=600
            and base["window"]["end"]<=base["window"]["started_at"]+spec["seconds"]
            and Path(base["plan"])==folder/"diagnostic-plan.json"
            and base["plan_sha256"]==plan["diagnostic_plan_sha256"]==digest(folder/"diagnostic-plan.json")
            and plan["version"]==checkout(ROOT) and digest(Path(plan["wheel"]))==plan["wheel_sha256"],
            "invalid or cross-session G5 binding")
    diag=load(folder/"diagnostic-plan.json")
    require(diag["cases"]==[list(k) for k in G2] and diag["d1"]==list(MODELS),"wrong baseline matrix")
    rental.check_g2(folder,binding)
    diagnostic=Path(load(folder/"diagnostic-completed.json")["stage"])
    require(diagnostic==Path(base["out"])/plan["version"][0]/binding["uuid"]/stage.name
            and diagnostic.is_relative_to(stage.parents[1])
            and load(diagnostic/"software.json")==cuda_software(plan["software"]),
            "missing matching baseline execution")
    labels=["device","diagnostic"]+(["compute-base"] if spec["fusions"] else [])+["compute"]
    snapshots={}
    last=binding["issued_at"]
    for label in labels:
        launch=check_launch(folder,label,binding)
        require(launch["start"]>=last, "overlap between prerequisite processes")
        last=check_drain(folder,label,binding,launch)
        if label=="diagnostic":
            snapshots[label]=digest(diagnostic/"summary.json")
            continue
        snapshots[label]=digest(folder/label/"result.json")
        require(load(folder/(label+"-verified.json"))==dict(sha256=snapshots[label], qualification=False,
                session_id=stage.name,uuid=binding["uuid"]), "unverified mandatory control")
        if offline:
            rental.check_artifacts(folder,label,binding,config)
    host=load(folder/"host-budget.json")
    require(host==rental.budget(config,diag,host["observed"],host["disk_free"],g5=plan),
            "invalid G5 resource admission")
    if offline:
        for m in MODELS:
            d1=diagnostic/m/"d1"
            proof=check_d1_log(d1/"diagnostic.jsonl",binding=binding,version=plan["version"],
                               panel=diag["panels"][m+"/dynamic"],
                               spec=timing_input(Path(plan["base_suite"])/m,"dynamic"))
            require(load(d1/"evidence.json")==proof,"changed D1 drain or route")
    identity=load(diagnostic/"environment.json")
    require(identity["version"]==plan["version"] and identity["wheel"]==plan["wheel_sha256"]
            and all(identity[k]==plan["software"][k] for k in ("torch","cuda","python"))
            and identity["packages"]["transformers"]==plan["software"]["packages"]["transformers"]
            and identity["suite"]==plan["parent_sha256"] and identity["models"]==plan["models"]
            and identity["guard"]==digest(ROOT/"tools/practical_device.py")
            and all(identity[k]==binding[k] for k in
                    ("uuid","minor","pci","visible","sm","mode","node","policy_sha256","limits")),
            "different card, source, model or runtime")
    check_card(binding,identity["card"])
    identity=dict(identity,suite=plan["suite_sha256"])
    inputs=load(folder/"inputs.json")
    prior=resume_record(stage,grant,identity,plan)
    require(inputs["phase"]=="g5" and inputs["config_sha256"]==binding["policy_sha256"]
            and inputs["version"]==plan["version"] and inputs["wheel_sha256"]==plan["wheel_sha256"]
            and inputs["suite_sha256"]==plan["parent_sha256"] and Path(inputs["interpreter"]).is_absolute()
            and inputs["resume"]==(str(stage.parent/prior["session_id"]) if prior else None)
            and all(load(folder/(name+"-launch.json"))["argv"][0]==inputs["interpreter"] for name in labels),
            "changed G5 launch inputs or resume request")
    return dict(identity=identity, controls=snapshots, request_sha256=digest(folder/"inputs.json"),
                plan_sha256=grant["plan_sha256"], host_budget_sha256=digest(folder/"host-budget.json"),
                binding_sha256=digest(folder/"binding.json"))


def args_for(stage,model,scene,action):
    run=stage/model/scene
    return dict(panel=stage/"suite"/model/scene,formal=run/"formal",out=run/action)


def command(stage,model,scene,action,*,interpreter=None):
    import sys
    paths=args_for(stage,model,scene,action)
    module="tools.t07_campaign" if action=="formal" else "tools.t07_"+action
    return [sys.executable if interpreter is None else interpreter,"-B","-m",module,
            *(["capture"] if action=="formal" else []),
            *[str(v) for k,p in paths.items() for v in ("--"+k,p)]]


def _expected_commands(formal,panel,plan,interpreter):
    """Reconstruct exact arguments using the recorded controller and frozen input paths."""
    entry=load(panel/"entry.json")
    case,manifest=panel/"case.json",panel/"entry.json"
    commands=dict(smoke=["-c","from tools.practical_device import smoke; smoke()"],
        hf=["-m","tools.qualify_release_d2","hf","--case",case,"--checkpoint",entry["checkpoint"],
            "--entry-manifest",manifest,"--manifest",panel.parents[1]/"weights.sha256",
            "--wheel",plan["wheel"],"--sm",entry["native"]["sm"],
            "--workspace-mib",entry["native"]["workspace_mib"],
            "--gpu-weight-mib",entry["limits"]["gpu_weight_budget_mib"],"--output",formal/"hf"])
    for name,roles in GROUPS.items():
        commands[name]=["-m","tools.native_sdpa_capture","--case",case,"--entry",manifest,
                        "--out",formal/name,"--roles",*roles]
    commands["score"]=["-m","tools.practical_score","--hf",formal/"hf","--contract",panel/"contract.json",
                       "--captures",*[formal/k for k in GROUPS],"--out",formal/"score"]
    return {name:[interpreter,"-B",*map(str,args)] for name,args in commands.items()}


def _commands(formal, panel, plan, binding,interpreter):
    rows=[json.loads(line) for line in (formal/"commands.jsonl").read_bytes().splitlines()]
    complete=load(formal/"complete.json")
    actors=complete["actors"]
    expected=_expected_commands(formal,panel,plan,interpreter)
    last,finish=load(formal/"run.json")["created_ns"],complete["finished_ns"]
    require(len(rows)==len(expected)*2 and set(actors)==set(expected)
            and type(last) is type(finish) is int and 0<last<finish,"worker ledger is incomplete")
    for i,(name,argv) in enumerate(expected.items()):
        start,end=rows[2*i:2*i+2]
        require(start["event"]=="START" and end["event"]=="EXIT" and start["stage"]==end["stage"]==name
                and start["pid"]==end["pid"]==actors[name] and end["accepted"] is True and end["rc"]==0
                and start.get("argv")==argv and type(start["at_ns"]) is type(end["at_ns"]) is int
                and last<=start["at_ns"]<end["at_ns"]<=finish
                and digest(formal/(name+".log"))==end["log_sha256"], "unverified G5 actor")
        last=end["at_ns"]
        if name in ("hf",*GROUPS):
            rec=load(formal/(name+"-device-review.json"))
            obs=load(formal/name/("receipt.json" if name=="hf" else "observed.json"))
            require(rec["stage"]==name and rec["pid"]==actors[name] and rec["passed"] is True
                    and obs["pid"]==actors[name] and type(obs["started_ns"]) is type(obs["ended_ns"]) is int
                    and start["at_ns"]<=obs["started_ns"]<obs["ended_ns"]<=end["at_ns"]
                    and rec["session_id"]==binding["session_id"] and rec["commit"]==plan["version"]
                    and rec["entry_sha256"]==digest(panel/"entry.json")
                    and rec["case_sha256"]==digest(panel/"case.json"),
                    "changed per-process evidence")
    expected=plan["panels"][panel.parent.name+"/"+panel.name]
    require(rank_receipt(load(formal/"hf"/"plan.json"),checkpoint=expected["checkpoint"],
                         provider=expected["provider"])==expected["service"], "changed formal service budget")


def original(stage, model, scene, plan, binding, identity, *, replay):
    from .practical_diagnostic import validate_case
    from .t07_scene_evidence import validate
    folder=directory(stage)
    paths=args_for(stage,model,scene,"formal")
    panel,formal=paths["panel"],paths["formal"]
    if replay:
        from .practical_score import replay_case
        report=replay_case(formal,contract=panel/"contract.json")
        validate_case(formal,panel=panel,identity=identity,binding=binding,model=model,scene=scene,verify=True)
    else:
        report=load(formal/"score"/"report.json")
    interpreter=load(folder/"inputs.json")["interpreter"]
    _commands(formal,panel,plan,binding,interpreter)
    result=load(formal/"device-review.json")
    require(load(formal/"run.json")["allocation"]==binding and result["passed"] is True
            and result["session_id"]==stage.name and result["status"]=="PASS"
            and result["numerical_and_quality_pass"] is True and report["practical"] is True
            and report["case_id"]==scene and set(report["by_role"])==set(ROLES),
            "incomplete or failed G5 case")
    physical=validate(formal,panel,result,plan["panels"][model+"/"+scene]["gemm"])
    checks={}
    last=load(folder/"compute-drain.json")["at"]
    for action in actions(scene):
        name=label(model,scene,action)
        launch=check_launch(folder,name,binding)
        require(launch["argv"]==command(stage,model,scene,action,interpreter=interpreter) and last<=launch["start"],
                "wrong worker command or ordering")
        last=check_drain(folder,name,binding,launch)
        if action=="formal":
            start_ns=load(formal/"run.json")["created_ns"]
            end_ns=load(formal/"complete.json")["finished_ns"]
            require(load(formal/"worker.json")==dict(pid=launch["pid"],model=model,scene=scene,
                    plan_sha256=binding["g5"]["plan_sha256"],session_id=stage.name),
                    "formal worker PID changed")
        else:
            if action=="perf":
                from .t07_perf import verify_saved
            else:
                from .t07_service import verify_saved
            out=stage/model/scene/action
            record=load(out/"record.json")
            start_ns,end_ns=record["started_ns"],record["ended_ns"]
            saved=verify_saved(panel,out,formal,binding)
            require(fingerprint(saved)==fingerprint(load(out/"result.json")) and saved["pid"]==launch["pid"],
                    "unbound ordinary service or performance launch")
            checks[action]=saved
        require(type(start_ns) is type(end_ns) is int
                and launch["start"]<=start_ns/1e9<end_ns/1e9<=launch["end"],
                "worker observations outside the monitored launch")
    return dict(model=model,scene=scene,session_id=stage.name,plan_sha256=binding["g5"]["plan_sha256"],
                requests=len(load(panel/"case.json")["requests"]),sha256=fingerprint(files(formal.parent)),
                by_role={k:{phase:v["rows"] for phase,v in item.items()} for k,item in report["by_role"].items()},
                physical=physical,ordinary=checks)


def actions(scene):
    return ("formal","service","perf") if scene=="p128" else ("formal",)


def label(model,scene,action):
    return "g5-"+model+"-"+scene+"-"+action


def certificate(stage,index):
    return stage/"verified"/("%03d.json"%index)


def pair(stage, rows, item):
    """Both permutations and the whole/chunk control need independent HF payloads."""
    from .t07_scene_evidence import compare
    model,scene=item["model"],item["scene"]
    if scene in PAIR:
        def resolve(row):
            return stage.parent/row["session_id"]/model/row["scene"]/"formal"
        peer,=[r for r in rows if r["model"]==model and r["scene"]==PAIR[scene]]
        left,right=resolve(peer),resolve(item)
        item["paired"]=compare(right,left) if scene=="whole" else compare(left,right)
    return item


def summary(stage,plan,binding,identity,rows,status):
    require(plan["order"]==[list(k) for k in CASES] and plan["roles"]==list(ROLES)
            and [(r["model"],r["scene"]) for r in rows]==list(CASES[:len(rows)])
            and all(r["plan_sha256"]==binding["g5"]["plan_sha256"] and set(r["by_role"])==set(ROLES)
                    and r["requests"]==plan["panels"][r["model"]+"/"+r["scene"]]["requests"]
                    and all(set(v)=={"prefill","decode"} and all(type(n) is int and n>0 for n in v.values())
                            for v in r["by_role"].values()) and set(r["physical"])==set(ROLES)
                    and set(r["ordinary"])==set(actions(r["scene"])[1:])
                    and ("paired" in r)==(r["scene"] in PAIR) for r in rows),
            "incomplete or reordered G5 ledger")
    actual=dict(cases=len(rows),requests=sum(r["requests"] for r in rows),formal_roles=len(ROLES)*len(rows),
                hf=len(rows),service_panels=sum("service" in r["ordinary"] for r in rows),
                performance_panels=sum("perf" in r["ordinary"] for r in rows))
    expected=plan["denominator"]
    require(status in ("PASS","FAILED","STOPPED_BUDGET","INTERRUPTED") and
            (status!="PASS" or (len(rows)==len(CASES) and actual==expected)),"G5 denominator mismatch")
    return dict(schema=REPORT,scope=SCOPE,status=status,qualification=status=="PASS",
                production_admitted=False,session_id=stage.name,uuid=binding["uuid"],selected=plan["selected"],
                plan_sha256=binding["g5"]["plan_sha256"],identity_sha256=fingerprint(identity),
                expected=expected,actual=actual,completed=rows,not_run=plan["order"][len(rows):],
                counts={role:{phase:sum(row["by_role"][role][phase] for row in rows)
                              for phase in ("prefill","decode")} for role in ROLES})


def _header(stage):
    from .practical_launch import paths_for
    folder=directory(stage)
    require(not (folder/"binding.live").exists() and not (folder/"g5-live.json").exists(),
            "cannot review a running session")
    binding=load(folder/"binding.json")
    config=load(folder/"g5-site.json")
    plan=load(folder/"g5-plan.json")
    header=prerequisites(stage,config,binding,plan,offline=True)
    require(header==load(stage/"prerequisites.json") and
            fingerprint(build(config,paths_for(config,folder),folder/"diagnostic-plan.json",
                              stage/"suite",verify=True,recorded=plan["software"]))==fingerprint(plan),
            "G5 plan or provenance changed")
    return binding,plan,header["identity"]


def progress(stage,rows,status):
    """A resumed prefix has no new launches. Every remaining receipt follows its own drain."""
    journal=stage/"progress.jsonl"
    events=[json.loads(x) for x in journal.read_bytes().splitlines()] if journal.is_file() else []
    cursor=0
    last=0
    folder=directory(stage)
    for index,row in enumerate(rows):
        if row["session_id"]!=stage.name:
            require(cursor==0, "prior results must form an uninterrupted prefix")
            continue
        model,scene=row["model"],row["scene"]
        require(cursor+2<=len(events),"missing G5 launch progress")
        start,end=events[cursor:cursor+2]
        first=load(folder/(label(model,scene,"formal")+"-launch.json"))
        final=load(folder/(label(model,scene,actions(scene)[-1])+"-drain.json"))
        require(start["event"]=="START" and end["event"]=="VERIFIED"
                and all((r["index"],r["model"],r["scene"])==(index,model,scene) for r in (start,end))
                and last<=start["at_ns"]/1e9<=first["start"]<final["at"]<=end["at_ns"]/1e9
                and end["receipt_sha256"]==digest(certificate(stage,index)),
                "inconsistent G5 progress or out-of-order launch")
        last=end["at_ns"]/1e9
        cursor+=2
    tail=events[cursor:]
    require(not tail or status!="PASS" and len(tail)==1 and len(rows)<len(CASES)
            and tail[0]["event"]=="START" and tail[0]["index"]==len(rows)
            and (tail[0]["model"],tail[0]["scene"])==CASES[len(rows)],
            "unexpected work after a failed or complete G5")


def resume_record(stage,grant,identity,plan):
    """A lease may name exactly one prior prefix, sealed by the preflight."""
    path=directory(stage)/"resume.json"
    sha=grant["resume_sha256"]
    if sha is None:
        require(not path.exists() and not path.is_symlink(),"undeclared G5 resume")
        return None
    require(type(sha) is str and re.fullmatch("[0-9a-f]{64}",sha) and path.is_file()
            and not path.is_symlink() and digest(path)==sha,"missing or altered G5 resume declaration")
    prior=load(path)
    require(prior["schema"]==REPORT and prior["scope"]==SCOPE
            and prior["status"] in ("FAILED","STOPPED_BUDGET","INTERRUPTED")
            and prior["qualification"] is False and prior["production_admitted"] is False
            and re.fullmatch("[0-9a-f]{32}",prior["session_id"]) and prior["session_id"]!=stage.name
            and prior["identity_sha256"]==fingerprint(identity)
            and prior["plan_sha256"]==grant["plan_sha256"] and prior["selected"]==plan["selected"]
            and type(prior["completed"]) is list and 0<len(prior["completed"])<len(CASES),
            "resume requires matching identity and a nonempty, incomplete G5 prefix")
    return prior


def _replay_session(stage,binding,plan,identity,prior,*,allow_partial):
    rows=[] if prior is None else list(prior["completed"])
    if prior is not None:
        source=stage.parent/prior["session_id"]
        for index,row in enumerate(rows):
            path=certificate(stage,index)
            require(path.is_file() and not path.is_symlink()
                    and digest(path)==digest(certificate(source,index)) and load(path)==row,
                    "missing or changed declared G5 prefix")
    for index in range(len(rows),len(CASES)):
        model,scene=CASES[index]
        path=certificate(stage,index)
        if not path.is_file():
            break
        require(not path.is_symlink(), "linked G5 receipt")
        stored=load(path)
        require(stored["session_id"]==stage.name,"undeclared G5 result from a different session")
        result=original(stage,model,scene,plan,binding,identity,replay=True)
        pair(stage,rows,result)
        require(fingerprint(stored)==fingerprint(result),"G5 case receipt or raw record changed")
        rows.append(stored)
    require(set((stage/"verified").glob("*.json"))=={certificate(stage,i) for i in range(len(rows))},
            "non-contiguous or extra receipt")
    path=stage/"summary.json"
    status=load(path)["status"] if path.is_file() else "INTERRUPTED"
    report=summary(stage,plan,binding,identity,rows,status)
    progress(stage,rows,status)
    require((status=="PASS" or allow_partial) and (not path.exists() or fingerprint(load(path))==fingerprint(report)),
            "incomplete, failed or altered G5 summary")
    if status=="PASS":
        require(not (stage/"failure.json").exists() and not
                (stage.parents[1]/"08_failures"/stage.name/"failure.json").exists(), "failed G5 session")
    return report


def review(stage, *, allow_partial=False):
    """Walk the declared chain once, then replay each original worker and its progress in order."""
    chain=[]
    seen=set()
    current=stage
    while True:
        require(current.name not in seen,"cyclic G5 resume chain")
        seen.add(current.name)
        binding,plan,identity=_header(current)
        if chain:
            _,newer,new_plan,new_identity,_=chain[-1]
            require(new_identity==identity and new_plan==plan
                    and newer["g5"]["plan_sha256"]==binding["g5"]["plan_sha256"],
                    "cross-identity or nonformal reuse")
        prior=resume_record(current,binding["g5"],identity,plan)
        chain.append((current,binding,plan,identity,prior))
        if prior is None:
            break
        current=stage.parent/prior["session_id"]
    report=None
    for current,binding,plan,identity,prior in reversed(chain):
        require(fingerprint(prior)==fingerprint(report),"resume differs from replayed source session")
        report=_replay_session(current,binding,plan,identity,report,
                               allow_partial=allow_partial or current!=stage)
    return report
