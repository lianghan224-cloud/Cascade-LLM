"""Shared bindings for the two post-score p128 workers. No stand-alone live mode."""
import argparse
import os
from pathlib import Path
import time

from .practical_bench import read, save, sha, validate_metrics, check_binding, check_card
from .practical_device import require
from .t07_selection import digest, selection, ARMS


def source(panel,formal,binding):
    grant=binding["g5"]
    check_binding(binding,binding["uuid"])
    paths=(panel/"case.json",panel/"entry.json",formal/"score/report.json",formal/"complete.json")
    case,entry,report,done=map(read,paths)
    mode,attention,names,depth=selection(entry)
    require(case["case_id"]=="p128" and len(case["requests"])==3 and
            (mode,attention)==ARMS[grant["arm"]] and list(names)==grant["fusions"] and depth==2
            and "precision_sha256" in entry["native"] and binding["mode"]=="rental"
            and binding["sm"]==entry["native"]["sm"] and done["status"]=="PASS"
            and done["report_sha256"]==sha(paths[2]) and report["entry_sha256"]==sha(paths[1])
            and report["case_sha256"]==sha(paths[0]) and report["checkpoint"]==entry["checkpoint_sha256"]
            and done["rows_sha256"]==report["rows_sha256"]==sha(formal/"score/rows.jsonl"),
            "ordinary workload is not bound to the selected formal p128 result")
    validate_metrics(report)
    check_card(binding,report["card"])
    service=read(formal/"free"/"observed.json")["roles"]["free-ordinary"]["entry"]
    verify_identity(service,entry)
    requests=[]
    for r in case["requests"]:
        tokens=report["natural_by_role"]["free-ordinary"][r["id"]]["candidate_tokens"]
        require(len(tokens)==1+len(r["forced_ids"])==4 and all(type(t) is int and t>=0 for t in tokens),
                "missing ordinary token denominator")
        requests.append(dict(id=r["id"],prompt=r["prompt_ids"],tokens=tokens))
    return dict(binding_sha256=digest(binding),checksums=[sha(p) for p in paths],card=report["card"],
                case=case,entry=entry,requests=requests,service=service)


def verify_identity(identity,entry,formal=None):
    from layer_streaming.entry_manifest import text_policy
    from layer_streaming.kv.cuda_writer import writer_identity
    from .native_d2_identity import expected_executor
    limits,native=entry["limits"],entry["native"]
    cfg=(Path(entry["checkpoint"])/"config.json").read_text(encoding="utf-8")
    cls=expected_executor(dict(checkpoint_config_utf8=cfg)).executor_type
    effective={k:limits[k] for k in ("max_active","max_batch_size","max_queued","prefill_chunk_tokens")}
    effective.update(max_work_item_tokens=native["prefill_batch_tokens"],
                     max_work_item_requests=limits["max_batch_size"],max_context_tokens=native["max_context"])
    require(identity["device"]=="cuda:0" and identity["executor"]==cls.__module__+"."+cls.__qualname__
            and identity["runtime"]=="layer_streaming.mixed_runtime.MixedDtypeRuntime"
            and identity["schema"]==entry["schema"] and identity["production_admitted"] is False
            and identity["qualification"]=="research_not_gpu_qualified"
            and digest(identity["kv"])==digest({k:limits[k] for k in ("page_size","page_count")})
            and identity["writer"]==writer_identity(native["sm"])
            and digest(identity["effective_limits"])==digest(effective),"incorrect ordinary runtime or budget")
    if formal is not None:
        # The depth-zero control changes the copy queue only. Its physical
        # placement hash can include a different streaming allocation.
        mutable={"configured_limits","plan_sha256","weight_plan_sha256"} if limits["prefetch_depth"]==0 else set()
        frozen=lambda obj:digest({k:v for k,v in obj.items() if k not in mutable})
        require(frozen(formal)==frozen(identity),"ordinary identity differs from free-ordinary")
    core={k:v for k,v in identity.items() if k!="plan_sha256"}
    require(identity["plan_sha256"]==digest(core) and identity["profile"]==entry["profile"]
            and identity["checkpoint_sha256"]==entry["checkpoint_sha256"]
            and digest(identity["configured_limits"])==digest(entry["limits"])
            and digest(identity["native"])==digest(entry["native"]) and identity["dtype"]=="torch.bfloat16"
            and identity["phase_providers"]==dict(prefill="gather_sdpa_prefill",decode=entry["profile"])
            and identity["text_input"]==text_policy(), "ordinary executable differs from frozen plan")


def workers(steps,pid,spec):
    from layer_streaming.execution_precision import verify_observations
    verify_observations(steps,spec["card"],pid=pid)
    require(all(s["fusions"]==spec["entry"]["native"]["fusions"] for s in steps),
            "ordinary worker changed its fusion set")


def parse(action):
    p=argparse.ArgumentParser(allow_abbrev=False)
    for key in ("panel","out","formal"):
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    from .t07_campaign import authorized
    binding,plan=authorized(**vars(a),action=action)
    require("CASCADE_DIAGNOSTIC_EVIDENCE" not in os.environ,"diagnostic environment in ordinary worker")
    spec=source(a.panel,a.formal,binding)
    a.out.mkdir(exist_ok=False)
    return a,binding,spec


def record(spec,action):
    return dict(schema="cascade.t07."+action+".v1",scope="p128_"+action,qualification=False,
                source_sha256=digest(spec),pid=os.getpid(),started_ns=time.time_ns())


def verify_record(row,spec,action):
    require(row["schema"]=="cascade.t07."+action+".v1" and row["scope"]=="p128_"+action and
            row["qualification"] is False and row["source_sha256"]==digest(spec)
            and all(type(row[k]) is int and row[k]>0 for k in ("pid","started_ns","ended_ns"))
            and row["started_ns"]<row["ended_ns"],"unbound ordinary execution")


def finish(a,binding,row,replay):
    row["ended_ns"]=time.time_ns()
    save(a.out/"record.json",row)
    result=replay(a.panel,a.out,a.formal,binding)
    save(a.out/"result.json",result)
    require(replay(a.panel,a.out,a.formal,binding)==result,"ordinary replay changed")


def summary(out,row,**results):
    data=dict(pid=row["pid"],record_sha256=sha(out/"record.json"),qualification=False,**results)
    if (out/"result.json").exists():
        require(digest(read(out/"result.json"))==digest(data),"changed ordinary summary")
    return data
