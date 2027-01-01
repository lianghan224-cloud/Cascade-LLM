"""Offline replay of a single, fully drained protected run. This is not a release decision."""
import argparse
from pathlib import Path

from .practical_device import require
from .practical_launch import save, digest
from .t08_protocol import load
from .t07_selection import digest as fingerprint
from .t08_deployment import receipt


def grant_digest(plan, authorized, permit_sha256):
    """Match the serialized job-specific restriction written by actors.launch."""
    import hashlib,json
    if authorized is None:
        require(type(permit_sha256) is str and len(permit_sha256)==64 and
                all(c in "0123456789abcdef" for c in permit_sha256),"missing original grant digest")
        return permit_sha256
    ranks=plan["topology"]["ranks"]
    require(authorized["mode"]==plan["mode"]=="pipeline" and
            authorized["devices"]==plan["topology"]["devices"] and
            ranks in (authorized["ranks"],authorized["ranks"][:1]) and
            authorized["seconds"]==plan["seconds"],"unrelated campaign grant")
    narrowed=dict(authorized,ranks=ranks,plan_sha256=fingerprint(plan))
    return hashlib.sha256(json.dumps(narrowed,indent=2,allow_nan=False).encode()).hexdigest()


def bound_case(root,plan):
    """Campaign jobs embed the case. Standalone HF may bind only the suite."""
    if "case" in plan:
        case=plan["case"]
        require(plan["inputs"]["case"]==fingerprint(case),"inconsistent workload")
    else:
        panel=root/"suite"/plan["model"]/plan["scene"]
        case=load(panel/"case.json")
        require(digest(panel/"case.json")==plan["inputs"]["case.json"] and
                digest(root/"suite"/"inputs.json")==plan["suite"],"changed workload")
    if "suite" in plan and plan.get("joint"):
        from .t08_plan import cohorts
        source=root/"suite"/plan["model"]/plan["scene"]/"case.json"
        require(digest(source)==plan["inputs"]["case.json"] and
                digest(root/"suite"/"inputs.json")==plan["suite"] and
                cohorts(load(source),plan["work"]["max_inflight"])==case,"unbound joint stream")
    return case


def rank_observation(observed, binding, pid):
    """Join the precision sample to the worker and CUDA driver identity."""
    from .t08_precision import startup_policy
    from .practical_device import verify_driver
    card=observed["card"]
    startup_policy(observed,pid)
    verify_driver(binding,card,card["sm"],card["device_name"])


def rank_memory(memory, peak, rank, stages, budget, reserve):
    """Check the post-binding measurement against this process's logical stages."""
    free,total=memory["free"],memory["total"]
    require(all(type(n) is int for n in (free,total,rank,budget,reserve,peak["rank"],
                                         peak["allocated"],peak["reserved"])) and
            0<reserve<free<=total and free-reserve>=budget and
            fingerprint(memory)==fingerprint(dict(free=free,total=total,reserve=reserve,
                         rank=rank,logical_stages=stages,planned=budget)) and
            peak["rank"]==rank and 0<peak["allocated"]<=peak["reserved"]<=budget,
            "inconsistent device reservation, stage ownership or peak")


def inspect_identity(root, plan, *, authorized=None, permit_sha256=None):
    from .t08_plan import ordinary_controls
    ordinary_controls(plan["work"])
    session=root/"session"
    completed=load(session/"completed.json")
    spec=load(session/"job.json")
    uid=spec["session"]
    plan_hash=fingerprint(plan)
    work=plan["work"]
    policy=grant_digest(plan,authorized,permit_sha256)
    output=Path(spec["output"])
    require(type(uid) is str and len(uid)==32 and all(c in "0123456789abcdef" for c in uid) and
            output.is_absolute() and output.name=="run" and
            output.parent.name=="session" and spec["init_method"]==(output.parent/"rendezvous").as_uri() and
            not (session/"failure.json").exists() and
            load(session/"drain.json")==dict(session=uid,faults=[]) and
            completed["session"]==uid and completed["plan_sha256"]==plan_hash and
            fingerprint(load(session/"plan.json"))==plan_hash and completed["mode"]==plan["mode"] and
            fingerprint(spec)==fingerprint(dict(work,device="cuda",session=uid,output=spec["output"],
                                                init_method=spec["init_method"])),
            "incomplete, failed or foreign job")
    ids=completed["ranks"]
    starts=load(session/"started.json")
    require(len(ids)==(1 if work.get("local") else len(plan["ranks"]))==len(set(ids))==len(set(starts.values()))
            and set(starts)==set(ids),"incomplete workers")
    for suffix in ("binding","complete.json","precision.json","peak.json","memory.json"):
        require({p.name for p in session.glob("rank-*."+suffix)}==
                {f"rank-{i}.{suffix}" for i in range(len(ids))},"missing or extra rank evidence")
    from .t08_topology import normalize,ownership
    source=plan["topology"] if "topology" in plan else load(session/"rank-0.binding")["group"]["topology"]
    topology=normalize(source,sum(work["layer_counts"]))
    require(ids==topology["ranks"] and topology["layer_counts"]==work["layer_counts"]
            and topology["local"] is work.get("local",False) and
            {k:v["pci"] for k,v in completed["devices"].items()}==
            {d["uuid"]:d["pci"] for d in topology["devices"]},"foreign physical allocation")
    launches=[]
    for i,card in enumerate(ids):
        rank=load(session/f"rank-{i}.complete.json")
        binding=load(session/f"rank-{i}.binding")
        require(type(starts[card]) is type(rank["pid"]) is int and starts[card]>1 and
                type(rank["rank"]) is int and type(binding["group"]["rank"]) is int and
                binding["policy_sha256"]==policy,"foreign permission or worker")
        from .practical_device import limits
        require(binding["limits"]==limits(binding["limits"]),"unbound reservation limits")
        if authorized is not None:
            auth=dict(authorized["authorization"],uuids=[card])
            auth.pop("evidence")
            require(binding["authorization"]==auth and binding["node"]==authorized["node"]
                    and binding["limits"]==limits(authorized["limits"]),"foreign authorization scope")
        require(rank==dict(rank=i,uuid=card,pid=starts[card],session=uid,plan=plan_hash)
                and binding["group"]["rank"]==i and binding["group"]["ranks"]==ids
                and binding["group"]["physical"]==completed["devices"]
                and binding["group"]["work_sha256"]==digest(session/"job.json")
                and binding["group"]["plan_sha256"]==plan_hash and binding["uuid"]==card
                and binding["session_id"]==uid and binding["visible"]==card
                and binding["group"]["mode"]==plan["mode"]
                and all(binding[k]==v for k,v in completed["devices"][card].items())
                and binding["group"]["topology"]==topology,
                "rank identity mismatch")
        observed=load(session/f"rank-{i}.precision.json")
        rank_observation(observed,binding,starts[card])
        launches.append(observed)
        memory=load(session/f"rank-{i}.memory.json")
        peak=load(session/f"rank-{i}.peak.json")
        rank_memory(memory,peak,i,ownership(topology)[i],plan["resources"]["device_bytes"][i],
                    binding["limits"]["min_free_mib"]*(1<<20))
    pids=[starts[u] for u in ids]
    if work.get("local"):
        pids*=len(plan["ranks"])
    if "reference_case" in plan:
        case=bound_case(root,plan)
        actor=load(session/"hf.json")
        from .t06_gemm_proof import _fields
        _fields(actor,dict(precision=observed["policy"],card=observed["card"],actor=starts[ids[0]]),
                "HF launch")
        require(case==plan["reference_case"] and len(ids)==1 and actor["session"]==uid and
                actor["provenance_sha256"]==digest(session/"hf.provenance.json") and
                actor["sha256"]==digest(session/"hf.pt"),
                "unbound HF actor")
    else:
        from .t08_precision import protected_run
        protected_run(session/"run",spec,launches)
    return spec,pids


def inspect(root, plan, *, authorized=None, permit_sha256=None, manifest=None):
    import torch
    from .t08_score import extract
    from .t08_physical import verify
    from .practical_score import check_reference
    spec,pids=inspect_identity(root,plan,authorized=authorized,permit_sha256=permit_sha256)
    session=root/"session"
    uid=spec["session"]
    work=plan["work"]
    plan_hash=fingerprint(plan)
    if "clients" in plan:
        from .t08_client import validate
        from .t08_timing_trace import bind_service
        bind_service(plan, manifest)
        from .t07_selection import ARMS
        options=spec["options"]
        linear,attention=ARMS[plan["arm"]]
        require(options["attention_mode"]==attention and options["requestwise_linear"] is (linear=="requestwise")
                and type(options["prefetch_depth"]) is int and options["prefetch_depth"] in (0,2)
                and load(session/"expected.json")==plan["expected_tokens"]
                and load(session/"clients.json")==plan["clients"],"service arm, depth or clients changed")
        result=validate(session/"run",spec,expected=plan.get("expected_tokens"),
                        requests=plan["clients"],pids=pids,manifest=manifest)
        require(result["workload"]==fingerprint(plan["clients"]),"wrong service workload")
        return result
    if plan["scene"]=="load-control" and "case" not in plan:
        from .t08_large import replay
        report=replay(root,plan)
        require([r["pid"] for r in report["ranks"]]==pids,"unrelated load telemetry")
        return report
    joint=plan.get("joint",False)
    case=bound_case(root,plan)
    vocab=load(Path(spec["checkpoint"])/"config.json")["vocab_size"]
    if "reference_case" in plan:
        actor=load(session/"hf.json")
        raw=torch.load(session/"hf.pt",map_location="cpu",weights_only=True)
        check_reference(raw,{r["id"]:r for r in case["requests"]},vocab)
        return dict(scope="HF_ONLY",session=uid,qualification=False,sha256=actor["sha256"])
    role=plan["role"]
    wide=not joint and plan["scene"] in ("wide5","wide7","reorder7") and not role.startswith("serial")
    directory=session/"run"
    report=verify(directory,spec,require_joint=joint and plan["arm"]=="D" and len(plan["ranks"])>1 and not work.get("local") and not role.startswith("serial"),required_width=len(case["requests"]) if wide else None)
    require([r["pid"] for r in report["ranks"]]==pids,"unrelated process telemetry")
    if "reference_case" not in plan:
        from .t08_plan import workload
        body,oracle=workload(case,role)
        require(plan["expected"]==oracle and all(work[k]==v for k,v in body.items()),
                "altered schedule or role")
        extract(directory,case,role,spec["layer_counts"],vocab,transport=not work.get("local"),joint=joint)
    return dict(report,scope="JOINT_NUMERICAL" if joint else "PHYSICAL_ONLY",plan_sha256=plan_hash)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--plan-sha256",required=True)
    ap.add_argument("--index-sha256",required=True)
    ap.add_argument("--permit-sha256",required=True,help="original per-session grant digest")
    ap.add_argument("--manifest",type=Path,help="model manifest pinned by the original service plan")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    p=args.root
    index=p/"evidence-index.json"
    require(digest(index)==args.index_sha256 and load(index)==receipt(p/"session"),"unsealed evidence")
    plan=load(p/"session"/"plan.json")
    require(fingerprint(plan)==args.plan_sha256,"different run")
    report=inspect(p,plan,permit_sha256=args.permit_sha256,
                   manifest=load(args.manifest) if args.manifest is not None else None)
    require(fingerprint(report)==fingerprint(load(p/"replay.json")),"changed physical replay")
    save(args.out,report)


if __name__=="__main__":
    main()
