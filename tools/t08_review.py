"""Scene replay from the original independent reference, every rank and actual deliveries."""
from pathlib import Path

from .practical_device import require
from .practical_launch import save
from .t08_protocol import load
from .t07_selection import digest as pin
from .t07_scenes import ROLES
from .t08_actors import claim_session, folder, launch, raw_dir, read, service_template
from .practical_score import same, check_reference
from .t08_score import compare, score_roles, tensor
from .t08_policy import require_panel


def score_subset(case,hf,controls):
    pairs={}
    for role in controls:
        ref={k:dict(enumerate(t["logits"])) for k,t in hf["free" if role.startswith("free")
                                                   else "teacher"].items()}
        result=compare(case,role,controls[role],ref)
        pairs[role]=result
    return pairs


def conclusive(case,role,stats,*,exact=False,against=None):
    """An absent phase or pending review is not evidence of elimination."""
    from .t08_score import replay_comparison
    require(role in ("teacher-ordinary","free-ordinary"),"unexpected shortlist role")
    gate=replay_comparison(case,role,stats,reference=against or ("single" if exact else "Hf"),exact=exact)
    require(set(stats["phases"])=={"prefill","decode"} and
            all("cancel_tick" not in r for r in case["requests"]), "incomplete same-prefix evidence")
    if role=="free-ordinary":
        require(stats["service"]["status"] in ("PASS","FAIL","INVESTIGATE"),"inconclusive service evidence")
    return gate["passed"]


def shortlist_report(report,jobs):
    roles={j["role"] for j in jobs[1:]}
    labels={"hf_single","hf_pp","single_pp"} if any(j["actor"]=="pp" for j in jobs) else {"hf_single"}
    require(set(report["pairs"])==roles and all(set(p)==labels for p in report["pairs"].values()),
            "incomplete shortlist controls")
    require(roles and roles<={"teacher-ordinary","free-ordinary"},"invalid registered shortlist roles")
    verdicts=[conclusive(jobs[0]["case"],role,stats,exact=label=="single_pp")
              for role,group in report["pairs"].items() for label,stats in group.items()]
    require(verdicts and report["passed"] is all(verdicts),"wrong shortlist verdict")
    from .t08_policy import panel
    controls=report.get("controls",{})
    require(set(controls)==({"single","pp"} if "single_pp" in labels else {"single"}),
            "missing shortlist path")
    require(pin(panel(jobs[0]["case"],report["pairs"],controls,full=False))==pin(report.get("r7")),
            "wrong shortlist policy or evidence")


def numerical(root, jobs, *, authorized=None):
    case=jobs[0]["case"]
    vocab=jobs[0]["reference_manifest"]["config"]["vocab_size"]
    hf,source=read(folder(root,jobs[0]),jobs[0],authorized=authorized)
    check_reference(hf,{r["id"]:r for r in case["requests"]},vocab)
    caps={}
    verified={}
    paths={}
    for job in jobs[1:]:
        key=job["actor"]
        role=job["role"]
        require((key,role) not in paths,"duplicate actor role")
        caps.setdefault(key,{})[role],report=read(folder(root,job),job,authorized=authorized)
        verified.setdefault(key,{})[role]=report
        paths[key,role]=raw_dir(root,job)
    report=assess(case,hf,caps,verified,paths)
    report.update(physical=verified,provenance=pin(source),qualification=False)
    return report,caps


def assess(case,hf,caps,verified,paths):
    """Same gates on local live reads, sealed replay and portable CPU re-score."""
    roles=caps["single"]
    require(set(caps) in ({"single"},{"single","cut","pp"}) and
            all(set(v)==set(roles) for v in caps.values()), "missing peer or unmatched role")
    distributed="pp" in caps
    edges=[]
    if distributed:
        for role in roles:
            a,b=verified["cut"][role],verified["pp"][role]
            require(a["work"]==b["work"] and a["rank_count"]==b["rank_count"] and a["delivered"]==b["delivered"],
                    "different cut, arithmetic grouping or commit")
            for rank in range(a["rank_count"]-1):
                for i in range(a["microbatches"]):
                    name=f"activation-{rank}-{i}-send.pt"
                    require(same(tensor(paths["cut",role]/name),tensor(paths["pp",role]/name)),
                            "cut differs before transfer")
                edges.append([role,rank,rank+1,a["microbatches"]])
            require(compare(case,role,caps["pp"][role],caps["cut"][role],exact=True,against="cut")["passed"],
                    "deterministic cut equality failed")
    report=score_roles(case,hf,roles,caps.get("pp"),exact=True)
    return dict(report,edges=edges)


def timing_job(base,caps):
    actor,job=service_template(base)
    expected=[]
    for r,client in zip(job["case"]["requests"],job["clients"],strict=True):
        first=len(client["prompt"])-1
        expected.append([int(caps[actor][job["role"]][r["id"]][i].argmax())
                         for i in range(first,first+client["max_new_tokens"])])
    return dict(job,expected_tokens=expected)


def policies(root,jobs,grant):
    """Store digest evidence only. Session identifiers are unique across roles."""
    from .t08_replay import grant_digest
    indexed={}
    for job in jobs:
        path=root/"timing" if job["actor"]=="service" else folder(root,job)
        uid=load(path/"session"/"job.json")["session"]
        require(uid not in indexed,"reused actor session")
        indexed[uid]=grant_digest(job,grant,None)
    return indexed


def replay(root, jobs, profile, *, run=None, authorized=None, before_service=None, sessions=None):
    from .t08_study import timing_scene
    from .t08_protocol import PERFORMANCE
    timed=timing_scene(profile)
    report,caps=numerical(root,jobs,authorized=run[1] if run else authorized)
    sessions = set() if sessions is None else sessions
    for member in jobs:
        uid = claim_session(folder(root, member), member, sessions)
        if member["actor"] != "hf":
            receipt = report["physical"][member["actor"]][member["role"]]
            require(receipt["session"] == uid and receipt["qualification"] is False,
                    "unrelated numerical session")
    if jobs[0]["mode"]=="pipeline":
        report["session_grants"]=policies(root,jobs,run[1] if run else authorized)
    if run:
        save(root/"numerical.json",report)
    require(pin(load(root/"numerical.json"))==pin(report),"numerical replay differs")
    if profile.get("archive")=="shortlist":
        shortlist_report(report,jobs)
    if not report["passed"] and profile.get("archive")=="shortlist":
        require(not (root/"timing").exists(),"timing after failed numerical gate")
        return report
    require_panel(report,jobs[0]["case"])
    if timed==jobs[0]["scene"]:
        job=timing_job(jobs,caps)
        del caps
        target=root/"timing"
        if run:
            args,grant=run
            if before_service is not None:
                before_service()
            launch(args,job,target,grant)
        _,report["timing"]=read(target,job,authorized=run[1] if run else authorized,
                                manifest=jobs[0]["reference_manifest"])
        claim_session(target, job, sessions)
        if job["mode"]=="pipeline":
            report["service_grant"]=policies(root,[job],run[1] if run else authorized)
            require(report["session_grants"].keys().isdisjoint(report["service_grant"]),
                    "numerical session reused as service")
        require(len(report["timing"]["warmups"])==PERFORMANCE["warmups"] and
                len(report["timing"]["samples"])==PERFORMANCE["repetitions"],"incomplete timing evidence")
        work=job["work"]
        n=len(job["clients"])
        size=work["max_batch_size"]
        require(work["max_active"]>=n and work["prefill_chunk_tokens"]>=len(job["clients"][0]["prompt"])
                and work["max_work_item_tokens"]>=size*work["prefill_chunk_tokens"],
                "timed cohort exceeds declared arrival or chunk policy")
        widths=[min(n-i,size) for i in range(0,n,size)]
        for row in report["timing"]["samples"]+report["timing"]["warmups"]:
            require(row["prefill_widths"]==widths and
                    row["decode_widths"]==widths*(job["clients"][0]["max_new_tokens"]-1)
                    and row["peak_inflight"]==min(work["max_inflight"],len(widths)),
                    "actual batch or in-flight width differs from comparison")
    else:
        require(not (root/"timing").exists(),"unexpected timing evidence")
    return report


def pair(root1,jobs1,root2,jobs2,*,authorized=None):
    """Cross-scene controls preserve textual request IDs even when admitted in another order."""
    one={r["id"]:r for r in jobs1[0]["case"]["requests"]}
    two={r["id"]:r for r in jobs2[0]["case"]["requests"]}
    first,second=jobs1[0],jobs2[0]
    names=first["scene"],second["scene"]
    reorder=names==("wide7","reorder7")
    require(root1!=root2 and one and pin(one)==pin(two)
            and len(one)==len(first["case"]["requests"])==len(second["case"]["requests"])
            and list(two)==(list(reversed(one)) if reorder else list(one))
            and first["actor"]==second["actor"]=="hf"
            and first["reference_sha256"]==second["reference_sha256"]
            and first["model"]==second["model"],"unpaired requests, reference or generation")
    refs=[]
    for root,job in ((root1,first),(root2,second)):
        ref=read(folder(root,job),job,authorized=authorized)[0]
        check_reference(ref,one,job["reference_manifest"]["config"]["vocab_size"])
        refs.append(ref)
    for owner in one:
        a,b=refs
        require(same(a["teacher"][owner]["logits"],b["teacher"][owner]["logits"]),
                "independent fixed HF logits changed")
        require(a["free"][owner]["tokens"]==b["free"][owner]["tokens"],
                "independent free HF trajectory changed")
    for left,right in zip(jobs1[1:],jobs2[1:],strict=True):
        role=left["role"]
        require((left["actor"],role)==(right["actor"],right["role"]),"unpaired controls")
        a=read(folder(root1,left),left,authorized=authorized)[0]
        b=read(folder(root2,right),right,authorized=authorized)[0]
        result=compare(left["case"],role,a,b,against="scene")
        require(result["passed"],"cross-scene numerical failure")
        # read/extract already checks generation, commit, token and terminal
        # records against each local ordinal. Pair their textual owners here.
        if reorder and role.startswith("free"):
            require(not any(i is not None for i in result["divergences"].values()),
                    "delivery changed after reordering")
