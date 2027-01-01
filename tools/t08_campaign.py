"""Approve a study, execute sealed scenes and replay the contiguous prefix. CPU never grants CUDA."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from uuid import uuid4

from .practical_device import require
from .practical_launch import digest, save
from .t08_protocol import load
from .t07_selection import POLICY, digest as pin
from .t07_scenes import ROLES
from .t08_actors import launch, lease
from .t08_protocol import prefix
from .t08_study import compile_jobs, software, timing_scene, validate_inputs


def atomic(path, value):
    """Create once. Concurrent readers can only see a complete certificate."""
    tmp=path.with_name("."+uuid4().hex)
    try:
        save(tmp,value)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def lock(root):
    import fcntl
    with (root/".owner").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def members(root, attempt):
    require(not attempt.is_symlink() and attempt.parent==root and attempt.is_dir() and
            attempt.name.startswith("attempt-"),"untrusted attempt")
    result={}
    for p in sorted(attempt.rglob("*")):
        require(not p.is_symlink(),"linked record")
        if p.is_file():
            require(p.suffix in (".json",".log",".jsonl",".pt",".binding") or (p.name in {"stop","hold-enter","hold-release","return-posted"} and p.stat().st_size==0)
                    or p.name.startswith("rendezvous"),"unexpected evidence")
            result[p.relative_to(root).as_posix()]=digest(p)
    return result


def export_verified(root, path, headers, seals):
    """Publish only a ZIP whose streamed bytes match the replayed receipts."""
    import hashlib
    import zipfile
    from .t08_preflight import check_export
    hashes = {}

    def header(name, expected):
        p = root / name
        require(p.is_file() and not p.is_symlink(), "invalid export header")
        before = digest(p)
        data = load(p)
        require(pin(data) == expected and digest(p) == before, "changed export header")
        hashes[name] = before
        return data

    for name, value in headers.items():
        header(name + ".json", pin(value))
    for index, saved in seals.items():
        cert = header(f"{index:06}.certificate.json", saved)
        require(not hashes.keys() & cert["files"].keys(), "duplicate export evidence")
        hashes.update(cert["files"])
    check_export(root, set(hashes), path)
    tmp = path.with_name("." + uuid4().hex)
    try:
        with zipfile.ZipFile(tmp, "x", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for name in sorted(hashes):
                member = root / name
                require(not member.is_symlink() and member.resolve().is_relative_to(root.resolve()),
                        "linked export member")
                archive.write(member, name)
        with zipfile.ZipFile(tmp) as archive:
            require(archive.namelist() == sorted(hashes), "different export members")
            for name, expected in hashes.items():
                h = hashlib.sha256()
                with archive.open(name) as src:
                    for block in iter(lambda: src.read(4 << 20), b""):
                        h.update(block)
                require(h.hexdigest() == expected, "changed export bytes " + name)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def identity(profile, manifest, grant, install):
    from .t08_policy import VERSION
    return dict(numerical_policy=VERSION,authorization=pin(grant),devices=profile.get("topology",profile["device"]),
                mode=profile["device"],environment=pin(install),version=install["version"],
                wheel=install["wheel"],checkpoint=pin(manifest),case_suite=pin(profile),
                precision=POLICY,layer_counts=profile["layer_counts"],selection=profile.get("selection",
                [profile["arm"],profile["fusions"]]),placement=[profile.get("resident_prefix_layers",0),
                profile.get("resident_layer_ids"),profile["depth"]],policy=profile["scope"],
                input_order=[c["case_id"] for c in profile["cases"]])


def _installation(args, profile):
    install=software(args)
    if profile["device"]!="cpu":
        from .t08_deployment import attest
        require(args.root and args.kit,"use sealed deployment")
        install.update(attest(args.root,args.kit,None,live=args.action=="run"))
    return install


def study(args, *, preflight_only=False):
    from .t08_model import prepare,verify
    profile=load(args.profile)
    out=args.out
    if preflight_only:
        require(args.action=="run" and profile["device"]=="cuda", "expected a pending CUDA campaign")
    if args.action=="prepare":
        manifest=prepare(args.checkpoint)
        validate_inputs(args.checkpoint,manifest,profile)
        atomic(out/"manifest.json",manifest)
        atomic(out/"profile.json",profile)
        print(pin(dict(profile=profile,manifest=manifest)))
        return
    manifest=load(out/"manifest.json")
    require(pin(load(out/"profile.json"))==pin(profile) and pin(dict(profile=profile,manifest=manifest))==args.pin,
            "missing independent approval or changed manifest/profile")
    if profile.get("archive")=="shortlist" and args.action!="plan":
        from .t08_select import registered
        registered(args,profile)
    verify(args.checkpoint,manifest,pin(manifest))
    cpu=profile["device"]=="cpu"
    if cpu:
        import torch
        require(torch.version.cuda is None and torch.version.hip is None and
                os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","use isolated masked CPU stack")
        torch.set_num_threads(1)
    else:
        require(not (args.interrupt_after_actor or args.stop_after),"CPU rehearsal only")
    install=_installation(args,profile)
    from .t08_profiles import bind
    panel=compile_jobs(args.checkpoint,manifest,profile,install)
    plan=out/"plan.json"
    if args.action=="plan":
        bind(args,profile,manifest)
        if not plan.exists():
            atomic(plan,panel)
        require(pin(load(plan))==pin(panel),"different existing plan")
        print(pin(panel))
        return
    require(pin(load(plan))==pin(panel),"plan identity changed")
    grant=lease(args,profile,panel)
    # One complete binding after the plan and current lease are known.
    # Nothing is cached across changes, invocations or final seal checks.
    bind(args,profile,manifest,grant)
    if preflight_only:
        return profile,panel,grant
    ident=identity(profile,manifest,grant,install)
    if profile.get("archive")=="shortlist":
        ident["registry"]=args.approval
    if args.action=="run":
        # A partial actor is discarded, even if it wrote a final-looking score.
        # A complete receipt always has an independent replay boundary.
        require(args.stop_after is None or 1<=args.stop_after<=len(panel),"invalid CPU stop boundary")
        require(args.interrupt_after_actor is None or
                1<=args.interrupt_after_actor<=min(map(len,panel)),"invalid CPU interruption boundary")
    if not (out/"identity.json").exists() and args.action=="run":
        atomic(out/"identity.json",ident)
    require(pin(load(out/"identity.json"))==pin(ident),"mixed lease, device or study")
    def check_headers():
        for name, expected in (("profile", profile), ("manifest", manifest), ("identity", ident), ("plan", panel)):
            path = out / (name+".json")
            require(not path.is_symlink() and pin(load(path))==pin(expected), "changed study header "+name)
        require(pin(load(args.profile))==pin(profile), "changed study profile")
    return resume(args,profile,manifest,grant,ident,panel,check_headers=check_headers)


def resume(args,profile,manifest,grant,ident,panel,*,check_headers=None):
    from .t08_review import replay, folder, pair
    from .t08_model import verify
    out=args.out
    formal=profile["scope"]=="formal"
    scope="T08_FORMAL" if formal else "T08_DIAGNOSTIC"
    order=ident["input_order"]
    shortlist=profile.get("archive")=="shortlist"
    args._t08_launches=0
    args._t08_sources={}
    args._t08_sibling=[]
    if shortlist:
        from .t08_select import (registered, dependencies, sibling_loss, before_timing, bindings,
                                 check_bindings, peers, check_sources, check_sibling)
        registered(args,profile)
        require(ident["registry"]==args.approval,"unbound shortlist identity")
    def check_panel():
        if profile["device"]=="cuda":
            require(ident["authorization"]==pin(grant) and grant.get("plan_sha256")==pin(panel),
                    "foreign campaign authorization or plan")
    if shortlist:
        check_panel()
    timed=timing_scene(profile)
    roles={name:list(dict.fromkeys(j["role"] for j in jobs[1:]))
           for name,jobs in zip(order,panel,strict=True)}
    checked={}
    sessions=set()
    baseline=None
    seals={}
    def bind_evidence(value):
        nonlocal baseline
        require(type(value) is dict and set(value)==set(peers(profile["arm"],profile["fusions"]))
                and all(type(v) is str and len(v)==64 for v in value.values()),"missing comparison receipts")
        if baseline is not None:
            check_bindings(args,profile,baseline,value)
        baseline=value

    def refresh():
        bind_evidence(bindings(dependencies(args,profile,ident,grant)))

    def check_prefix(*, contents=False):
        require({p.name for p in out.glob("*.certificate.json")} ==
                {f"{i:06}.certificate.json" for i in seals}, "changed set of scene certificates")
        for index, saved in seals.items():
            path=out/f"{index:06}.certificate.json"
            cert=load(path)
            require(not path.is_symlink() and pin(cert)==saved, "verified prefix changed during replay")
            if contents:
                require(members(out,out/cert["attempt"])==cert["files"], "verified scene changed during replay")

    def check_current(pending=None):
        # Terminal failures propagate to siblings. Apply the same live checks
        # before recording OR consuming them as before a success certificate.
        check_panel()
        verify(args.checkpoint,manifest,ident["checkpoint"])
        captured=panel[0][0]["installation"]
        require(pin(_installation(args,profile))==pin(captured)==ident["environment"],
                "installation changed during execution")
        require(pin(lease(args,profile,panel))==pin(grant)==ident["authorization"],
                "lease changed before adjudication")
        if shortlist:
            registered(args,profile)
            check_sources(args,profile,contents=True)
        if check_headers:
            check_headers()
        check_prefix(contents=True)
        if pending is not None:
            require(members(out,out/pending["attempt"])==pending["files"], "attempt changed before adjudication")
        if shortlist:
            check_sibling(args,profile)

    pairs=profile.get("pairs",[])
    require(all(a in order and b in order and a!=b for a,b in pairs),"undeclared scene pair")
    def check_pairs(n,target):
        # Called on both the resume and append paths, before accepting a tip.
        current=dict(checked)
        current[order[n]]=target
        for a,b in pairs:
            if order[n] in (a,b) and a in current and b in current:
                pair(current[a],panel[order.index(a)],current[b],panel[order.index(b)],authorized=grant)
    def verify_scene(root,identity,cert):
        check_panel()
        n=len(checked)
        target=root/cert["attempt"]
        if shortlist:
            bind_evidence(cert.get("dependencies",{}))
        seals[n]=pin(cert)
        require(target not in checked.values() and members(root,target)==cert["files"] and cert["plan"]==pin(panel[n]),
                "missing scene files or actor identity")
        result=replay(target,panel[n],profile,authorized=grant,sessions=sessions)
        require(result["passed"] is True and cert["result"]==pin(result)==pin(load(target/"report.json")),"tampered scene")
        check_pairs(n,target)
        checked[order[n]]=target
        return True
    first=prefix(out,ident,order,verify_scene,scope=scope,roles=roles)
    print("verified_prefix",first,flush=True)
    loss=out/"numerical-loss.json"
    paired_loss=out/"comparison-loss.json"
    stopped=out/"paired-stop.json"
    def stop_record():
        other=sibling_loss(args,profile,ident)
        if other:
            return dict(skipped=other,identity=pin(ident),index=len(checked),registry=args.approval,
                        dependencies=baseline,
                        previous=pin(load(out/f"{len(checked)-1:06}.certificate.json") if checked else ident))
    def check_stop():
        record=stop_record()
        if record:
            refresh()
            check_current()
            atomic(stopped,record)
            raise ValueError("other family lost, no further timing or success certificate")
    def before_service():
        # Long numerical actors may have run since the entry gate. Check
        # their live identity and all approved controls before starting SSE.
        check_stop()
        check_current()
        args._t08_launches+=1

    if stopped.exists():
        require(shortlist and first<len(order) and args.action=="review" and getattr(args,"review_loss",False)
                and not stopped.is_symlink() and not loss.exists() and not paired_loss.exists()
                and not (out/"summary.json").exists(),"stopped trial is not resumable")
        refresh()
        record=stop_record()
        require(record and pin(load(stopped))==pin(record),"unverified paired stop")
        check_current()
        require(not stopped.is_symlink() and pin(load(stopped))==pin(record),"changed paired stop")
        return record
    if paired_loss.exists():
        require(profile.get("archive")=="shortlist" and first==1 and args.action=="review"
                and getattr(args,"review_loss",False) and not loss.exists()
                and not paired_loss.is_symlink() and not (out/"summary.json").exists(),
                "failed control is not a resumable panel")
        record=before_timing(args,profile,ident,checked["p128"],panel[0])
        require(record and pin(record)==pin(load(paired_loss)),"unreproducible comparison failure")
        check_current()
        require(not paired_loss.is_symlink() and pin(load(paired_loss))==pin(record),"changed comparison loss")
        return record
    if loss.exists():
        require(profile.get("archive")=="shortlist" and first<len(order)
                and args.action=="review" and getattr(args,"review_loss",False)
                and not (out/"summary.json").exists(),"rejected panel is not a resumable prefix")
        record=load(loss)
        bind_evidence(record.get("dependencies",{}))
        refresh()
        target=out/record["attempt"]
        require(target not in checked.values() and not loss.is_symlink()
                and record["files"]==members(out,target) and record["identity"]==pin(ident)
                and record["registry"]==args.approval
                and record["plan"]==pin(panel[first]) and record["case"]==order[first]
                and record["previous"]==pin(load(out/f"{first-1:06}.certificate.json") if first else ident),
                "unbound loss record")
        require(not (target/"timing").exists(),"loss contains performance data")
        result=replay(target,panel[first],profile,authorized=grant,sessions=sessions)
        require(result["passed"] is False and record["result"]==pin(result)==pin(load(target/"report.json")),
                "unreproducible loss")
        check_current(record)
        require(not loss.is_symlink() and pin(load(loss))==pin(record),"changed numerical loss")
        return record
    if args.action=="run":
        if shortlist and first<len(order):
            refresh()
            check_stop()
        if first < len(order) and profile["device"]=="cuda":
            from .t08_preflight import check_group
            check_group(args, profile, panel[first:], grant)
        check_panel()
        for i in range(first,len(order)):
            if shortlist and order[i]==timed:
                rejection=before_timing(args,profile,ident,checked["p128"],panel[order.index("p128")])
                if rejection:
                    check_current()
                    atomic(paired_loss,rejection)
                    raise ValueError("failed same-depth numerical control, no timing")
                check_stop()
            jobs=panel[i]
            target=out/("attempt-"+uuid4().hex)
            target.mkdir()
            for k,job in enumerate(jobs,1):
                if shortlist:
                    registered(args,profile)
                    check_stop()
                    check_sources(args,profile)
                print("actor",i,k,job["actor"],job["role"],flush=True)
                if hasattr(args, "_reservation_check"):
                    args._reservation_check(job, grant)
                args._t08_launches+=1
                launch(args,job,folder(target,job),grant)
                if args.interrupt_after_actor==k:
                    os._exit(86)
            result=replay(target,jobs,profile,run=(args,grant),before_service=before_service if shortlist else None,
                          sessions=sessions)
            save(target/"report.json",result)
            require(type(result["passed"]) is bool, "unresolved replay verdict")
            if not result["passed"]:
                from .t08_review import shortlist_report
                require(shortlist,"non-shortlist loss")
                shortlist_report(result,jobs)
                refresh()
                record=dict(identity=pin(ident),dependencies=baseline,case=order[i],attempt=target.name,registry=args.approval,
                        previous=pin(load(out/f"{i-1:06}.certificate.json") if i else ident),
                        plan=pin(jobs),files=members(out,target),result=pin(result))
                check_current(record)
                atomic(loss,record)
                raise ValueError("numerical loss recorded, no timing or success certificate")
            check_pairs(i,target)
            previous=pin(load(out/f"{i-1:06}.certificate.json")) if i else pin(ident)
            cert=dict(identity=pin(ident),previous=previous,case=order[i],scope=scope,roles=roles[order[i]],drained=True,
                      completed_ranks=list(range(len(profile["layer_counts"]))),files=members(out,target),
                      attempt=target.name,plan=pin(jobs),result=pin(result))
            if shortlist:
                check_stop()
                if order[i]==timed:
                    require(not before_timing(args,profile,ident,checked["p128"],panel[0]),
                            "unverified controls before final seal")
                check_sources(args,profile)
                cert["dependencies"]=baseline
            check_current(cert)
            atomic(out/f"{i:06}.certificate.json",cert)
            seals[i]=pin(cert)
            checked[order[i]]=target
            if args.stop_after==i+1:
                return
    require(len(checked)==len(order),"incomplete suite")
    if shortlist and first==len(order) and not (args.action=="review" and getattr(args,"review_loss",False)):
        require(not before_timing(args,profile,ident,checked["p128"],panel[0]),"unverified paired controls")
    summary=dict(scope=scope,device=ident["mode"],cases=len(checked),
                 requests=sum(len(c["requests"]) for c in profile["cases"]),roles=sum(map(len,roles.values())),
                 qualification=False,identity=pin(ident),tip=pin(load(out/f"{len(order)-1:06}.certificate.json")))
    if first==len(order):
        check_current()
    check_prefix()
    if args.action=="run" and not (out/"summary.json").exists():
        atomic(out/"summary.json",summary)
    require(not (out/"summary.json").is_symlink() and pin(load(out/"summary.json"))==pin(summary),
            "changed or partial summary")
    print(json.dumps(summary))
    if args.action=="export":
        path=args.destination or out.with_suffix(".evidence.zip")
        export_verified(out,path,dict(summary=summary,profile=profile,manifest=manifest,
                                      plan=panel,identity=ident),seals)
        print("export_sha256",digest(path))


def arguments():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("action",choices=("prepare","plan","run","review","export"))
    for key in ("out","checkpoint","profile","permit","root","kit","destination","selection"):
        p.add_argument("--"+key,type=Path,required=key in ("out","checkpoint","profile"))
    p.add_argument("--pin")
    p.add_argument("--registry",type=Path)
    p.add_argument("--approval")
    p.add_argument("--stop-after",type=int)
    p.add_argument("--interrupt-after-actor",type=int)
    return p.parse_args()


def main():
    args=arguments()
    args.checkpoint=args.checkpoint.resolve(strict=True)
    args.out=args.out.resolve()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
    with lock(args.out):
        study(args)


if __name__=="__main__":
    main()
