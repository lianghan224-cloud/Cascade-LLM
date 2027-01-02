"""Recompute the paired shortlist from sealed runs. Never select using CPU or synthetic scores."""
import argparse
import json
from pathlib import Path

from .practical_device import require
from .practical_launch import digest
from .t08_protocol import load
from .practical_quality import summarize
from .t07_scenes import MODELS
from .t07_selection import digest as pin, ARMS, FUSIONS
from .t08_protocol import choose, direct, PERFORMANCE


def direct_score(case, rows):
    require([len(r["prompt_ids"]) for r in case["requests"]]==[127,128,129] and
            all(len(r["forced_ids"])==3 for r in case["requests"]),"not the p128 trajectory")
    index={r["id"]:i for i,r in enumerate(case["requests"],1)}
    data=[dict(row,owner=index[row["owner"]],request_id=row["owner"],
               output_index=row["position"]-125-index[row["owner"]]) for row in rows]
    phases={p:summarize([r for r in data if r["phase"]==p]) for p in ("prefill","decode")}
    from .t08_policy import decision
    gate=decision(data,role="teacher-ordinary",reference="Hf",exact=False,case_sha256=pin(case))
    result=dict(passed=gate["passed"],rows=data,phases=phases,r7=gate)
    direct(result)
    return result


def peak_rows(session, job):
    """Account each process against its own approved scene and role, including cut."""
    caps=job["resources"]["device_bytes"]
    require(len(caps)==len(job["topology"]["ranks"]) and
            {f.name for f in session.glob("rank-*.peak.json")}==
            {f"rank-{i}.peak.json" for i in range(len(caps))},"missing or extra rank peaks")
    rows=[]
    for i,cap in enumerate(caps):
        peak=load(session/f"rank-{i}.peak.json")
        require(all(type(n) is int for n in (i,cap,peak["rank"],peak["allocated"],peak["reserved"]))
                and peak["rank"]==i and 0<peak["allocated"]<=peak["reserved"]<=cap,
                "unverified memory cost")
        rows.append(dict(scene=job["case"]["case_id"],actor=job["actor"],role=job["role"],
                         rank=i,cap=cap,reserved=peak["reserved"],allocated=peak["allocated"]))
    return rows


def study_shape(profile, ident, manifest):
    from .t08_plan import budget_policy
    require(pin(manifest) == ident["checkpoint"], "unbound comparison checkpoint")
    return dict(layers=profile["layer_counts"], cases=pin(profile["cases"]),
                checkpoint=ident["checkpoint"], topology=ident["devices"],
                budgets=budget_policy(profile, manifest))


def raw(args, item, model):
    from .t08_campaign import study
    root=Path(item["out"]).resolve()
    profile=load(root/"profile.json")
    require(profile["device"]=="cuda" and profile["scope"]=="diagnostic" and
            profile["model"]==model and profile.get("resident_prefix_layers",0)==0 and not profile.get("resident_layer_ids")
            and profile["performance"] and not profile["joint"] and
            profile.get("archive")=="shortlist" and profile["depth"] in (0,2),"ineligible panel")
    a=argparse.Namespace(action="review",profile=root/"profile.json",out=root,pin=item["pin"],
                         checkpoint=Path(item["checkpoint"]).resolve(),root=args.root,kit=args.kit,
                         permit=Path(item["permit"]),interrupt_after_actor=None,stop_after=None)
    a.review_loss=True
    a.registry,a.approval=args.registry,args.approval
    start=_headers(item)
    loss=study(a)
    ident=load(root/"identity.json")
    lease=load(a.permit)
    require(pin(lease)==ident["authorization"] and ident["registry"]==args.approval,
            "changed approval or authorization")
    ref=pin(dict(devices=lease["devices"],ranks=lease["ranks"],node=lease["node"],auth=lease["authorization"]))
    plans=load(root/"plan.json")
    pp=len(profile["layer_counts"])>1
    common=dict(devices=ref,mode="pipeline" if pp else "single",version=ident["version"],
                wheel=ident["wheel"],precision=ident["precision"],environment=ident["environment"],
                policy="paired-128+64-v1")
    require(pin(load(root/"profile.json")) == pin(profile), "comparison profile changed during replay")
    shape=study_shape(profile, ident, load(root/"manifest.json"))
    evidence=raw_evidence(root,profile,plans,loss,authorized=lease)
    require(start==_headers(item), "comparison headers changed during extraction")
    return (common,shape,*evidence)


def raw_evidence(root,profile,plans,loss,*,authorized):
    """Extract only from a panel just replayed by study()."""
    from .t08_review import folder,shortlist_report
    from .t08_study import timing_scene
    against=dict(arm=profile["arm"],fusions=profile["fusions"])
    paths={}
    costs=[]
    seals=[]
    proofs=None
    for i,c in enumerate(profile["cases"]):
        if loss and "skipped" in loss and loss["index"]==i:
            return dict(against=against,skipped=loss["skipped"],seals=seals,costs=costs),None,None
        if loss and "controls" in loss and i:
            return dict(against=against,loss=pin(loss),seals=seals,costs=costs),None,None
        failed=loss and loss.get("case")==c["case_id"]
        cert=loss if failed else load(root/f"{i:06}.certificate.json")
        bound=cert.get("dependencies",{})
        require(type(bound) is dict and set(bound)==set(peers(profile["arm"],profile["fusions"]))
                and all(type(v) is str and len(v)==64 for v in bound.values())
                and (proofs is None or pin(proofs)==pin(bound)),"missing or changed dependencies across scenes")
        proofs=bound
        target=root/cert["attempt"]
        jobs=plans[i]
        paths[c["case_id"]]=(target,jobs)
        seals.append(pin(cert))
        for job in jobs:
            costs.extend(peak_rows(folder(target,job)/"session",job))
        if failed:
            report=load(target/"report.json")
            require(report["passed"] is False and not (target/"timing").exists(),"unproved loss")
            shortlist_report(report,jobs)
            return dict(against=against,loss=pin(loss),seals=seals,costs=costs),None,None
    target,jobs=paths["p128"]
    case=jobs[0]["case"]
    captures,evidence,delivery,ranks=short_evidence(target,jobs,profile,authorized=authorized)
    timing,long_jobs=paths[timing_scene(profile)]
    service,times=timing_evidence(timing,long_jobs,authorized=authorized)
    pp=len(ranks)>1
    tag="pp" if pp else "single"
    costs.extend(peak_rows(timing/"timing"/"session",service))
    measured=[r for r in costs if r["actor"] in (tag,"service")]
    peak=max(measured,key=lambda x:x["reserved"])
    result=dict(against=against,observed=profile["fusions"],seals=seals,costs=costs,dependencies=proofs,
                peak_bytes=peak["reserved"],budget_bytes=peak["cap"],
                hf_score=evidence,delivery=delivery,drain=True,completed_ranks=ranks,transport_bitwise=pp,
                single_pp=pp,edge_checks=[[i,i+1,True] for i in ranks[:-1]],
                rates=[x["tokens_per_second"] for x in times["samples"]])
    return result,captures,case


def short_evidence(target,jobs,profile,*,authorized):
    from .t08_actors import read
    from .t08_review import folder,shortlist_report
    pp=len(profile["layer_counts"])>1
    case=jobs[0]["case"]
    tag="pp" if pp else "single"
    report=load(target/"report.json")
    from .t08_policy import require_panel
    require_panel(report,case)
    require(report["passed"] is True and pin(report)==pin(load(target/"numerical.json")),
            "missing short numerical evidence")
    shortlist_report(report,jobs)
    captures={}
    for role in ("teacher-ordinary","free-ordinary"):
        stats=report["pairs"][role]
        actual=report["physical"][tag][role]
        candidate=next(j for j in jobs if j["role"]==role and j["actor"]==tag)
        captures[role],physical=read(folder(target,candidate),candidate,authorized=authorized)
        require(pin(physical)==pin(actual),"foreign physical receipt")
        seen={x["name"] for r in actual["ranks"] for x in r["fusions"] if x["actual"]}
        require(seen==set(profile["fusions"]),"unobserved fusion selection")
        ranks=[r["rank"] for r in actual["ranks"]]
        require(ranks==list(range(len(profile["layer_counts"]))),"missing workers")
        if pp:
            require(stats["single_pp"]["bitwise"] and
                    [x[1:3] for x in report["edges"] if x[0]==role]==
                    [[i,i+1] for i in ranks[:-1]],"missing cut comparison")
        score=stats["hf_"+tag]
        if role=="teacher-ordinary":
            evidence=direct_score(case,score["rows"])
        else:
            require(score["service"]["eligible"] is True and score["passed"],"unqualified delivery")
            delivery=dict(service=score["service"],forks=score["divergences"],later=score["different_prefix"])
    return captures,evidence,delivery,ranks


def timing_evidence(target,jobs,*,authorized):
    from .t08_actors import read
    from .t08_review import folder,timing_job
    candidate=next(j for j in reversed(jobs) if j["role"]=="free-ordinary" and j["actor"] in ("pp","single"))
    caps,_=read(folder(target,candidate),candidate,authorized=authorized)
    service=timing_job(jobs,{candidate["actor"]:{candidate["role"]:caps}})
    del caps
    _,times=read(target/"timing",service,authorized=authorized,manifest=jobs[0]["reference_manifest"])
    require(pin(load(target/"report.json")["timing"])==pin(times) and
            len(times["warmups"])==PERFORMANCE["warmups"] and
            len(times["samples"])==PERFORMANCE["repetitions"],"wrong service or timing denominator")
    return service,times


def registry_entries(args):
    require(getattr(args,"registry",None) and getattr(args,"approval",None),
            "missing approved shortlist")
    registry=load(args.registry)
    require(pin(registry)==args.approval and registry["models"]==list(MODELS),"unapproved shortlist")
    entries={}
    roots=set()
    for trial in registry["trials"]:
        arm,names,depth=trial["arm"],trial["fusions"],trial["depth"]
        key=arm,tuple(names),depth
        require(arm in ARMS and type(depth) is int and depth in PERFORMANCE["depths"]
                and names==[n for n in FUSIONS if n in names] and (not names or arm=="D")
                and key not in entries and set(trial["runs"])==set(MODELS),"invalid or duplicate trial")
        for model,item in trial["runs"].items():
            require(all(type(item.get(k)) is str and item[k].strip() for k in ("out","checkpoint","permit","pin"))
                    and len(item["pin"])==64 and all(c in "0123456789abcdef" for c in item["pin"]),
                    "incomplete run registration")
            root=Path(item["out"]).resolve()
            require(root not in roots,"aliased trial output")
            roots.add(root)
            # A future trial need not have produced a single result yet.
            if (root/"profile.json").exists():
                declared=load(root/"profile.json")
                require((declared["model"],declared["arm"],declared["fusions"],declared["depth"])==
                        (model,arm,names,depth) and type(declared["depth"]) is int,"misregistered study")
                if (root/"manifest.json").exists():
                    require(pin(dict(profile=declared,manifest=load(root/"manifest.json")))==item["pin"],
                            "wrong registered study digest")
        entries[key]=trial["runs"]
    require(all((a,(),d) in entries for a in ARMS for d in PERFORMANCE["depths"]),
            "missing baseline or prefetch pair")
    return entries


def registered(args,profile):
    try:
        entries=registry_entries(args)
    except (ValueError,OSError,KeyError,TypeError) as e:
        _veto(args,profile,None,profile["model"],None,e)
    model=profile["model"]
    key=profile["arm"],tuple(profile["fusions"]),profile["depth"]
    require(key in entries and model in MODELS and type(profile["depth"]) is int,"unregistered trial")
    item=entries[key][model]
    require(item["pin"]==args.pin and all(Path(item[k]).resolve()==Path(getattr(args,k)).resolve()
            for k in ("out","checkpoint","permit")),"unregistered run")
    return entries


def peers(arm,names):
    return ["D"] if names else {"A":[],"B":["A"],"C":["A"],"D":["A","B","C"]}[arm]


def paired(case,caps,ref):
    from .t08_score import compare
    from .t08_review import conclusive
    from .practical_quality import quality
    results={}
    for role in ("teacher-ordinary","free-ordinary"):
        stats=compare(case,role,caps[role],ref[role],against="arm")
        results[role]=conclusive(case,role,stats,against="arm")
    return results


def checked_baselines(case,controls,arm,names):
    """A timed baseline must still pass its own same-depth numerical controls."""
    required=peers(arm,names)
    for trial in controls:
        for baseline in peers(trial,()):
            require(baseline in controls and
                    all(paired(case,controls[trial][1],controls[baseline][1]).values()),
                    "inconsistent timed comparison baseline")
    require(all(k in controls for k in required),"missing comparison baseline")
    return {k:controls[k] for k in required}


class DependencyError(ValueError):
    """A veto with an inspectable cause. It is never an elimination record."""

    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__("shortlist dependency " + json.dumps(receipt, sort_keys=True))


def _veto(args, profile, baseline, model, item, cause, *, loss=None, sibling=False):
    """Only record digests of registered public headers. Never persist credentials."""
    candidate = {k:profile[k] for k in ("model", "arm", "fusions", "depth")}
    path = [dict(candidate)]
    if not sibling and profile["fusions"] and baseline != "D":
        path.append(dict(candidate, fusions=[]))
    if baseline:
        path.append(dict(candidate, arm=baseline, model=model,
                         fusions=profile["fusions"] if sibling else []))
    artifacts = {}
    if item:
        root = Path(item["out"])
        for name in ("profile.json", "manifest.json", "identity.json", "summary.json",
                     "numerical-loss.json", "comparison-loss.json", "paired-stop.json"):
            source=root/name
            try:
                if source.is_file() and not source.is_symlink():
                    artifacts[name]=digest(source)
            except OSError:
                artifacts[name]=None
    if isinstance(cause, DependencyError):
        previous = cause.receipt
        path.extend(previous["path"][1:])
        artifacts.update(previous["evidence"])
        loss = previous["verified_loss"]
        cause = previous["cause"]
    receipt = dict(candidate=candidate, path=path, cause=str(cause),
                   status="blocked_by_dependency" if loss else "needs_evidence",
                   registry=getattr(args,"approval",None), registration=item["pin"] if item else None,
                   evidence=artifacts, verified_loss=loss, qualification=False,
                   launch_calls=getattr(args,"_t08_launches",0))
    raise DependencyError(receipt)


def required(arm, names):
    """Ordered transitive closure of peers. Each baseline is read once per gate."""
    result=[]
    def add(name):
        if name not in result:
            for previous in peers(name,()):
                add(previous)
            result.append(name)
    for name in peers(arm,names):
        add(name)
    return result


def bindings(controls):
    return {arm:proof for arm,(proof,_) in controls.items()}


def _origin(data, allocation, ident):
    return data["devices"]==allocation and all(pin(data[k])==pin(ident[k]) for k in
                                             ("environment","version","precision","wheel"))


def _bind_predecessors(record, arm, names, controls):
    expected={name:controls[name][0] for name in peers(arm,names)}
    require(pin(record.get("dependencies",{}))==pin(expected), "stale or replaced dependency evidence")


def _headers(item):
    """Additional invalidation only, never a substitute for a fresh raw review."""
    root=Path(item["out"])
    names=["profile.json","manifest.json","plan.json","identity.json","summary.json",
           "numerical-loss.json","comparison-loss.json","paired-stop.json"]
    names.extend(f.name for f in root.glob("*.certificate.json"))
    require(not any((root/n).is_symlink() for n in names), "linked comparison receipt")
    return {n:digest(root/n) for n in names if (root/n).is_file()}


def check_receipt(item, saved, *, contents):
    """Check immutable bytes, including a failed attempt without a success seal."""
    from .t08_campaign import members
    require(saved == _headers(item), "changed comparison evidence between gates")
    if not contents:
        return
    root=Path(item["out"])
    for name in saved:
        if name.endswith(".certificate.json") or name=="numerical-loss.json":
            receipt=load(root/name)
            require(members(root,root/receipt["attempt"])==receipt["files"],
                    "changed comparison member")
    require(saved==_headers(item),"comparison evidence changed during verification")


def check_sibling(args, profile):
    """Recheck the proof used for paired-stop after this family's terminal checks."""
    for model, item, saved in getattr(args, "_t08_sibling", ()):
        try:
            if saved is None:
                require(not any((Path(item["out"])/name).exists() for name in
                        ("numerical-loss.json", "comparison-loss.json")), "sibling status changed")
            else:
                check_receipt(item,saved,contents=True)
        except (OSError,ValueError,KeyError,TypeError) as e:
            _veto(args,profile,profile["arm"],model,item,e,sibling=True)


def check_sources(args, profile, *, contents=False):
    """Detect header replacement or a newly blocked family between launch gates."""
    for (arm,model),(item,saved) in getattr(args,"_t08_sources",{}).items():
        try:
            if saved is not None:
                check_receipt(item,saved,contents=contents)
        except (OSError, ValueError, KeyError, TypeError) as e:
            _veto(args,profile,arm,model,item,e)
        if saved is None:
            root=Path(item["out"])
            if any((root/name).exists() for name in
                   ("numerical-loss.json","comparison-loss.json","paired-stop.json")):
                # Adjudicate an actual marker before attributing any failure.
                dependencies(args,profile,load(args.out/"identity.json"),load(args.permit))
                _veto(args,profile,arm,model,item,"comparison family changed during execution")


def dependencies(args,profile,ident,grant):
    """Replay the enrolled model's required controls. Other families veto only on proof."""
    entries=registered(args,profile)
    model=profile["model"]
    arm,names,depth=profile["arm"],profile["fusions"],profile["depth"]
    lease=load(args.permit)
    require(pin(lease)==pin(grant)==ident["authorization"],"foreign comparison authorization")
    case=profile["cases"][0]
    allocation=pin(dict(devices=lease["devices"],ranks=lease["ranks"],node=lease["node"],auth=lease["authorization"]))
    controls={}
    watched={}
    for baseline in required(arm,names):
        runs=entries[baseline,(),depth]
        # Do not infer a loss from the existence of a marker. Replaying a
        # paired stop verifies its originating loss through sibling_loss.
        for family,entry in sorted(runs.items(),key=lambda p:p[0]!=model):
            root=Path(entry["out"])
            if family!=model and not any((root/n).exists() for n in
                    ("numerical-loss.json","comparison-loss.json","paired-stop.json")):
                watched[baseline,family]=(entry,None)
                continue
            try:
                start=_headers(entry)
                source=load(root/"profile.json")
                require((source["model"],source["arm"],source["fusions"],source["depth"])==(family,baseline,[],depth)
                        and type(source["depth"]) is int, "invalid dependency order")
                data,shape,record,ref,other=raw(args,entry,family)
                require(_origin(data,allocation,ident) and record["against"]==dict(arm=baseline,fusions=[])
                        and pin(load(root/"profile.json"))==pin(source),"foreign comparison baseline")
                require(start==_headers(entry),"comparison evidence changed during review")
                watched[baseline,family]=(entry,start)
                if family==model:
                    require(pin(shape)==pin(study_shape(profile,ident,load(args.out/"manifest.json"))),
                            "different comparison model, budget or split")
                if "loss" in record or "skipped" in record:
                    loss=record.get("loss") or record["skipped"]["proof"]
                    require(type(loss) is str and len(loss)==64 and all(c in "0123456789abcdef" for c in loss),
                            "unverified failed comparison")
                    _veto(args,profile,baseline,family,entry,"verified comparison loss",loss=loss)
                require(family==model and pin(case)==pin(other),"unresolved or different comparison")
                _bind_predecessors(record,baseline,(),controls)
                controls[baseline]=(pin(record),ref)
            except DependencyError as e:
                if e.receipt["candidate"]=={k:profile[k] for k in ("model","arm","fusions","depth")}:
                    raise
                _veto(args,profile,baseline,family,entry,e)
            except (ValueError,KeyError,TypeError,IndexError,OSError,RuntimeError) as e:
                _veto(args,profile,baseline,family,entry,e)
    try:
        verified=checked_baselines(case,controls,arm,names)
        args._t08_sources=watched
        return verified
    except (ValueError,KeyError,TypeError,IndexError) as e:
        _veto(args,profile,None,model,None,e)


def check_bindings(args,profile,saved,observed):
    """Use the prior receipt as a consistency constraint, never as a cache."""
    require(type(saved) is dict and type(observed) is dict, "invalid comparison receipts")
    if pin(saved)!=pin(observed):
        for name in peers(profile["arm"],profile["fusions"]):
            if saved.get(name)!=observed.get(name):
                entry=registered(args,profile)[name,(),profile["depth"]][profile["model"]]
                _veto(args,profile,name,profile["model"],entry,"stale or replaced dependency evidence")
        _veto(args,profile,None,profile["model"],None,"changed dependency set")


def before_timing(args,profile,ident,target,jobs):
    """Recheck registered same-depth controls before paying for long service."""
    from .t08_actors import read
    from .t08_review import folder
    lease=load(args.permit)
    verified=dependencies(args,profile,ident,lease)
    header=load(args.out/"000000.certificate.json")
    check_bindings(args, profile, header.get("dependencies", {}), bindings(verified))
    actor="pp" if len(profile["layer_counts"])>1 else "single"
    captures={j["role"]:read(folder(target,j),j,authorized=lease)[0] for j in jobs if j["actor"]==actor}
    controls={name:dict(results=paired(jobs[0]["case"],captures,ref),evidence=proof)
              for name,(proof,ref) in verified.items()}
    if not all(all(v["results"].values()) for v in controls.values()):
        return dict(controls=controls,identity=pin(ident),registry=args.approval,
                    previous=pin(load(args.out/"000000.certificate.json")))


def sibling_loss(args,profile,ident):
    """Only a replayed loss from the same registered trial can stop its sibling."""
    entries=registered(args,profile)
    runs=entries[profile["arm"],tuple(profile["fusions"]),profile["depth"]]
    args._t08_sibling=[]
    for model,item in runs.items():
        if model==profile["model"]:
            continue
        root=Path(item["out"])
        if not any((root/name).exists() for name in ("numerical-loss.json","comparison-loss.json")):
            args._t08_sibling.append((model,item,None))
            continue
        try:
            snapshot=_headers(item)
            data,_,record,_,_=raw(args,item,model)
            check_receipt(item,snapshot,contents=False)
            args._t08_sibling.append((model,item,snapshot))
        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as e:
            _veto(args,profile,profile["arm"],model,item,e,sibling=True)
        grant=load(args.permit)
        require(pin(grant)==ident["authorization"] and "loss" in record and type(record["loss"]) is str
                and len(record["loss"])==64 and record["against"]==dict(arm=profile["arm"],fusions=profile["fusions"]) and
                data["devices"]==pin(dict(devices=grant["devices"],ranks=grant["ranks"],
                                         node=grant["node"],auth=grant["authorization"])) and
                all(pin(data[k])==pin(ident[k]) for k in ("environment","version","precision","wheel")),
                "inconsistent sibling loss")
        return dict(model=model,proof=record["loss"],reason="other family failed this trial")


def freeze(args):
    panel={}
    shapes={}
    base=None
    watched=[]
    registered_runs=registry_entries(args)
    for key,runs in registered_runs.items():
        panel[key]={}
        for m in MODELS:
            watched.append((runs[m],_headers(runs[m])))
            data,shape,result,caps,case=raw(args,runs[m],m)
            if base is None:
                base=data
            require(pin(base)==pin(data) and pin(shapes.setdefault(m,shape))==pin(shape) and
                    result["against"]==dict(arm=key[0],fusions=list(key[1])) and
                    load(Path(runs[m]["out"])/"profile.json")["depth"]==key[2],
                    "changed version, device, inputs, split, model or arm")
            panel[key][m]=(result,caps,case)
    def current():
        require(registered_runs==registry_entries(args),"registration changed during panel review")
        for item,saved in watched:
            check_receipt(item,saved,contents=True)
    current()
    decision=decide(panel,shapes,base,args.approval)
    current()
    return decision


def decide(panel,shapes,base,approval):
    require(set(shapes)==set(MODELS) and all((a,(),d) in panel for a in ARMS for d in PERFORMANCE["depths"]),
            "incomplete comparison panel")
    # Check the complete denominator before processing any winner or loss.
    # A terminal row on a dependent arm cannot launder a failed prerequisite.
    for (arm,names,depth),models in panel.items():
        require(arm in ARMS and type(depth) is int and depth in PERFORMANCE["depths"]
                and names==tuple(n for n in FUSIONS if n in names) and (not names or arm=="D")
                and set(models)==set(MODELS), "unregistered comparison axis or missing family")
        for a in required(arm,names):
            require(all(not {"loss","skipped"}.intersection(row)
                        for row,_,_ in panel[a,(),depth].values()),
                    "failed comparison baseline needs independent adjudication")
        for record,_,_ in models.values():
            if {"loss","skipped"}.intersection(record):
                kind="loss" if "loss" in record else "skipped"
                require(set(record)=={"against","costs","seals",kind},
                        "timed or ambiguous terminal comparison")
                proof=record[kind] if kind=="loss" else record[kind]["proof"]
                require(type(proof) is str and len(proof)==64 and all(c in "0123456789abcdef" for c in proof),
                        "invalid comparison loss proof")
    identity=dict(base,layer_counts={m:s["layers"] for m,s in shapes.items()},case_suite=pin(shapes))
    trials=[]
    ledger=[]
    for (arm,names,depth),models in panel.items():
        records={}
        eligible=True
        for m,(record,caps,case) in models.items():
            record=dict(record)
            records[m]=record
            require(record["against"]==dict(arm=arm,fusions=list(names)),"wrong comparison arm")
            if "skipped" in record:
                stop=record["skipped"]
                require(stop["model"] in models and stop["model"]!=m
                        and stop["proof"]==models[stop["model"]][0].get("loss"),
                        "missing paired loss")
                eligible=False
                continue
            if "loss" in record:
                eligible=False
                continue
            require(len(record["rates"])==PERFORMANCE["repetitions"],"wrong timed sample count")
            results={}
            _bind_predecessors(record,arm,names,{a:(pin(panel[a,(),depth][m][0]),None)
                                                for a in peers(arm,names)})
            for a in peers(arm,names):
                other,ref,other_case=panel[a,(),depth][m]
                require(pin(case)==pin(other_case),"different control workload")
                results[a]=paired(case,caps,ref)
            if names:
                record["d_hf_score"]=panel["D",(),depth][m][0]["hf_score"]
            record["controls"]=results
            record["paired"]=all(all(v.values()) for v in results.values())
            require(record["paired"],"timed evidence contradicts the same-depth numerical gate")
        trial=dict(identity,arm=arm,fusions=list(names),depth=depth,models=records)
        ledger.append(dict(arm=arm,fusions=list(names),depth=depth,eligible=eligible,proof=pin(trial)))
        if eligible:
            from .t08_protocol import eligible as check
            check(trial,identity)
            trials.append(trial)
    return dict(choose(trials,identity),shapes=shapes,context=base,approval=approval,
                scope="T08_SHORTLIST",trials=ledger,qualification=False)


def verify_decision(computed,decision):
    require(pin(computed)==pin(decision),"selection differs from full paired replay")


def approve(args,decision):
    require(getattr(args,"registry",None) and getattr(args,"approval",None),
            "independent registry and approval required")
    verify_decision(freeze(args),decision)


def main():
    from .t08_campaign import atomic
    p=argparse.ArgumentParser(allow_abbrev=False)
    for key in ("registry","out","root","kit"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--approval",required=True)
    a=p.parse_args()
    decision=freeze(a)
    atomic(a.out,decision)
    print(pin(decision))


if __name__=="__main__":
    main()
