"""Replay per-owner PP evidence against independent HF and one-rank observations."""
import argparse
from itertools import accumulate
import json
from pathlib import Path

import torch

from .practical_device import require
from .practical_launch import digest, load, save
from .practical_quality import quality
from .practical_score import aggregate, check_reference, measure, same
from .release_d2_evidence import case_check
from .t06_gemm_proof import _schedule
from .t07_scenes import ROLES
from .t07_selection import digest as pin
from .t08_policy import VERSION, decision, panel


def tensor(path):
    require(path.is_file() and not path.is_symlink(),"unbound tensor")
    t = torch.load(path, map_location="cpu",weights_only=True)
    require(type(t) is torch.Tensor and torch.isfinite(t).all().item(),"invalid observations")
    return t


def indexed(rows, event):
    selected = [r for r in rows if r["event"]==event]
    by_id = {r["microbatch"]:r for r in selected}
    require(len(by_id)==len(selected),"duplicate "+event)
    return by_id


def extract(directory, case, role, counts, vocab, *, transport=True, joint=False):
    req=case_check(case,vocab)
    out={r["id"]:{} for r in req}
    owner_epoch={}
    logs=[]
    for rank in range(len(counts)):
        path=directory/f"rank-{rank}.jsonl"
        log=[json.loads(x) for x in path.read_text().splitlines()]
        require(log and all(x["rank"]==rank for x in log),"misattributed rank")
        logs.append(log)
    summary=load(directory/"result.json")
    require(summary["drained"] is True and {r["session"] for log in logs for r in log}=={summary["session"]},
            "mixed session or incomplete drain")
    for log in logs:
        drains=[r for r in log if r["event"]=="drained"]
        require(len(drains)==1 and drains[0]["owners"]==0 and drains[0]["free_pages"]==drains[0]["page_count"]
                and all(r["event"] not in ("quarantined","isolation_required") for r in log),"undrained rank")
    if transport and len(logs)>1:
        require(len({log[0]["pid"] for log in logs})==len(counts),"single process cannot prove transport")
    stages=[indexed(log,"stage_done") for log in logs]
    commits=indexed(logs[0],"commit")
    submissions=indexed(logs[0],"inputs")
    ticks=_schedule(case,role)
    if joint:
        # Admission may issue more than one independent ticket per tick. Derive
        # token slices from immutable inputs, never from candidate submissions.
        from types import SimpleNamespace
        limits=case["limits"]
        cursor=dict.fromkeys(range(1,len(req)+1),0)
        active={}
        ticks=[]
        for mb in sorted(commits):
            row=commits[mb]
            keys=row["ids"]
            step=row["step"]
            used=active.setdefault(step,set())
            require(0<len(keys)<=limits["max_batch_requests"] and not used.intersection(keys)
                    and len(keys)==len(set(keys)) and sum(row["lengths"])<=limits["max_batch_tokens"],
                    "invalid concurrent owners or budget")
            used.update(keys)
            tokens=[]
            for k,start,size in zip(keys,row["starts"],row["lengths"],strict=True):
                r=req[k-1]
                prompt=r["prompt_ids"]
                phase="prefill" if start<len(prompt) else "decode"
                require(start==cursor[k] and r.get("admit_tick",0)<=step<r.get("cancel_tick",step+1)
                        and phase==row["phase"] and 0<size<=(min(len(prompt)-start,limits["prefill_chunk_tokens"])
                        if phase=="prefill" else 1),"invalid concurrent progress")
                cursor[k]+=size
                tokens.append((prompt+r["forced_ids"])[start:start+size])
                require(len(tokens[-1])==size,"out-of-bounds trajectory")
            ticks.append(SimpleNamespace(owners=keys,starts=row["starts"],lengths=row["lengths"],
                                         phase=row["phase"],tokens=tokens))
        require(all(cursor[k]==len(r["prompt_ids"])+len(r["forced_ids"]) or "cancel_tick" in r
                    for k,r in enumerate(req,1)),"truncated concurrent trajectory")
    require(len(commits)==len(ticks) and all(set(s)==set(commits) for s in [*stages,submissions]),
            "missing worker or commit")
    ends=list(accumulate(counts))
    expected_tokens={}
    for mb,t in zip(sorted(commits),ticks,strict=True):
        c=commits[mb]
        valid=[end-1 for end,k,n,start in zip(accumulate(t.lengths),t.owners,t.lengths,t.starts)
               if start+n>=len(req[k-1]["prompt_ids"])]
        picked=valid if role.endswith("-ordinary") else list(range(sum(t.lengths)))
        attrs=dict(ids=list(t.owners),starts=list(t.starts),lengths=list(t.lengths),
                   phase=t.phase,head_rows=picked,input_end_rows=[n-1 for n in accumulate(t.lengths)],
                   valid_rows=valid)
        require(c["delivered_rows"]==valid and len(c["tokens"])==len(t.owners),"invalid output commit")
        for rank,stage in enumerate(stages):
            row=stage[mb]
            require(all(row[k]==c[k]==v for k,v in attrs.items()) and row["epochs"]==c["epochs"]
                    and row["step"]==c["step"] and row["layer_start"]==ends[rank]-counts[rank]
                    and row["layer_stop"]==ends[rank] and row["kv_lengths"]==[s+n for s,n in zip(t.starts,t.lengths)],
                    "layer span, row order, position or KV progress")
            if rank and transport:
                send=tensor(directory/f"activation-{rank-1}-{mb}-send.pt")
                recv=tensor(directory/f"activation-{rank}-{mb}-recv.pt")
                require(same(send,recv) and send.shape[-2]==sum(t.lengths),"non-bitwise activation")
        name=f"logits-{mb}.pt"
        require(stages[-1][mb]["logits_file"]==name,"unbound last-stage projection")
        logits=tensor(directory/name)
        require(logits.shape==(len(picked),vocab) and logits.dtype==torch.float32,"truncated vocabulary")
        coords=[]
        for i,(k,start,length,epoch,submitted) in enumerate(zip(t.owners,t.starts,t.lengths,c["epochs"],
                                                                 submissions[mb]["tokens"],strict=True)):
            r=req[k-1]
            p=len(r["prompt_ids"])
            require(type(epoch) is int and epoch>0 and owner_epoch.setdefault(k,epoch)==epoch,"stale generation")
            expected=list(t.tokens[i])
            if role.startswith("free") and start>=p:
                expected=[int(out[r["id"]][start-1].argmax())]
            require(submitted==expected,"different input prefix")
            coords.extend((k,pos) for pos in range(start,start+length))
            if start+length<p:
                require(c["tokens"][i] is None,"early delivery")
        for idx,x in zip(picked,logits,strict=True):
            k,pos=coords[idx]
            r=req[k-1]
            rows=out[r["id"]]
            require(pos not in rows,"duplicate owner row")
            rows[pos]=x
            if idx in valid:
                token=int(x.argmax())
                require(c["tokens"][t.owners.index(k)]==token,"delivery differs from greedy logits")
                expected_tokens[k,owner_epoch[k],pos,mb]=token
    events=[e for e in logs[0] if e["event"]=="token"]
    require(len(events)==len(expected_tokens) and
            {(e["id"],e["epoch"],e["position"],e["microbatch"]):e["token"] for e in events}==expected_tokens,
            "missing or duplicate delivered token")
    records=summary["requests"]
    require(len(records)==len(req) and {r["id"] for r in records}==set(range(1,len(req)+1)),
            "missing or repeated terminal result")
    for record in records:
        rid=record["id"]
        owner=req[rid-1]
        tokens=[tok for (k,_,_,_),tok in expected_tokens.items() if k==rid]
        require(tokens==record["tokens"] and record["epoch"]==owner_epoch.get(rid)
                and record["status"]==("cancelled" if owner.get("cancel_tick") is not None
                  and not role.startswith("serial") else "finished"),"terminal outcome disagrees with commits")
    return out


def coverage(case,role):
    seen={}
    for t in _schedule(case,role):
        for k,start,n in zip(t.owners,t.starts,t.lengths):
            seen[k]=start+n
    return seen


def compare(case,role,candidate,reference,*,exact=False,against="Hf"):
    """Reference is on the left of KL. Stop separately at each pair's first fork."""
    req=case["requests"]
    require(role in ROLES and type(exact) is bool and len(candidate)==len(req)
            and set(candidate)==set(reference)=={r["id"] for r in req},"incomplete request set")
    vocab=None
    forks={}
    rows=[]
    later=[]
    deliveries={}
    seen=coverage(case,role)
    for k,r in enumerate(req,1):
        key=r["id"]
        p=len(r["prompt_ids"])
        n=seen.get(k,0)
        first=p-1 if role.endswith("-ordinary") else 0
        positions=set(range(first,n))
        left,right=reference[key],candidate[key]
        total=p+len(r["forced_ids"])
        require(all(type(i) is int for table in (left,right) for i in table)
                and set(right)==positions and positions<=set(left)
                and any(set(left)==set(range(start,stop)) for start in {0,first} for stop in {n,total}),
                "incomplete score denominator")
        for table in (left,right):
            for tensor_row in table.values():
                if vocab is None:
                    vocab=tensor_row.numel()
                require(tensor_row.shape==(vocab,) and tensor_row.dtype==torch.float32
                        and tensor_row.device.type=="cpu" and torch.isfinite(tensor_row).all(),
                        "invalid reference or candidate logits")
        fork=None
        delivered=[]
        for i in sorted(positions):
            x,y=right[i],left[i]
            require(torch.isfinite(x).all() and torch.isfinite(y).all(),"nonfinite score input")
            if fork is not None and role.startswith("free"):
                later.append([key,i])
                continue
            v=dict(measure(x,y,evidence=True),policy=VERSION)
            phase="prefill" if i<p else "decode"
            rows.append(dict(owner=key,position=i,phase=phase,**v))
            if i>=p-1:
                winner=v["hf"]
                other=y.clone()
                other[winner]=-torch.inf
                second=int(other.argmax())
                top,alternate,chosen=map(float,(y[winner],y[second],y[v["candidate"]]))
                delivered.append(dict(generated_index=i-p+1,position=i,phase=phase,hf_second=second,
                        hf_top_logit=top,hf_second_logit=alternate,hf_candidate_logit=chosen,
                        hf_top2_gap=top-alternate,hf_candidate_gap=top-chosen,**v))
                if fork is None and v["candidate"]!=winner:
                    fork=i-p+1
        forks[key]=fork
        if role=="free-ordinary":
            total=p+len(r["forced_ids"])
            reference_end=max(left,default=-1)+1
            # HF includes the cancelled tail. A paired candidate does not.
            if reference_end==total or (reference_end==n and n<total):
                deliveries[key]=dict(prompt_length=p,stop="finished" if n==total else "cancelled",
                    hf_stop="max_new_tokens_eos_disabled",same_prefix_rows=n if fork is None else p+fork,
                    first_divergent_generated_index=fork, deliveries=delivered,
                    candidate_tokens=[int(right[i].argmax()) for i in range(p-1,n)],
                    hf_tokens=[int(left[i].argmax()) for i in range(p-1,reference_end)])
    summary=summary_evidence(rows,later,forks,exact)
    extra={}
    service=None
    if role=="free-ordinary":
        # Cancelled candidate-to-candidate controls have no HF tail. No
        # invented delivery can qualify them. HF service is checked separately.
        complete=all(len(deliveries[r["id"]]["hf_tokens"])==1+len(r["forced_ids"]) for r in req)
        if complete:
            service=quality(deliveries,{r["id"] for r in req})
            extra["service"]=service
        else:
            require(against in {"cut","single","diagnostic","scene"} and
                    all("cancel_tick" in r or len(deliveries[r["id"]]["hf_tokens"])==1+len(r["forced_ids"])
                        for r in req),"incomplete ordinary service reference")
    verdict=decision(rows,role=role,reference=against,exact=exact,case_sha256=pin(case),
                     service=service,different_prefix=later)
    return dict(rows=rows,divergences=forks,different_prefix=later,deliveries=deliveries,
                r7=verdict,passed=verdict["passed"],**extra,**summary)


def summary_evidence(rows,later,forks,exact):
    """Rebuild historical diagnostics from the actual same-prefix rows."""
    stats={}
    for phase in ("prefill","decode"):
        values=[r for r in rows if r["phase"]==phase]
        if values:
            stats[phase]=aggregate(values)
    markers={"bitwise":lambda r:not r["bitwise"],"element":lambda r:r["outside"],
             "ranking":lambda r:not r["ordered_top10"] or not r["stable_top10"]}
    first={k:next(([r["owner"],r["position"]] for r in rows if f(r)),None) for k,f in markers.items()}
    practical=len(stats)==2 and all(s["practical_pass"] for s in stats.values())
    bitwise=first["bitwise"] is None and not later
    return dict(phases=stats,first=first,practical=practical,bitwise=bitwise,
                strict=bitwise and len(stats)==2 and all(s["strict_pass"] for s in stats.values())
                and all(x is None for x in forks.values()),
                legacy_passed=practical and (not exact or bitwise))


def replay_comparison(case,role,value,*,reference,exact):
    """Reconstruct position coverage, including cancellations and post-fork exclusions."""
    from .t08_policy import row_check
    rows=value["rows"]
    for row in rows:
        row_check(row)
    spec={r["id"]:r for r in case["requests"]}
    require(len(spec)==len(case["requests"]) and spec.keys()==value["divergences"].keys(),
            "inconsistent score owners")
    ends=coverage(case,role)
    ordinary=role.endswith("-ordinary")
    free=role.startswith("free")
    grouped={owner:[] for owner in spec}
    for row in rows:
        require(row["owner"] in grouped,"unexpected score owner")
        grouped[row["owner"]].append(row)
    expected=[]
    later=[]
    forks={}
    complete=True
    for k,(key,r) in enumerate(spec.items(),1):
        p=len(r["prompt_ids"])
        n=ends.get(k,0)
        mismatch=next((row["position"]-p+1 for row in grouped[key]
                       if row["position"]>=p-1 and row["candidate"]!=row["hf"]),None)
        forks[key]=mismatch
        stop=p+mismatch if free and mismatch is not None else n
        expected.extend((key,i,"prefill" if i<p else "decode")
                        for i in range(p-1 if ordinary else 0,stop))
        later.extend([key,i] for i in range(stop,n))
        if role=="free-ordinary":
            trajectory=value["deliveries"][key]
            total=p+len(r["forced_ids"])
            size=len(trajectory["hf_tokens"])
            require(trajectory["prompt_length"]==p and len(trajectory["candidate_tokens"])==max(0,n-p+1)
                    and trajectory["stop"]==("finished" if n==total else "cancelled")
                    and (size==total-p+1 or (reference in {"single","diagnostic","scene","cut"}
                         and n<total and size==max(0,n-p+1))),"invalid ordinary trajectory")
            complete &= size==total-p+1
            require(len(trajectory["deliveries"])==len(grouped[key]),"short delivery record")
            for raw,receipt in zip(grouped[key],trajectory["deliveries"],strict=True):
                require(pin(raw)==pin({f:key if f=="owner" else receipt.get(f) for f in raw}),
                        "unbound delivery")
    require(pin(expected)==pin([(r["owner"],r["position"],r["phase"]) for r in rows])
            and pin(forks)==pin(value["divergences"]) and pin(later)==pin(value["different_prefix"]),
            "incomplete same-prefix evidence")
    diagnostics=summary_evidence(rows,later,forks,exact)
    require(pin(diagnostics)==pin({k:value.get(k) for k in diagnostics}),"inconsistent complete score")
    service=None
    if role=="free-ordinary":
        require(value["deliveries"].keys()==spec.keys(),"unregistered ordinary delivery")
        if complete:
            service=quality(value["deliveries"],spec)
    else:
        require(value["deliveries"]=={},"unexpected delivery records")
    require(pin(service)==pin(value.get("service")),"inconsistent service eligibility")
    gate=decision(rows,role=role,reference=reference,exact=exact,case_sha256=pin(case),
                  service=service,different_prefix=later)
    require(pin(gate)==pin(value.get("r7")) and value["passed"] is gate["passed"],"wrong comparison verdict")
    return gate


def score(case,hf,single,pp,vocab,*,exact):
    specs={r["id"]:r for r in case_check(case,vocab)}
    check_reference(hf,specs,vocab)
    require(set(single)==set(ROLES),"need six roles per path")
    return score_roles(case,hf,single,pp,exact=exact)


def score_roles(case,hf,single,pp,*,exact):
    """Score just the registered roles. Full and diagnostic scopes never alias."""
    require(exact is True or (exact is False and pp is None),"single/PP must use exact controls")
    roles=sorted(single)
    require(bool(roles) and set(roles)<=set(ROLES) and (pp is None or set(pp)==set(single)),
            "inconsistent role inventory")
    paths={"single":single}
    if pp is not None:
        paths["pp"]=pp
    pairs={}
    for role in roles:
        mode="free" if role.startswith("free") else "teacher"
        ref={k:dict(enumerate(row["logits"])) for k,row in hf[mode].items()}
        pairs[role]={"hf_"+name:compare(case,role,cap[role],ref) for name,cap in paths.items()}
        if pp is not None:
            pairs[role]["single_pp"]=compare(case,role,pp[role],single[role],exact=exact,against="single")
    controls={}
    for name,caps in paths.items():
        comparisons={}
        if "serial" in caps:
            if "serial2" in caps:
                comparisons["repeat"]=compare(case,"serial2",caps["serial2"],caps["serial"],
                                              exact=True,against="serial")
            if "teacher" in caps:
                comparisons["batch"]=compare(case,"teacher",caps["teacher"],caps["serial"],against="serial")
        def differences(key):
            return [[v["owner"],v["position"]] for v in comparisons.get(key,{}).get("rows",[])
                    if not v["bitwise"]]
        projections={}
        different={}
        for r in ("teacher","free"):
            role=r+"-ordinary"
            if role in caps and r in caps:
                key="projection_"+r
                path=compare(case,role,caps[role],caps[r],against="diagnostic")
                comparisons[key]=path
                projections[r]=differences(key)
                different[r]=path["different_prefix"]
        controls[name]=dict(repeats=differences("repeat"),batch=differences("batch"),
                            projection=projections,different_prefix=different,comparisons=comparisons)
    full=set(single)==set(ROLES)
    gate=panel(case,pairs,controls,full=full)
    return dict(scope="NUMERICAL_ONLY" if full else "NUMERICAL_SUBSET",qualification=False,
                case=case["case_id"],controls=controls,pairs=pairs,r7=gate,
                strict=all(x["strict"] for row in pairs.values() for x in row.values())
                and all(not c["batch"] and not c["repeats"] and not any(c["projection"].values()) for c in controls.values()),
                passed=gate["passed"])


def main():
    ap=argparse.ArgumentParser()
    for name in ("case","hf","single","pp","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--layers",type=int,nargs="+",required=True)
    ap.add_argument("--vocab",type=int,required=True)
    a=ap.parse_args()
    case=load(a.case)
    hf=torch.load(a.hf,weights_only=True,map_location="cpu")
    paths=[{role:extract(root/role, case,role,layers,a.vocab) for role in ROLES}
           for root,layers in ((a.single,[sum(a.layers)]),(a.pp,a.layers))]
    result=score(case,hf,*paths,a.vocab,exact=True)
    save(a.out,dict(result,case_sha256=digest(a.case),hf_sha256=digest(a.hf)))
    from .t08_policy import require_panel
    require_panel(result,case)


if __name__=="__main__":
    main()
