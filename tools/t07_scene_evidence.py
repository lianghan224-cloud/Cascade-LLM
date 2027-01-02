"""Reconcile G5 workloads with validated per-layer dispatch and page events."""
from .practical_campaign import GROUPS, digest, load
from .practical_device import require
from .t06_gemm_proof import _schedule
from .t07_selection import selection, digest as fingerprint


def cancellation(events, steps):
    """Link the interrupted owner's last fenced access to the actual new generation and consumer.

    The common lifecycle verifier has already replayed every stream and ownership fence.
    A freed page need not go to the newly admitted owner. Keep those two observations separate.
    """
    from .practical_lifecycle import _page
    old = {}
    retired = {}
    changed = {}
    for e in events:
        name=e["name"]
        seq=e["sequence"]
        if name in ("kv_write","kv_last_read"):
            for row in e["pages"]:
                page=_page(row)
                if page[3]==1:
                    require(e["tick"]<2 and page not in retired, "cancelled owner retained its page")
                    old[page]=seq
                if page in changed and name=="kv_write":
                    proof=changed[page]
                    require(seq>proof["allocate"] and e["tick"]>=2 and page[3] in steps[e["tick"]]["owners"],
                            "replacement page used before generation change")
                    proof.setdefault("first_write",seq)
        elif name=="kv_release" and e["owner_id"]==1:
            page=_page(e)
            require(page in old and page not in retired and seq>old[page],"missing last use before release")
            retired[page]=seq
        elif name=="kv_allocate":
            page=_page(e)
            for previous,release in retired.items():
                if previous[:2]==page[:2] and previous[2]+1==page[2]:
                    require(page[3]!=1 and seq>release and page not in changed,"stale page after cancellation")
                    changed[page]=dict(page_id=page[1], old_owner=previous[3], new_owner=page[3],
                                       old_generation=previous[2],new_generation=page[2],
                                       last_use=old[previous],release=release,allocate=seq)
    require(old.keys()==retired.keys() and changed and all("first_write" in x for x in changed.values()),
            "no physical generation reuse after original cancellation")
    require(len(steps)>2 and 1 in steps[1]["owners"] and all(1 not in s["owners"] for s in steps[2:])
            and any(7 in s["owners"] for s in steps[2:]), "replacement admission or cancellation lost")
    return list(changed.values())


def _widths(step,layers):
    """The preceding Kineto and operand checks bind the records to real CUDA calls."""
    per_layer=[[] for _ in range(layers)]
    for op in step["operands"]:
        owners=op["owner_ids"]
        require(op["owners"]==owners and op["verified"] is True
                and op["batch_size"]==len(owners)==op["qkv"][0][0] and 0<=op["layer"]<layers,
                "unverified physical group")
        per_layer[op["layer"]].append(owners)
    require(per_layer and all(gs==per_layer[0] for gs in per_layer)
            and sorted(k for g in per_layer[0] for k in g)==sorted(step["owners"]),
            "incomplete or inconsistent owner restoration")
    return per_layer[0]


def witness(case, entry, role, doc):
    expected = _schedule(case,role)
    steps = doc["steps"]
    scene = case["case_id"]
    serial = role in ("serial","serial2")
    linear,attention,_,_=selection(entry)
    grouped = attention=="bucketed_sdpa"
    decode,common,actual = [], [], []
    require(doc["role"]==role and len(steps)==len(expected)>0,"incomplete formal schedule")
    for tick,(step,planned) in enumerate(zip(steps,expected,strict=True)):
        owners = step["owners"]
        require(step["tick"]==tick and step["phase"]==planned.phase and owners==list(planned.owners)
                and step["labels"]==[case["requests"][i-1]["id"] for i in owners]
                and step["q_lengths"]==list(planned.lengths) and step["start_positions"]==list(planned.starts),
                "changed physical owners, ordering or positions")
        groups = _widths(step,doc["layers"]) if grouped else [[k] for k in owners]
        if step["phase"]=="decode":
            decode.append(len(owners))
            actual.extend(map(len,groups))
            if len(owners)>1 and (scene!="late" or set(owners)=={1,3}):
                common.append(tick)
                if grouped and scene in ("late","wide5","wide7","reorder7"):
                    require(groups==[owners],"expected one real joint Decode group on every layer")
        elif scene=="mixed1025" and not serial:
            require(tick==0 and step["q_lengths"]==[1025,17] and sorted(groups)==[[1],[2]],
                    "missing 1025+17 common Prefill and two independent attention groups")
    result=dict(steps=len(steps),decode_widths=sorted(set(decode)),physical_decode_widths=sorted(set(actual)),
                joint_decode_ticks=common,linear=linear,attention=attention)
    if serial:
        require(set(actual)=={1} and set(decode)=={1}, "serial arm became batched")
        return result
    if scene=="dynamic":
        result["page_reuse"]=cancellation(doc["events"],steps)
        require(any(8 in steps[t]["owners"] for t in common), "late replacement never joined Decode")
    if scene=="late":
        prior=sum(s["phase"]=="decode" and s["owners"]==[1] for s in steps[:34])
        require(prior==32 and steps[34]["owners"]==[3] and common==[36,37,38,39],
                "late owner never joined established Decode")
        result["prior_decode"]=prior
    if scene in ("wide5","wide7","reorder7"):
        width=case["limits"]["max_batch_requests"]
        require(decode==list(range(width,0,-1)), "missing shrinking physical work")
    return result


def validate(formal, panel, proof, plans):
    case,entry=load(panel/"case.json"),load(panel/"entry.json")
    result={}
    for group,roles in GROUPS.items():
        for role in roles:
            path=formal/group/(role+".device.json")
            receipt=proof["roles"][role]
            require(digest(path)==receipt["device_sha256"], "device evidence changed after Kineto review")
            data=load(path)
            w=witness(case,entry,role,data)
            physical=receipt["physical"]
            compute=receipt["physical_compute"]
            require(fingerprint(data["gemm_plan"])==plans[role]["sha256"]
                    and w["steps"]==plans[role]["steps"] and data["physical_compute"]==compute
                    and set(compute["fusions"])==set(entry["native"]["fusions"])
                    and compute["mode"]==w["linear"] and compute["attention"]==w["attention"]
                    and compute["prefetch_depth"]==2 and compute["linear_kernels"]>=compute["linear_calls"]>0
                    and max(w["physical_decode_widths"])==physical["decode"]["physical_width"]
                    and max(w["decode_widths"])==physical["decode"]["max_scheduled_requests"],
                    "physical and scheduled maxima differ from observed kernels")
            result[role]=dict(w,device_sha256=receipt["device_sha256"],
                              trace_sha256=receipt["trace_sha256"],peak=receipt["peak"],compute=compute)
    return result


def compare(left,right):
    """Pair teacher rows by logical request and position, never by scheduler ordinal."""
    import torch
    from .practical_pair import compare_rows
    actors,refs,reports,cases=[],[],[],[]
    for root in (left,right):
        report=load(root/"score"/"report.json")
        path=root/"teacher"/"teacher.pt"
        raw=root/"hf"/"raw.pt"
        require(digest(path)==report["captures"]["teacher"]["digest"] and
                digest(raw)==report["hf_raw_sha256"], "changed paired captures")
        actor=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        hf=torch.load(raw,map_location="cpu",weights_only=True,mmap=True)
        require(hf["run_id"]==report["hf_run"] and hf["arm"]=="hf","unbound independent HF")
        cases.append(hf["identity"]["case"])
        actors.append(actor["raw"])
        refs.append({k:r["logits"] for k,r in hf["data"]["teacher"].items()})
        reports.append(report)
    pair=tuple(r["case_id"] for r in reports)
    requests=cases[0]["requests"]
    require(pair in (("whole","p128"), ("wide7","reorder7")) and
            cases[1]["requests"]==(requests[::-1] if pair[0]=="wide7" else requests)
            and all(reports[0][k]==reports[1][k] for k in ("commit_tree","checkpoint","card","profile"))
            and reports[0]["hf_run"]!=reports[1]["hf_run"], "foreign or duplicated paired run")
    result=dict(cases=list(pair))
    for name,values in (("hf",refs), ("native",actors)):
        summary,rows=compare_rows(requests,*values)
        if name=="hf":
            require(summary["different_rows"]==0 and summary["rows"]>0,"independent HF changed across paired inputs")
        result[name]=dict(rows=summary["rows"],different_rows=summary["different_rows"],
                          changed_top1=sum(r["whole_top1"]!=r["p128_top1"] for r in rows),
                          max_abs=max(r["max_abs"] for r in rows))
    for role in ("free","free-ordinary"):
        a,b=(r["natural_by_role"][role] for r in reports)
        require(a.keys()==b.keys() and all(a[k]["hf_tokens"]==b[k]["hf_tokens"] for k in a),
                "independent HF trajectory changed after reordering")
        changed=sorted(k for k in a if a[k]["candidate_tokens"]!=b[k]["candidate_tokens"])
        require(pair[0]!="wide7" or not changed, "delivery changed after owner reordering")
        result[role]=dict(changed_owners=changed)
    return result
