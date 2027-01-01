"""Four orthogonal G4 controls. No numerical release verdict is issued here."""
from pathlib import Path
import json

from .practical_device import require
from .practical_bench import read,sha

ARMS = {"A":("requestwise","requestwise"),
        "B":("packed_live_rows","requestwise"),
        "C":("requestwise","bucketed_sdpa"),
        "D":("packed_live_rows","bucketed_sdpa")}
PAIRS = ("AB","AC","BD","CD","AD")


def contract():
    return {label:dict(linear=linear,attention=attention) for label,(linear,attention) in ARMS.items()}


def derive(entry):
    native=entry["native"]
    require(entry["profile"]=="native_practical_sdpa" and "attention_mode" not in native,
            "G4 must start with the frozen requestwise entry")
    return dict(entry,native=dict(native,attention_mode="bucketed_sdpa"))


def plan_comparison(suite,panels):
    from .practical_diagnostic_plan import check_panel,native_bound,rank_plan,G4
    result={}
    for model,scene in G4:
        frozen=panels[model+"/"+scene]
        case,entry,config=check_panel(suite/model/scene,model,scene,"sm89")
        rows={}
        for label,(linear,attention) in ARMS.items():
            cfg=derive(entry) if attention=="bucketed_sdpa" else entry
            plan=native_bound(case,cfg,config)
            service=rank_plan(cfg,Path(cfg["checkpoint"]),plan,packed=linear=="packed_live_rows")
            budget=service["ranks"][0]["streaming_budget"]
            require(service["lm_head"]==frozen["service"]["lm_head"] and
                    service["kv"]==frozen["service"]["kv"] and service["scheduler"]==frozen["service"]["scheduler"]
                    and (label!="A" or service==frozen["service"]), "comparison changed controls")
            # The probe retains the BF16 pre-write history for this one diagnostic.
            h,kv,d=plan["geometry"]
            need=4*kv*d*plan["layers"]*sum(len(r["prompt_ids"])+len(r["forced_ids"]) for r in case["requests"])
            from .t06_gemm_proof import plan_for_case,plan_receipt
            from .practical_diagnostic_plan import digest_value
            proof=plan_receipt(plan_for_case(cfg,case,role="g4",mode=linear,budget=budget))
            rows[label]=dict(linear=linear,attention=attention,provider=plan,budget=budget,
                gemm_sha256=digest_value(proof),
                lm_head=service["lm_head"],probe_history_bytes=need if label in ("C","D") else 0,
                diagnostic_allowance_bytes=max(512<<20,2*need))
        result[model]=rows
    return result


def review_step(doc,step,trace,card):
    from .t05_capture import read_step
    shapes,leaves,parents,proof=read_step(trace,step,layers=doc["layers"],pid=doc["binding"]["pid"],
        card=card,geometry=doc["geometry"],mode=doc["attention_mode"])
    require(step["leaf_events"]==leaves and step["sdpa_events"]==parents and step["device_activity"]==proof
            and step["aten_linear_shapes"]==[[list(a),list(b)] for a,b in shapes]
            and step["peak_reserved"]>=step["peak_allocated"]>0, "changed physical dispatch evidence")


def check_workspace(step, geometry):
    from layer_streaming.attention.paged.reference import _gather_sdpa_workspace_breakdown
    q, n = step["input_lengths"], step["sequence_lengths"]
    h, kv, d = geometry
    expected = _gather_sdpa_workspace_breakdown(
        batch_size=len(q), max_sequence_length=max(n), max_query_length=max(q),
        total_query_tokens=sum(q), num_query_heads=h, num_kv_heads=kv,
        head_dim=d, dtype_bytes=2, packed_tokens=sum(q),
        explicit_mask=any(1 < a < b for a,b in zip(q,n,strict=True)))["total_bytes"]
    require(type(step["requestwise_workspace"]) is int and step["requestwise_workspace"] == expected > 0,
            "mismatched requestwise workspace")


def activity(doc):
    from .release_d2_routes import validate_comparison
    validate_comparison(doc)
    result={}
    h,kv,d=doc["geometry"]
    for phase in ("prefill","decode"):
        steps=[s for s in doc["steps"] if s["phase"]==phase]
        calls=[op for s in steps for op in s["operands"]]
        widths=[x["qkv"][0][0] for x in calls]
        lengths=[(q,n) for s in steps for q,n in zip(s["input_lengths"],s["sequence_lengths"],strict=True)]
        logical=doc["layers"]*h*sum(q*n for q,n in lengths)
        valid=logical-doc["layers"]*h*sum(q*(q-1)//2 for q,_ in lengths)
        actual=sum(q[0]*q[1]*q[2]*k[2] for q,k,_ in (x["qkv"] for x in calls))
        qpad=sum(x["qkv"][0][0]*x["qkv"][0][2] for x in calls)-doc["layers"]*sum(q for q,n in lengths)
        kpad=sum(x["qkv"][1][0]*x["qkv"][1][2] for x in calls)-doc["layers"]*sum(n for q,n in lengths)
        grouped=doc["attention_mode"]=="bucketed_sdpa"
        if grouped:
            require(max(widths)>1 and len(widths)<len(lengths)*doc["layers"],
                    "no physical multi-request attention in "+phase)
        else:
            for s in steps:
                check_workspace(s, doc["geometry"])
        # Old Gather uses cat + repeat_interleave and an explicit boolean
        # suffix mask only for a nontrivial partial prompt.
        result[phase]=dict(logical_widths=[len(x["owners"]) for x in steps],physical_widths=widths,
            operator_calls=len(calls),valid_score_elements=valid,logical_score_elements=logical,
            physical_score_elements=actual,extra_score_elements=actual-logical,
            extra_fraction=(actual-logical)/logical,q_padding_tokens=qpad,kv_padding_tokens=kpad,
            kv_gather_bytes=4*kv*d*sum(x["qkv"][1][0]*x["qkv"][1][2] for x in calls),
            gqa_expansion_bytes=4*h*d*sum(x["qkv"][1][0]*x["qkv"][1][2] for x in calls)
                if not grouped or h!=kv else 0,
            mask_bytes=sum(x["mask_bytes"] for x in calls) if grouped else
                       doc["layers"]*sum(q*n for q,n in lengths if 1<q<n),
            workspace_bound_bytes=max(x["workspace_bytes"] for x in calls) if grouped else
                                  max(s["requestwise_workspace"] for s in steps),
            peak_allocated=max(s["peak_allocated"] for s in steps),peak_reserved=max(s["peak_reserved"] for s in steps),
            h2d_bytes=sum(e["nbytes"] for s in steps for e in s["device_activity"]["h2d"]),
            kernels=sorted({item["name"] for s in steps for op in s["device_activity"]["operations"] for item in op["kernels"]}))
    return result


def _timing(doc,phase):
    steps=[s for s in doc["steps"] if s["phase"]==phase]
    obs=doc["attention"][phase]
    return dict(work_items=len(steps), wall_ms=sum(s["wall_ms"] for s in steps),
                stream_ms=sum(s["stream_ms"] for s in steps),
                h2d_sum_us=sum(e["us"] for s in steps for e in s["device_activity"]["h2d"]),
                h2d_bytes=obs["h2d_bytes"],peak_allocated=obs["peak_allocated"],
                peak_reserved=obs["peak_reserved"],sdpa_calls=obs["operator_calls"],
                projections=sum(e["name"]=="dense_gemm" and e["phase"]==phase for e in doc["events"]))


def compare(captures, *, fusion=None):
    from .r6_diagnostic import layout,variants
    arms,pairs,_=layout(fusion)
    groups=variants(fusion)
    from .practical_score import aggregate,measure
    import torch
    results={}
    previous=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for pair in pairs:
            left,right=pair
            if right not in captures:
                continue
            a,x=captures[left]
            b,y=captures[right]
            require(x.keys()==y.keys()=={(rid,i) for rid in range(1,4) for i in range(4)},"wrong G4 denominator")
            def common(doc):
                identity=dict(doc["identity"])
                identity.pop("plan_sha256",None)
                identity["native"]={k:v for k,v in identity["native"].items() if k!="attention_mode"}
                return identity
            require(common(a)==common(b) and a["storage"]==b["storage"],"G4 changed model or runtime")
            for l,r in zip(a["steps"],b["steps"],strict=True):
                require(all(l[k]==r[k] for k in ("phase","owners","positions","submitted","q_lengths",
                       "selected_rows","sequence_lengths")), "different G4 input or schedule")
                if arms[left][1]==arms[right][1]:
                    require(l["operands"]==r["operands"] and l["leaf_events"]==r["leaf_events"],
                            "different attention geometry with the same mode")
                if groups:
                    require(a["matmul_policy"]==b["matmul_policy"],"BF16 reduction policy changed between arms")
                    require(a["fusion_names"]==groups[left] and b["fusion_names"]==groups[right],
                            "fusion comparison labels changed")
                    # Both the baseline and trial are independently bound to the
                    # same logical projections by validate_gemm_shapes.
                    if not {"qkv","gate_up","final_head"}.intersection(groups[right]):
                        require(l["aten_linear_shapes"]==r["aten_linear_shapes"],"unexpected projection changes")
                elif arms[left][0]==arms[right][0]:
                    require(l["aten_linear_shapes"]==r["aten_linear_shapes"],"changed projection geometry")
            if groups:
                layers=a["layers"]*len(a["steps"])
                expected=7-2*("qkv" in groups[right])-("gate_up" in groups[right])
                require(a["gemm"]["transformer_calls"]==7*layers
                        and b["gemm"]["transformer_calls"]==expected*layers
                        and a["gemm"]["head_calls"]==b["gemm"]["head_calls"]>0,
                        "unexpected R6 physical count")
            if arms[left][0]!=arms[right][0]:
                require(all(a["gemm"][n]>b["gemm"][n]>0 for n in ("transformer_calls","head_calls")),
                        "absent packed projections")
            rows,phases=[],{}
            for phase in ("prefill","decode"):
                values=[]
                for rid,index in sorted(x):
                    if (phase=="prefill")!=(index==0):
                        continue
                    diff=measure(y[rid,index],x[rid,index])
                    values.append(diff)
                    rec=dict(diff,phase=phase,owner=rid,output_index=index)
                    rec["left_token"]=rec.pop("hf")
                    rec["right_token"]=rec.pop("candidate")
                    rows.append(rec)
                stats=aggregate(values)
                stats["mean_kl_left_to_right_nats"]=stats.pop("mean_kl_hf_to_cascade_nats")
                if groups:
                    base,trial=(_timing(t,phase) for t in (a,b))
                    require(all(v>0 for t in (base,trial) for v in t.values()),"empty phase performance sample")
                    stats["diagnostic"]=dict(scope="PROFILED_TEACHER_SINGLE_RUN",control=base,variant=trial,
                        ratio_variant_over_control={k:trial[k]/v for k,v in base.items()})
                phases[phase]=stats
            results[pair]=dict(passed=all(s["practical_pass"] for s in phases.values()),rows=rows,phases=phases)
    finally:
        torch.set_num_threads(previous)
    return dict(passed=set(results)==set(pairs) and all(x["passed"] for x in results.values()),pairs=results)


def compare_hf(case, teacher, doc, outputs):
    """Score compact p128 outputs at their absolute teacher-forced HF positions."""
    import torch
    from .practical_cuda_capture import _hash_rows
    from .practical_score import aggregate, measure
    from .release_d2_evidence import case_check
    from .t06_gemm_proof import _same
    vocab = doc["vocab_size"]
    requests = case_check(case, vocab)
    require(case["case_id"] == "p128" and [len(r["prompt_ids"]) for r in requests] == [127,128,129]
            and all(len(r["forced_ids"]) == 3 for r in requests)
            and teacher.keys() == {r["id"] for r in requests}, "incomplete HF p128 owners")
    wanted = {(i,j) for i in range(1,4) for j in range(4)}
    require(type(outputs) is dict and outputs.keys() == wanted and all(
            type(k) is tuple and all(type(i) is int for i in k) for k in outputs),
            "missing or extra candidate owner/position")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        by_owner = {}
        for owner, req in enumerate(requests,1):
            name = req["id"]
            ref = teacher[name]
            prefix = req["prompt_ids"] + req["forced_ids"]
            require(_same(ref["inputs"], prefix) and _same(ref["positions"], list(range(len(prefix))))
                    and ref["stop"] == "fixed_trajectory"
                    and type(ref["logits"]) is torch.Tensor and ref["logits"].shape == (len(prefix),vocab)
                    and ref["logits"].device.type == "cpu" and ref["logits"].dtype == torch.float32
                    and torch.isfinite(ref["logits"]).all()
                    and _same(ref["tokens"], ref["logits"][-4:].argmax(-1).tolist()),
                    "wrong HF prefix, position, vocabulary or teacher output")
            by_owner[owner] = (name, len(req["prompt_ids"]), prefix)
        seen, offsets = set(), dict.fromkeys(by_owner,0)
        for step in doc["steps"]:
            ids = step["owners"]
            require(ids and len(set(ids)) == len(ids) and all(type(i) is int and i in by_owner for i in ids),
                    "invalid p128 owner")
            selected, emitted, hashes = [], [], []
            for owner, length, start, positions, submitted in zip(
                    ids,step["q_lengths"],step["start_positions"],step["positions"],step["submitted"],strict=True):
                name, prompt, prefix = by_owner[owner]
                require(type(start) is int and offsets[owner] == start and type(length) is int and length > 0,
                        "duplicate or non-contiguous candidate input")
                end = start + length
                require(end <= len(prefix) and _same(positions, list(range(start,end)))
                        and _same(submitted, prefix[start:end])
                        and (step["phase"] == "prefill" if end <= prompt else
                             step["phase"] == "decode" and length == 1),
                        "candidate does not use the same teacher prefix or position")
                offsets[owner] = end
                token = None
                if end >= prompt:
                    key = owner, end-prompt
                    require(key in outputs and key not in seen, "missing or repeated p128 output")
                    seen.add(key)
                    selected.append(key)
                    row = outputs[key]
                    require(type(row) is torch.Tensor and row.shape == (vocab,) and row.dtype == torch.float32
                            and row.device.type == "cpu" and torch.isfinite(row).all(),
                            "non-finite or truncated candidate vocabulary")
                    hashes.extend(_hash_rows(row[None]))
                    token = int(row.argmax())
                emitted.append((owner,token))
            require(_same(selected,step["selected_rows"]) and _same(emitted,step["emitted"])
                    and hashes == step["selected_sha256"], "swapped or misaligned candidate rows")
        require(seen == wanted and all(offsets[i] == len(prefix) for i,(_,_,prefix) in by_owner.items()),
                "incomplete teacher-forced output coverage")
        phases, rows = {}, []
        for phase, denominator in (("prefill",3), ("decode",9)):
            values = []
            for owner, index in sorted(wanted):
                if (index == 0) != (phase == "prefill"):
                    continue
                name, prompt, _ = by_owner[owner]
                position = prompt - 1 + index
                value = measure(outputs[owner,index], teacher[name]["logits"][position])
                values.append(value)
                rows.append(dict(owner=owner, request_id=name, output_index=index, position=position,
                                 phase=phase, **value))
            require(len(values) == denominator, "wrong direct HF phase denominator")
            phases[phase] = aggregate(values)
        return dict(rows=rows, phases=phases, passed=all(v["practical_pass"] for v in phases.values()))
    finally:
        torch.set_num_threads(previous)
