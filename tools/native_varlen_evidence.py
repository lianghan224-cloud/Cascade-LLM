"""Fail-closed evidence comparator for explicit Native varlen research service."""
from collections import Counter, defaultdict

from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP
from layer_streaming.attention.paged.native_varlen_research import NAME, PREFILL, TICK


def positive(x):
    return type(x) is int and x > 0


def scenario(spec, *, vocab=None):
    if type(spec) is not dict or set(spec)!={"requests","max_new_tokens"}:
        raise ValueError("exact requests and max_new_tokens required")
    req, count = spec["requests"], spec["max_new_tokens"]
    if not isinstance(req,list) or len(req)<2 or not positive(count) or count<len(req)+5:
        raise ValueError("need at least two owners and enough Decode steps for join and cancellation")
    seen=set(); ids=[]; late=False; cancelled=[]
    for r in req:
        if type(r) is not dict or set(r)!={"id","prompt","join","cancel"}:
            raise ValueError("invalid request schema")
        rid, p=r["id"],r["prompt"]
        if (not positive(rid) or rid in seen or (ids and rid<=ids[-1])
                or not isinstance(p,list) or not p or any(type(t) is not int or t<0 or (vocab is not None and t>=vocab) for t in p)
                or type(r["cancel"]) is not bool or r["join"] not in ("initial","late")
                or (late and r["join"]!="late")):
            raise ValueError("invalid ordered HTTP owner, prompt or arrival")
        ids.append(rid);seen.add(rid);late |= r["join"]=="late"
        if r["cancel"]: cancelled.append(rid)
    if req[0]["join"]!="initial" or not late or len(cancelled)!=1 or len({len(r["prompt"]) for r in req})<2:
        raise ValueError("require unequal prompts, live arrival and one cancellation")
    return req,count


def owners(req):
    stride=1+max(r["id"] for r in req)
    return {r["id"]+i*stride:(name,j) for i,name in enumerate(("serial","burst","live")) for j,r in enumerate(req)}


def check_call_ledger(calls, events, layers, *, require_cuda=True):
    if not positive(layers) or not calls or not events: raise ValueError("missing calls or layers")
    ids=set(); seen=set()
    for e in events:
        tick,layer=e.get("work_item"),e.get("layer")
        if type(tick) is not int or not 0<=tick<len(calls) or type(layer) is not int or not 0<=layer<layers or (tick,layer) in seen:
            raise ValueError("duplicate or unbound layer execution")
        seen.add((tick,layer));call=calls[tick];width=len(call["request_ids"])
        phase="decode" if call["phase"]=="decode" else "full_prefill"
        provider=NAME if phase=="decode" else PREFILL
        fence=e.get("completion_fence_id")
        if (not isinstance(fence,str) or not fence or fence=="unavailable" or fence in ids
                or e.get("status")!="completed" or (require_cuda and e.get("cuda_event") is not True)
                or e.get("fallback") is not False or e.get("unresolved_error") is not False
                or e.get("engine_invoked") is not True or e.get("route_result")!="engine_returned"
                or e.get("execution_path")!="paged_dispatcher" or e.get("workload")!=phase
                or e.get("request_ids")!=call["request_ids"] or e.get("engine")!=provider
                or e.get("dispatcher_backend")!=provider or e.get("dispatcher_selected")!=provider):
            raise ValueError("wrong owner, missing/duplicate CUDA completion, failed/fallback or incorrect physical route")
        ids.add(fence)
        b=e.get("native_phase_binding")
        if (not isinstance(b,(list,tuple)) or len(b)!=13 or b[:2]!=[NAME,provider]
                or b[2]!=("native_decode" if phase=="decode" else "configured_prefill") or b[3] is not False
                or (require_cuda and b[4]!="cuda_event") or b[5:8]!=[provider,provider,"decode" if phase=="decode" else "prefill"]
                or type(b[8]) is not int or b[8]!=width):
            raise ValueError("provider/operator receipt mismatches scheduler")
        if phase=="decode" and (b[9:13]!=[TICK,VARLEN_OP,width,1] or type(b[11]) is not int or type(b[12]) is not int):
            raise ValueError("wrong physical varlen op/tick/call count")
    if len(seen)!=layers*len(calls):raise ValueError("missing layer execution")
    for call in calls:
        ops=call.get("aten_ops",{})
        if type(ops) is not dict or any(not positive(n) for n in ops.values()):
            raise ValueError("malformed physical ATen trace")
        if call["phase"]=="decode":
            if ops!={VARLEN_OP:layers}:raise ValueError("actual ATen trace differs from varlen contract")
        elif (len(call["request_ids"])!=1 or len({k for k in ops if k!=VARLEN_OP})!=1
                or any(k not in {VARLEN_OP,"aten::_scaled_dot_product_flash_attention","aten::_scaled_dot_product_efficient_attention",
                                 "aten::_scaled_dot_product_attention_math","aten::_scaled_dot_product_cudnn_attention"} for k in ops)
                or sum(v for k,v in ops.items() if k!=VARLEN_OP)!=layers):
            raise ValueError("unexpected concrete Gather Prefill SDPA operations")
    return Counter((("decode" if c["phase"]=="decode" else "full_prefill"),len(c["request_ids"])) for c in calls)


def compare_capture(spec, calls, events, transitions, responses, raw_rows, hf_rows, layers, *, require_cuda=True):
    import torch
    from tools.qualify_generic_decode import bitwise_equal
    req,count=scenario(spec); mapping=owners(req);n=len(req)
    if set(responses)!=set(mapping) or set(raw_rows)!=set(mapping) or len(hf_rows)!=n:raise ValueError("missing HTTP or raw evidence")
    if type(transitions) is not dict or set(transitions)!={"join_before","cancel_before","cancel_request_id"}:
        raise ValueError("missing temporal evidence")
    join,cut,victim=(transitions[k] for k in ("join_before","cancel_before","cancel_request_id"))
    if not (positive(join) and positive(cut) and join<cut<len(calls)
            and victim in mapping and mapping[victim][0]=="live" and req[mapping[victim][1]]["cancel"]):
        raise ValueError("invalid join/cancel boundary")
    owner_generations={};seen_generation_ids={};ran=defaultdict(list); witnesses=set(); ordered_groups=[];before=set();after=set();post=False
    for idx,c in enumerate(calls):
        ids=c["request_ids"];phase=c["phase"]
        if (not isinstance(ids,list) or not ids or any(type(r) is not int or r not in mapping for r in ids) or len(ids)!=len(set(ids))
                or phase not in ("prefill","decode")
                or any(not isinstance(c.get(k),list) or len(c[k])!=len(ids) for k in ("lengths","positions","input_ids","generations"))):
            raise ValueError("malformed work item or owner")
        group=mapping[ids[0]][0]
        if any(mapping[r][0]!=group for r in ids) or (group=="serial" and len(ids)!=1):
            raise ValueError("cross-cohort or nonserial request")
        ordered_groups.append(group)
        if group=="live":
            if idx<join and any(req[mapping[r][1]]["join"]=="late" for r in ids):raise ValueError("late request appeared before admission")
            if idx>=cut and victim in ids:raise ValueError("removed owner replayed")
            if phase=="decode":
                if idx<join: before.update(ids)
                elif idx<cut and any(req[mapping[r][1]]["join"]=="late" for r in ids):after.update(ids)
                elif idx>=cut:post=True
        if phase=="decode" and group=="burst":witnesses.add(len(ids))
        for j,r in enumerate(ids):
            sample=mapping[r][1]; prompt=req[sample]["prompt"];step=len(ran[r]);gen=c["generations"][j]
            if not isinstance(gen,(tuple,list)) or len(gen)!=2 or any(type(v) is not int for v in gen):
                raise ValueError("missing work-item owner/version")
            if (r in owner_generations and (gen[0]!=owner_generations[r][0] or gen[1]<owner_generations[r][1])
                    or seen_generation_ids.get(gen[0],r)!=r):
                raise ValueError("changed or aliased live allocation identity")
            owner_generations[r]=gen;seen_generation_ids[gen[0]]=r
            expected=prompt if step==0 else [hf_rows[sample]["token_ids"][step-1]] if step<count else None
            start=0 if step==0 else len(prompt)+step-1
            if (phase!=("prefill" if step==0 else "decode") or not expected or c["input_ids"][j]!=expected or
                    type(c["lengths"][j]) is not int or c["lengths"][j]!=len(expected)
                    or c["positions"][j]!=list(range(start,start+len(expected)))):
                raise ValueError("wrong actual ragged tokens/positions/phase")
            ran[r].append(idx)
    cohorts=[g for i,g in enumerate(ordered_groups) if i==0 or g!=ordered_groups[i-1]]
    if cohorts!=["serial","burst","live"] or n not in witnesses or not(before&after) or not post:
        raise ValueError("actual full width, join with still-running owner, or post-cancel progress absent")
    counts=check_call_ledger(calls,events,layers,require_cuda=require_cuda)
    for rid,(group,sample) in mapping.items():
        response=responses[rid]; rows=raw_rows[rid]
        ref=hf_rows[sample];t=len(ran[rid]);want="cancelled" if rid==victim else "finished"
        if (response.get("status")!=want or response.get("request_id")!=rid or response.get("sample_id")!=sample
                or len(rows)!=t or t<1 or (rid!=victim and t!=count) or (rid==victim and t>=count)):
            raise ValueError("wrong HTTP terminal state or missing raw rows")
        x=torch.stack(rows); y=ref["logits"][:t]
        serial=torch.stack(raw_rows[req[sample]["id"]])[:t]
        if (x.ndim!=2 or y.shape!=x.shape or x.shape[-1]<10 or x.dtype!=torch.float32 or y.dtype!=x.dtype
                or not bool(torch.isfinite(x).all() and torch.isfinite(y).all())
                or not bool(((x-y).abs()<=.05+.05*y.abs()).all()) or not bitwise_equal(x,serial)
                or not torch.equal(x.topk(10).indices,y.topk(10).indices)
                or not torch.equal(x.argsort(dim=-1,descending=True,stable=True)[:,:10],y.argsort(dim=-1,descending=True,stable=True)[:,:10])
                or x.argmax(-1).tolist()!=ref["token_ids"][:t] or response["token_ids"]!=ref["token_ids"][:t]):
            raise ValueError("strict per-request HF numeric, greedy delivery or B1 gate failed")
    return {"completed_layer_calls":sum(counts.values())*layers,"observed_burst_widths":sorted(witnesses),
            "cancelled_request_id":victim,"strict_selected_full_vocab_rows":sum(map(len,raw_rows.values()))}
