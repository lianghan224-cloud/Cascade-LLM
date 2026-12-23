"""Freeze parameterized release cases. No GPU execution or qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import random

SEED = 20261222
GATES = {
    "practical": {"top1_min": .99, "top5_mean_min": .98, "kl_mean_max": .001,
                  "cosine_each_min": .995, "independent_repeat_bitwise": True},
    "strict": {"atol": .05, "rtol": .05, "ordered_top10_native": True,
               "ordered_top10_stable": True, "greedy_equal": True},
    "stress": {"hours": 8, "completed": 1000, "drain_interval_seconds": 3600,
               "growth_fraction_max": .05, "growth_floor_bytes": 64 << 20},
    "performance": {"warmup": 2, "paired_rounds": 3, "throughput_regression_max": .05,
                    "ttft_regression_max": .10, "tpot_regression_max": .10,
                    "gain_median_min": .10, "each_pair_positive": True,
                    "p95_min_completed": 100},
}


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def positive(*values):
    if any(type(value) is not int or value<=0 for value in values):
        raise ValueError("expected positive integer bounds")


def requests(vocab, lengths, forced, seed):
    positive(vocab, *lengths, *forced)
    if vocab<10 or len(lengths)!=len(forced):
        raise ValueError("invalid full-vocabulary fixture")
    rng=random.Random(seed)
    return [{"id":f"s{i}","prompt_ids":[rng.randrange(vocab) for _ in range(p)],
             "forced_ids":[rng.randrange(vocab) for _ in range(f)],"admit_tick":0}
            for i,(p,f) in enumerate(zip(lengths,forced))]


def limits(width, active, chunk, total, page, ctx):
    positive(width,active,chunk,total,page,ctx)
    if width>active or max(width,chunk)>total or total>width*chunk or chunk>ctx:
        raise ValueError("inconsistent step, active, context or token budget")
    return {"max_active":active,"max_batch_requests":width,"max_batch_tokens":total,
            "prefill_chunk_tokens":chunk,"page_size":page,"max_context_tokens":ctx,
            "page_count":active*((ctx+page-1)//page)+2}


def case(name, panel, req, lim, assertions):
    if any(len(r["prompt_ids"])+len(r["forced_ids"])+1>lim["max_context_tokens"] for r in req):
        raise ValueError("prompt plus generated reservation exceeds context")
    return {"schema":"cascade.d2.case.v1","case_id":name,"panel":panel,
            "requests":req,"limits":lim,"assertions":assertions}

def freeze_matrix(*, geometry, vocab, model_context, target_sm, max_active,
                  max_width, page_size, max_context, max_chunk, max_batch_tokens,
                  workspace_bytes, seed=SEED, include_fa2=False, probe_widths=()):
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan
    positive(model_context,max_context,max_width,vocab,workspace_bytes)
    if max_context>model_context:
        raise ValueError("scope exceeds model context")
    lim=limits(max_width,max_active,max_chunk,max_batch_tokens,page_size,max_context)
    plan=NativeVarlenResearchPlan(target=AttentionTarget(target_sm),device_index=0,
        geometry=tuple(geometry),page_size=page_size,max_batch_requests=max_width,
        max_visible_length=max_context,max_prefill_tokens=max_chunk,
        max_prefill_batch_tokens=max_batch_tokens,workspace_bytes=workspace_bytes)
    registry=plan.registry()
    plan.resolve_service(registry)
    h,k,d=geometry
    scope={"target_sm":target_sm,"geometry":list(geometry),"dtype":"bf16",
           "geometry_class":"MHA" if h==k else "MQA" if k==1 else "GQA",
           "model_context":model_context,"max_context":max_context,"vocab_size":vocab,
           "limits":lim,"decode_workspace_bytes":workspace_bytes,
           "status":"PLAN_ONLY_NOT_QUALIFIED"}
    out,unavailable=[],[]
    primary=requests(vocab,[16]*8,[32]*8,seed)
    positive(*probe_widths)
    if len(set(probe_widths))!=len(probe_widths): raise ValueError("duplicate probe width")
    # Keep historical panels intact; add representative/boundary points of THIS declared domain.
    # Same planner is used for odd or previously unseen widths, never another width-specific executor.
    representative={1,min(2,max_width),(1+max_width)//2,max(1,max_width-1),max_width}
    selected=sorted({1,3,4,5,*representative,*probe_widths})
    scope["width_probes"]={"capability_representatives":sorted(representative),
                           "additional_explicit":list(probe_widths),"selected":selected}
    for n in selected:
        if n>max_width:
            unavailable.append({"id":f"width-{n}","expected":"REJECT_OR_QUEUE","reason":"OUTSIDE_SCOPE"})
            continue
        chunk=min(max_chunk,16)
        total=min(max_batch_tokens,n*chunk)
        if max_context<49 or total<max(n,chunk):
            unavailable.append({"id":f"primary-N{n}","reason":"INSUFFICIENT_SCOPE","expected":"NOT_RUN"})
            continue
        cur=limits(n,max_active,chunk,total,page_size,max_context)
        out.append(case(f"primary-N{n}","primary",primary,cur,{"required_widths":[n] if n<=8 else []}))
        if n>8:
            rq=requests(vocab,[16]*n,[8]*n,seed+1+n)
            out.append(case(f"width-N{n}","boundary",rq,cur,{"required_widths":[n]}))
    if max_active>=6 and max_width>=4 and max_chunk>=15 and max_batch_tokens>=24 and max_context>=35:
        cur=limits(4,6,15,24,page_size,max_context)
        rq=requests(vocab,[16,9,18,3,12,15],[8]*6,seed+101)
        out.append(case("a2-active6-step4-chunk15-total24","boundary",rq,cur,
                        {"required_widths":[4],"require_multi_prefill":True,"require_chunked_prefill":True,
                         "require_q1_suffix":True,"require_cross_page":page_size<=24,
                         "max_consecutive_prefills":2}))
    else:
        unavailable.append({"id":"a2-active6-step4-chunk15-total24",
                            "reason":"EXACT_REQUIRED_SCOPE_NOT_ADMITTED","expected":"NOT_RUN"})

    visible_lengths={page_size-1,page_size,page_size+1,63,64,65,max_context,max_context+1}
    if max_context>=2048:
        visible_lengths.update(range(2047,2052))
    boundaries=[]
    for v in sorted(x for x in visible_lengths if x>=1):
        operator_ok=2<=v<=max_context
        service_ok=operator_ok and v+1<=max_context
        boundaries.append({"visible_tokens":v,"prompt_tokens":max(0,v-1),
            "decode_input_tokens":1,"max_new_tokens":2,"reservation_tokens":v+1,
            "last_page_valid":(v-1)%page_size+1,
            "physical_operator_expected":"ACCEPT" if operator_ok else "REJECT",
            "service_expected":"ACCEPT" if service_ok else "REJECT",
            "require_fragmented_physical_pages":v>page_size,"require_causal_mask":True,
            "GPU":"NOT_RUN"})
        if service_ok:
            q=min(max_chunk,max(1,v-1))
            cur=limits(1,1,q,q,page_size,max_context)
            rq=requests(vocab,[v-1],[1],seed+v+1000)
            out.append(case(f"visible-{v}","boundary",rq,cur,
                       {"required_widths":[1],"require_cross_page":v>page_size}))
    outside={"requested_width":max_width+1,"expected":"REJECT_OR_QUEUE",
             "maximum_physical_width":max_width,"GPU":"NOT_RUN"}
    fa2={"enabled":bool(include_fa2),"status":"DEFERRED_NOT_CLAIMED","GPU":"NOT_RUN"}
    if include_fa2:
        if target_sm!="sm86":
            fa2.update(status="REJECT_UNSUPPORTED_TARGET",reason="direct paged FA2 SM86 bound")
        else:
            from layer_streaming.attention.paged.flash2_physical import Flash2PagedResearchPlan
            try:
                leaf=Flash2PagedResearchPlan(0,tuple(geometry),page_size,max_width,
                                             max_context,max_chunk,workspace_bytes)
                leaf.registry()
            except (ValueError,RuntimeError) as error:
                fa2.update(status="REJECT_UNSUPPORTED_PLAN",reason=str(error))
            else:
                fa2.update(status="PLAN_ONLY_NOT_QUALIFIED",operator_call_width=1,
                           layout="HND physical page view",
                           software_workspace_bound=leaf.workspace_bound(max_width,max_chunk,max_context))
    performance=[]
    for length in (128,2048):
        actual=min(length,max_context-64)
        for n in sorted({1,max_width,min(3,max_width),*(n for n in probe_widths if n<=max_width)}):
            desc={"id":f"performance-L{length}-N{n}","requested_prompt_tokens":length,
                  "actual_prompt_tokens":actual if actual>=1 else None,"generated_tokens":64,
                  "simultaneous_requests":n,"warmup_rounds":2,"paired_rounds":3,
                  "status":"NOT_RUN" if actual>=1 else "NOT_RUN_SCOPE_TOO_SMALL",
                  "length_reduced":actual!=length,"requires_external_matched_baseline":True,
                  "requires_actual_weight_bytes_gt_vram":True}
            if actual>=1:
                rows=requests(vocab,[actual]*n,[1]*n,seed+10000+length+n)
                desc["workload"]={"schema":"cascade.d3.workload.v1","requests":[
                    {"id":r["id"],"input_ids":r["prompt_ids"],"max_new_tokens":64} for r in rows]}
            performance.append(desc)
    return {"schema":"cascade.acceptance.matrix.v1","scope":scope,"gates":GATES,
            "cases":out,"unavailable":unavailable,"attention_boundaries":boundaries,
            "width_overflow":outside,"fa2":fa2,"performance":performance,
            "fixture_origin":"seeded token IDs, not a natural-language quality dataset",
            "seed":seed,"GPU":"NOT_RUN","production_qualification":"NOT_QUALIFIED"}

def add_live_case(matrix):
    scope=matrix["scope"]
    lim=scope["limits"]
    if lim["max_batch_requests"]<3 or scope["max_context"]<18:
        matrix["unavailable"].append({"id":"live-join-cancel","reason":"INSUFFICIENT_SCOPE","expected":"NOT_RUN"})
        return
    n=min(5,lim["max_batch_requests"])
    chunk=1
    cur=limits(n,max(n,min(lim["max_active"],n+1)),chunk,n,lim["page_size"],scope["max_context"])
    req=requests(scope["vocab_size"],[1]*n,[16]*n,matrix["seed"]+201)
    req[-1]["admit_tick"]=2
    req[-1]["cancel_tick"]=6
    matrix["cases"].append(case("live-join-cancel","boundary",req,cur,
        {"required_widths":[n],"require_live_join":True,"require_post_cancel":True,
         "max_consecutive_prefills":2}))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--target-sm",required=True)
    for name in ("max-active","max-width","page-size","max-context","max-chunk",
                 "max-batch-tokens","workspace-mib"):
        p.add_argument("--"+name,type=int,required=True)
    p.add_argument("--include-fa2",action="store_true")
    p.add_argument("--probe-width",type=int,action="append",default=[],help="additional explicit D2/D3 width (repeatable); out-of-domain is recorded, never admitted")
    a=p.parse_args(argv)
    from layer_streaming.model_registry import resolve_model
    from layer_streaming.model_config import load_local_model_config, check_entry_discovery
    from tools.qwen4_artifact_identity import sha256
    from tools.qualify_generic_decode import source_id
    cp=a.checkpoint.resolve(strict=True)
    spec=resolve_model(cp); config=load_local_model_config(cp); check_entry_discovery(cp,spec,config)
    geom=spec.adapter().build_geometry(config)
    model_context=getattr(config,"max_position_embeddings",None)
    if type(model_context) is not int or model_context<1:
        p.error("missing explicit model context")
    matrix=freeze_matrix(geometry=(geom.num_attention_heads,geom.num_key_value_heads,geom.head_dim),
       vocab=config.vocab_size,model_context=model_context,target_sm=a.target_sm,max_active=a.max_active,
       max_width=a.max_width,page_size=a.page_size,max_context=a.max_context,max_chunk=a.max_chunk,
       max_batch_tokens=a.max_batch_tokens,workspace_bytes=a.workspace_mib<<20,include_fa2=a.include_fa2,probe_widths=a.probe_width)
    add_live_case(matrix)
    names=("config.json","model.safetensors.index.json","tokenizer.json","tokenizer_config.json",
           "special_tokens_map.json","tokenizer.model","generation_config.json","vocab.json","merges.txt")
    identity={name:sha256(cp/name) for name in names if (cp/name).is_file()}
    matrix["identity"]={"source":source_id(),"checkpoint_metadata_sha256":identity,
                        "checkpoint_payload_verified":False,
                        "note":"verify payload in actual execution; metadata is not the weight contents"}
    a.out.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        path=a.out/name; data=encoded(value)
        with path.open("xb") as stream:
            stream.write(data)
        return {"file":name,"sha256":hashlib.sha256(data).hexdigest()}
    matrix["case_files"]=[{"case_id":c["case_id"],**write(c["case_id"]+".json",c)}
                          for c in matrix.pop("cases")]
    for row in matrix["performance"]:
        if "workload" in row:
            row.update(write(row["id"]+".json",row.pop("workload")))
    write("matrix.json",matrix)
    print(json.dumps({"status":"PLAN_ONLY_NOT_QUALIFIED","cases":len(matrix["case_files"]),"GPU":"NOT_RUN"}))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
