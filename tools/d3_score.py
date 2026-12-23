"""Independent read-only D3 scorer. Never promotes CPU evidence to hardware qualification."""
import math
import re
from collections import Counter
from statistics import median
from .d3_observe import digest
from .d3_capture import workload

def require(ok,msg):
    if not ok:raise ValueError(msg)

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)

def summarize(rounds):
    rows=[r for t in rounds for r in t["requests"]]
    meta={"completed_requests":len(rows),"throughput_median":median([
        sum(len(r["token_ids"]) for r in t["requests"])/t["wall_seconds"] for t in rounds])}
    for field in ("queue_seconds","ttft","tpot"):
        values=sorted(r[field] for r in rows if r[field] is not None)
        meta[field+"_median"]=median(values) if values else None
        meta[field+"_p95"]=values[math.ceil(.95*len(values))-1] if len(values)>=100 else None
        meta[field+"_n"]=len(values)
    return meta

def validate_trial(t,req):
    require(not t.get("service_cleanup_errors"),"service cleanup failure")
    rows=t["requests"]
    require(len(rows)==len(req) and len({r["request_id"] for r in rows})==len(rows),"request count/ID")
    require(finite(t["wall_seconds"]) and t["wall_seconds"]>0,"nonpositive trial wall time")
    require(1<=t["observed_http_concurrency"]<=len(rows) and t["offered_concurrency"]==len(req),"concurrency")
    for r,expected in zip(rows,req):
        require(r["sample_id"]==expected["id"] and r["status"]=="finished" and not r["error"],"failed/different request")
        ids=r["token_ids"];ts=r["token_delivered"]
        require(len(ids)==len(ts)==expected["max_new_tokens"] and all(type(i)==int and i>=0 for i in ids),"token count/identity")
        times=[r["start"],*ts,r["end"]]
        require(all(map(finite,times)) and sorted(times)==times,"nonmonotonic request times")
        require(finite(r["queue_seconds"]) and r["queue_seconds"]>=0,"queue evidence missing")
        require(math.isclose(r["ttft"],ts[0]-r["start"],abs_tol=1e-9),"invalid TTFT")
        if len(ids)>1:require(math.isclose(r["tpot"],(ts[-1]-ts[0])/(len(ts)-1),abs_tol=1e-9),"invalid TPOT")
        else:require(r["tpot"] is None,"single-token TPOT must be unavailable")
    require(math.isclose(t["wall_seconds"],max(r["end"] for r in rows)-min(r["start"] for r in rows),abs_tol=1e-9),"incorrect throughput time")

def output(t):return [r["token_ids"] for r in t["requests"]]
def tps(t):return sum(len(r["token_ids"]) for r in t["requests"])/t["wall_seconds"]

def route_ok(b,providers):
    require(isinstance(b,(list,tuple)) and len(b)==13 and b[4]=="cuda_event","missing physical route")
    phase="decode" if b[2]=="native_decode" else "prefill" if b[2]=="configured_prefill" else None
    provider=providers.get(phase)
    require(provider and b[0]==providers["decode"] and b[1]==provider and b[3] is False and
            b[5:8]==[provider,provider,phase] and type(b[8])==int and b[8]>0,"unexpected provider/phase/reference")
    if phase=="decode":
        from layer_streaming.attention.paged.native_varlen_research import TICK
        from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP
        require(b[9:13]==[TICK,VARLEN_OP,b[8],1] and type(b[11])==int and type(b[12])==int,
                "missing, substituted or serialized physical decode")
    return phase

def card_source_identity(ident):
    """Validate the evidence envelope without querying CUDA. This is not card attestation."""
    from tools.native_varlen_evidence import NAME,PREFILL
    def pos(x):return type(x) is int and x>0
    def sha(x):return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None
    card=ident.get("card") or {}
    uid=card.get("uuid");sm=card.get("sm");entry=ident.get("entry_identity") or {};w=ident["weights"]
    require(type(uid) is str and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",uid)
            and int(uid[4:].replace("-",""),16)>0 and type(sm) is list and len(sm)==2 and all(type(x) is int for x in sm)
            and pos(card.get("physical_vram_bytes")) and pos(card.get("nvidia_smi_mib")) and pos(card.get("cuda_visible_bytes"))
            and abs((card["nvidia_smi_mib"]<<20)-card["physical_vram_bytes"])<(2<<20)
            and card.get("driver") and card.get("name") and card.get("physical_source")=="NVML whole device total bytes; UUID cross-checked with nvidia-smi",
            "missing or inconsistent physical card identity")
    require(entry.get("profile")=="native_varlen_research" and entry.get("dtype")=="torch.bfloat16"
            and entry.get("device")=="cuda:0" and entry.get("native",{}).get("sm")=="sm%d%d"%tuple(sm)
            and entry.get("phase_providers")=={"prefill":PREFILL,"decode":NAME}
            and all(sha(entry.get(k)) for k in ("checkpoint_sha256","weights_sha256","model_config_sha256","tokenizer_sha256","plan_sha256"))
            and all(sha(ident.get(k)) for k in ("source_sha256","manifest_sha256","host_machine_fingerprint","torch_build_sha256"))
            and entry["plan_sha256"]==digest({k:v for k,v in entry.items() if k!="plan_sha256"})
            and ident.get("torch") and ident.get("cuda_build") and pos(ident.get("layer_count")),
            "missing or contradictory actual entry/source/hardware")
    require(pos(w.get("unique_weight_bytes")) and w.get("method")=="actual_loaded_cpu_tensors_sha256" and
            all(sha(w.get(k)) for k in ("binding_content_sha256","logical_content_sha256")) and
            pos(w.get("unique_tensors")) and pos(w.get("logical_tensors")) and w["logical_tensors"]>=w["unique_tensors"] and
            w.get("dtype_bytes") and all(pos(v) for v in w["dtype_bytes"].values()) and
            sum(w["dtype_bytes"].values())==w["unique_weight_bytes"], "unverified actual weight bytes")

def bind_work(t,req,arm,layers,providers):
    cnt=t["route_counter"]; width=Counter();routes=Counter();per_phase=Counter()
    owners={r["request_id"]:r for r in t.get("work_owners",[])}
    require(set(owners)=={r["request_id"] for r in t["requests"]} and len(owners)==len(t["work_owners"]),
            "timed work item owners missing")
    for row,expected in zip(t["requests"],req):
        r=owners[row["request_id"]]
        require(r["prefill"]==expected["input_ids"] and r["decode"]==row["token_ids"][:-1],
                "physical execution inputs differ from HTTP owner trajectory")
        n=r.get("prefill_chunks")
        require(type(n) is int and 1<=n<=len(r["prefill"]),"invalid prefill chunk count")
        per_phase["prefill"]+=n;per_phase["decode"]+=len(r["decode"])
    for phase,w,n in cnt.get("phase_widths",[]):
        require(phase in ("prefill","decode") and type(w) is int and 1<=w<=len(req) and type(n) is int and n>0
                and (phase,w) not in width and (arm!="sequential" or w==1),"invalid or duplicate scheduled phase/width")
        width[phase,w]=n
    for *b,n in cnt["rows"]:
        require(type(n) is int and n>0,"invalid actual route count")
        routes[route_ok(b,providers),b[8]]+=n
    require(sum(width.values())==cnt["work_items"] and width and
            all(sum(w*n for (p,w),n in width.items() if p==phase)==v for phase,v in per_phase.items()) and
            {k:n*layers for k,n in width.items()}==dict(routes),"missing scheduled/physical phase, width or owner")

def inspect_diag(t,device,arm,nlayers,providers,*,card_uuid=None,geometry=None):
    ticks=t["ticks"];routes=t["routes"]
    require(bool(ticks),"missing physical diagnostic run")
    if arm=="sequential":require(max(x["selected_width"] for x in ticks)==1,"baseline not actually sequential")
    gemm=[{"phase":x["phase"],"op":a["op"],"m":a["lhs"][-2],"calls":a["calls"]}
          for x in ticks for a in x["aten"] if a["op"] in ("aten::mm","aten::addmm","aten::bmm") and len(a["lhs"])>=2]
    marks={"gemm":gemm,"physical_decode_widths":[],"selected_decode_widths":[x["selected_width"] for x in ticks if x["phase"]=="decode"]}
    marks.update(physical_prefill_widths=[],observed_http_concurrency=t.get("observed_http_concurrency"),
        selected_prefill_widths=[x["selected_width"] for x in ticks if x["phase"]=="prefill"],
        physical_width_evidence="NOT_OBSERVED" if device!="cuda" else "route+ATen+completion",
        gemm_m_definition="left-operand row dimension; not HTTP request or Attention width")
    link=t.get("pcie_link_observation",{"status":"UNKNOWN","integrated_physical_pcie_bytes":None})
    require(isinstance(link,dict) and link.get("integrated_physical_pcie_bytes") is None and
            link.get("status") in ("UNKNOWN","NOT_RUN","UNAVAILABLE","SAMPLED_WHOLE_DEVICE_ONLY"),
            "physical byte counter cannot be inferred from sampled rates")
    if link["status"]=="SAMPLED_WHOLE_DEVICE_ONLY":
        s=link.get("samples")
        require(device=="cuda" and card_uuid and link.get("uuid")==card_uuid and
                link.get("source")=="nvmlDeviceGetPcieThroughput" and not link.get("error") and
                link.get("device_scope")=="whole UUID, not process" and link.get("unit")=="NVML KB/s" and
                link.get("counter_window_ms")==20 and isinstance(s,list) and 0<len(s)<=2048 and
                all(type(row) is list and len(row)==3 and all(type(v) is int and v>=0 for v in row) for row in s)
                and all(v[0]<w[0] for v,w in zip(s,s[1:])) and type(link.get("count")) is int
                and link["count"]>=len(s),"invalid PCIe rate sampling evidence")
    marks["pcie_link_observation"]=link
    if device!="cuda":return marks
    require(bool(gemm),"no observed GEMM shapes")
    require(nlayers>0 and len(routes)==len(ticks)*nlayers and t["cuda_events_completed"]==len(routes),"per-layer completion receipts missing")
    for index,x in enumerate(ticks):
        require(type(x["selected_width"]) is int and len(x["request_ids"])==x["selected_width"] and
                len(set(x["request_ids"]))==x["selected_width"],"wrong selected owners")
        rr=[r for r in routes if r["tick"]==index]
        require(len(rr)==nlayers,"missing/extra attention invocation")
        require(all(r["fallback"] is None and r["status"]=="submitted" for r in rr),"fallback/incomplete operator")
        require({r["layer"] for r in rr}==set(range(nlayers)) and all(r["request_ids"]==x["request_ids"]
            and r["path"]=="paged_dispatcher" and r["engine_invoked"] is True for r in rr),"wrong layer, owner or path")
        physical={}
        for r in rr:
            b=r["binding"]
            require(route_ok(b,providers)==x["phase"] and b[8]==x["selected_width"],"diagnostic route and scheduler disagree")
            if x["phase"]=="decode":physical[b[10]]=physical.get(b[10],0)+b[12]
            require(b and len(b)==13 and b[4]=="cuda_event" and b[5] and b[6] and b[8]==x["selected_width"],"provider binding")
            if x["phase"]=="decode":
                require(b[2]=="native_decode" and not b[3] and b[10] and type(b[11])==int and b[11]>0 and b[12]>0,"invalid physical decode width")
                from .d3_operand_proof import verify_tick
                widths=verify_tick(x,r["layer"],geometry,b[10])
                require(widths==[b[11]],"declared width differs from physical Q")
                marks["physical_decode_widths"].extend(widths)
        if x["phase"]=="prefill":
            from tools.release_d2_routes import LEAVES
            from tools.native_varlen_evidence import VARLEN_OP
            counts=Counter()
            for a in x["aten"]:
                if a["op"] in LEAVES|{VARLEN_OP}:counts[a["op"]]+=a["calls"]
            require(sum(counts[n] for n in LEAVES)==x["selected_width"]*nlayers and
                    counts[VARLEN_OP]<=counts["aten::_scaled_dot_product_flash_attention"],"missing actual per-row Gather SDPA")
            # Only AFTER matching actual Gather calls to layers/owners, record per-call width=1.
            from .d3_operand_proof import verify_tick
            for r in rr:marks["physical_prefill_widths"].extend(verify_tick(x,r["layer"],geometry,None))
        if physical:
            aten={a["op"]:a["calls"] for a in x["aten"]}
            require(all(aten.get(name)==count for name,count in physical.items()),"ATen/operator receipt mismatch")
    return marks

def score(records,*,over_vram_checkpoint=None):
    """Input = receipts from separately launched processes. Diagnostic passes cannot enter timing."""
    require(bool(records),"no receipts")
    first=records[0];spec=first["workload"];req=workload(spec)
    ident=first["identity"];device=ident["device_type"];key=digest(ident)
    providers=(ident.get("entry_identity") or {}).get("phase_providers",{})
    if device=="cuda":
        card_source_identity(ident)
        require(re.fullmatch("[0-9a-f]{64}",str(first.get("workload_file_sha256",""))),"missing frozen workload bytes")
        require(bool(ident["weights"].get("unique_weight_bytes")) and bool(ident["weights"].get("logical_content_sha256"))
                and bool(providers.get("prefill")) and bool(providers.get("decode")),"unverified actual weights or service")
    ref=None;arms={"sequential":{},"batch":{}};d={};seen=set()
    for f in records:
        require(f["schema"]=="cascade.d3.receipt.v1" and f["status"]=="ok","failed trial or invalid receipt")
        require(f.get("workload_file_sha256")==first.get("workload_file_sha256"),"different frozen workload JSON bytes")
        require(f["workload"]==spec and digest(f["identity"])==key,"incomparable actual device, loaded weights, service configuration, code or workload")
        require(f["process_run_id"] not in seen and f["process_run_id"],"process receipt reused")
        seen.add(f["process_run_id"])
        a=f["arm"];require(a in arms,"unknown arm")
        require(len(f["warmups"])>=2,"fewer than two warmups")
        for t in [*f["warmups"],f["trial"]]:
            validate_trial(t,req)
            if device=="cuda":
                bind_work(t,req,a,ident["layer_count"],providers)
                cnt=t["route_counter"]
                for *b,count in cnt["rows"]:
                    require(type(count)==int and count>0,"invalid call count")
                    route_ok(b,providers)
                    if a=="sequential":require(b[8]==1,"timed baseline not sequential")
                expected=cnt["work_items"]*ident["layer_count"]
                require(expected>0 and not cnt["invalid"] and sum(x[-1] for x in cnt["rows"])==expected
                   and t["cuda_events_completed"]==expected,"timed/diagnostic route or CUDA completion evidence missing")
            if ref is None:ref=output(t)
            require(ref==output(t),"output drift across arms/rounds")
        t=f["trial"];mode=f["mode"]
        if mode=="diagnostic":
            require(a not in d,"duplicate diagnostics")
            d[a]=inspect_diag(t,device,a,ident.get("layer_count",0),providers,card_uuid=(ident.get("card") or {}).get("uuid"),geometry=ident.get("attention_geometry"))
        else:
            require(mode=="timing" and not(t["ticks"] or t["routes"]),"diagnostic data used in timing")
            i=f["repeat_id"];require(i not in arms[a],"duplicate arm in pair");arms[a][i]=t
    require(set(d)==set(arms),"diagnostic counterpart missing")
    require(set(arms["batch"])==set(arms["sequential"]) and len(arms["batch"])>=3,"need >=3 complete paired independent repeats")
    pairs=sorted(arms["batch"]);g=[tps(arms["batch"][i])/tps(arms["sequential"][i])-1 for i in pairs]
    p=ident["weights"].get("unique_weight_bytes");card=ident["card"];v=card["physical_vram_bytes"] if card else None
    actual_batch=any(w>1 for w in d["batch"]["physical_decode_widths"]) and all(any(
        row[2]=="native_decode" and row[11]>1 for row in t["route_counter"]["rows"]) for t in arms["batch"].values())
    all_t=[t for rr in arms.values() for t in rr.values()]
    def measured(t):
        res=t["resources"];l=t["ledger"]
        def positive(x):return type(x) is int and x>0
        bytefields=("whole_card_sampled_peak_bytes","torch_process_allocated_peak_bytes","torch_process_reserved_peak_bytes",
                    "host_rss_sampled_peak_bytes","whole_card_samples","host_rss_samples")
        return (all(positive(res.get(k)) for k in bytefields) and not res.get("whole_card_sampling_errors")
            and res["torch_process_allocated_peak_bytes"]<=res["torch_process_reserved_peak_bytes"] and v is not None and
            res["whole_card_sampled_peak_bytes"]<=v and res["torch_process_reserved_peak_bytes"]<=v and
            l.get("physical_pcie_bytes") is None and finite(l.get("software_weight_h2d_bytes_per_output_token")) and
            type(l.get("software_weight_h2d_bytes")) is int and l["software_weight_h2d_bytes"]>=0 and
            math.isclose(l["software_weight_h2d_bytes_per_output_token"],
                l["software_weight_h2d_bytes"]/sum(len(r["token_ids"]) for r in t["requests"])))
    resources_complete=device=="cuda" and all(measured(t) for t in all_t)
    over={"status":"NOT_RUN","claim":False}
    if over_vram_checkpoint is not None:
        from .over_vram_qualification import weight_inventory,assess
        require(device=="cuda" and card,"over-VRAM qualification requires actual hardware")
        inv=weight_inventory(over_vram_checkpoint,entry=ident["entry_identity"])
        over=assess(inv,ident["weights"],card,card["uuid"],qualified=resources_complete and actual_batch)
    return {"scope":"performance_only; independent logits, external comparator and suite coverage are separate mandatory gates",
       "device_type":device,"identity":ident,"workload_sha256":digest(spec),"pairs":pairs,"paired_fractional_gains":g,
       "median_fractional_gain":median(g),"completion_rate":1.0,"diagnostic":d,"actual_weights_exceed_card":(over["inventory"]["payload_bytes"]>over["physical_vram_bytes"] if "inventory" in over else None),
       "over_vram_qualification":over,
       "workload_file_sha256":first.get("workload_file_sha256"),
       "release_qualification":"NOT_ESTABLISHED: independent full-logit/HF/stress and complete model matrix must be joined separately",
       "matched_measurement":"real_card" if device=="cuda" and resources_complete else "cpu_or_incomplete",
       "hardware_speedup_claim":bool(device=="cuda" and resources_complete and actual_batch and len(req)>1 and min(g)>0 and median(g)>=.1-1e-12),
       "by_arm":{a:summarize(list(rr.values())) for a,rr in arms.items()}}

def historical(current,previous):
    if previous is None:return {"status":"first_measurement"}
    a,b=dict(current["identity"]),dict(previous["identity"])
    for x in (a,b):x.pop("source_sha256",None)
    if a!=b or current["workload_sha256"]!=previous["workload_sha256"] or current["matched_measurement"]!=previous["matched_measurement"]:
        return {"status":"incomparable","reason":"actual runtime configuration or workload differs"}
    x,y=current["by_arm"]["batch"],previous["by_arm"]["batch"]
    fields=("throughput_median","ttft_median","tpot_median")
    if any(not x.get(k) or not y.get(k) for k in fields):return {"status":"incomparable","reason":"missing/zero metric"}
    delta={k:x[k]/y[k]-1 for k in fields}
    passed=delta[fields[0]]>=-.05-1e-12 and all(delta[k]<=.1+1e-12 for k in fields[1:])
    return {"status":"within_bounds" if passed else "regression_reproduce_and_investigate","deltas":delta}
