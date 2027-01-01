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

def validate_trial(t,req,*,require_summary=False):
    require(not t.get("service_cleanup_errors"),"service cleanup failure")
    rows=t["requests"]
    require(len(rows)==len(req) and len({r["request_id"] for r in rows})==len(rows),"request count/ID")
    require(finite(t["wall_seconds"]) and t["wall_seconds"]>0,"nonpositive trial wall time")
    require(type(t["observed_http_concurrency"]) is int and type(t["offered_concurrency"]) is int
            and 1<=t["observed_http_concurrency"]<=len(rows) and t["offered_concurrency"]==len(req),"concurrency")
    events = {}
    for r in rows:
        require(type(r["request_id"]) is int and r["request_id"] > 0
                and type(r.get("server_request_id")) is int and r["server_request_id"] == r["request_id"],
                "client and handler ID mismatch")
        interval = r.get("handler_interval")
        require(type(interval) is list and len(interval) == 2 and all(type(v) is int for v in interval)
                and 1 <= interval[0] < interval[1] <= 2*len(rows)
                and all(i not in events for i in interval), "missing or duplicate handler interval")
        events[interval[0]], events[interval[1]] = 1, -1
    active = peak = 0
    for i in sorted(events):
        active += events[i]
        peak = max(peak, active)
    require(peak == t["observed_http_concurrency"], "handler concurrency mismatch")
    for r,expected in zip(rows,req):
        require(r["sample_id"]==expected["id"] and r["status"]=="finished" and not r["error"],"failed/different request")
        if require_summary:
            require(r.get("finish_reason")=="length","wrong fixed-length stop reason")
        ids=r["token_ids"];ts=r["token_delivered"]
        require(len(ids)==len(ts)==expected["max_new_tokens"] and all(type(i)==int and i>=0 for i in ids),"token count/identity")
        times=[r["start"],*ts,r["end"]]
        require(all(map(finite,times)) and sorted(times)==times,"nonmonotonic request times")
        require(finite(r["ttft"]) and math.isclose(r["ttft"],ts[0]-r["start"],abs_tol=1e-9),"invalid TTFT")
        require(finite(r["queue_seconds"]) and 0 <= r["queue_seconds"] <= ts[0]-r["start"]+1e-9,
                "queue outside TTFT")
        if len(ids)>1:require(finite(r["tpot"]) and math.isclose(r["tpot"],(ts[-1]-ts[0])/(len(ts)-1),abs_tol=1e-9),"invalid TPOT")
        else:require(r["tpot"] is None,"single-token TPOT must be unavailable")
    require(math.isclose(t["wall_seconds"],max(r["end"] for r in rows)-min(r["start"] for r in rows),abs_tol=1e-9),"incorrect throughput time")

    counts = sum(len(r["token_ids"]) for r in rows)
    expected = dict(requested=len(req),completed=len(req),completion_rate=1.,
                    output_tokens_from_completed_requests=counts,
                    output_tokens_per_second_if_all_completed=counts/t["wall_seconds"])
    for key,value in expected.items():
        if require_summary or key in t:
            require(type(t.get(key)) is type(value) and t[key]==value,
                    "trial summary conflicts with request rows: "+key)

def output(t):return [r["token_ids"] for r in t["requests"]]
def tps(t):return sum(len(r["token_ids"]) for r in t["requests"])/t["wall_seconds"]

def route_ok(b,providers):
    from .native_varlen_evidence import NAME,PREFILL,TICK,VARLEN_OP
    from layer_streaming.attention.paged.native_varlen_research import SDPA,SDPA_OP,SDPA_TICK
    require(providers.get("decode") in (NAME,SDPA) and providers.get("prefill")==PREFILL,
            "unknown Native provider pair")
    require(isinstance(b,(list,tuple)) and len(b)==13 and b[4]=="cuda_event","missing physical route")
    b=list(b)
    phase="decode" if b[2]=="native_decode" else "prefill" if b[2]=="configured_prefill" else None
    provider=providers.get(phase)
    require(provider and b[0]==providers["decode"] and b[1]==provider and b[3] is False and
            b[5:8]==[provider,provider,phase] and type(b[8])==int and b[8]>0,"unexpected provider/phase/reference")
    if b[0]==SDPA:
        require(b[9:]==[SDPA_TICK,SDPA_OP,1,b[8]] and type(b[11]) is int and type(b[12]) is int,
                "wrong requestwise SDPA operator, width or call count")
    elif phase=="decode":
        require(b[9:13]==[TICK,VARLEN_OP,b[8],1] and type(b[11])==int and type(b[12])==int,
                "missing, substituted or serialized physical decode")
    else:
        require(b[9:]==[None]*4,"unexpected legacy Prefill physical declaration")
    return phase

def card_source_identity(ident):
    """Validate the evidence envelope without querying CUDA. This is not card attestation."""
    from tools.native_varlen_evidence import NAME,PREFILL
    from layer_streaming.attention.paged.native_varlen_research import SDPA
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
    provider={"native_varlen_research":NAME,SDPA:SDPA}.get(entry.get("profile"))
    require(provider is not None and entry.get("dtype")=="torch.bfloat16"
            and entry.get("device")=="cuda:0" and entry.get("native",{}).get("sm")=="sm%d%d"%tuple(sm)
            and entry.get("phase_providers")=={"prefill":PREFILL,"decode":provider}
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
    if provider==SDPA:
        from layer_streaming.kv.cuda_writer import writer_identity
        from layer_streaming.model_registry import registered_family
        from layer_streaming.mixed_runtime import MixedDtypeRuntime
        from .over_vram_qualification import assess
        from .practical_device import verify_driver
        family = registered_family(entry.get("model_type"))
        require(family is not None and family.dense_math is not None, "unregistered Dense model")
        executor_module, executor_class = family.dense_math.executor
        require((entry.get("executor"), ident.get("executor")) ==
                (executor_module+"."+executor_class, executor_class),
                "SDPA executor does not match registered Dense model")
        require(ident.get("runtime") == MixedDtypeRuntime.__name__
                and entry.get("runtime") == MixedDtypeRuntime.__module__+"."+MixedDtypeRuntime.__qualname__,
                "wrong SDPA runtime")
        linear = ident.get("linear_geometry")
        heads = ident.get("attention_geometry")
        require(type(linear) is list and len(linear)==2 and all(map(pos,linear))
                and type(heads) is list and len(heads)==3 and all(map(pos,heads))
                and heads[0] % heads[1] == 0
                and (family.dense_math.independent_attention_width or linear[0] == heads[0]*heads[2]),
                "invalid GEMM or attention geometry")
        auth=ident.get("device_authorization") or {};driver=auth.get("driver") or {}
        require(auth.get("mode") in ("slurm","direct","rental") and auth.get("scope")=="SHARED"
                and auth.get("uuid","").lower()==uid.lower() and sha(auth.get("policy_sha256"))
                and re.fullmatch(r"[a-f0-9]{32}",auth.get("session_id","")) and auth.get("node")
                and pos(driver.get("driver_version")) and auth.get("visible_count")==1
                and type(auth["visible_count"]) is int and auth.get("pci") and driver.get("pci")
                and driver.get("gpu_uuid"),"missing or mismatched SDPA physical authorization")
        verify_driver(auth,driver,entry["native"]["sm"],card["name"])
        controls=("max_queued","max_active","max_batch_size","prefill_chunk_tokens",
                  "max_context_tokens","max_work_item_tokens","max_work_item_requests")
        limits=entry.get("effective_limits") or {}
        require(entry.get("schema")=="cascade.entry.v1" and entry.get("production_admitted") is False
                and entry.get("writer")==writer_identity(entry["native"]["sm"])
                and entry["checkpoint_sha256"]==digest(dict(weights=entry["weights_sha256"],
                    config=entry["model_config_sha256"],tokenizer=entry["tokenizer_sha256"]))
                and all(sha(entry.get(k)) for k in ("weight_plan_sha256","logical_weight_layout_sha256"))
                and sha(ident.get("config_sha256")) and sha(w.get("unique_payload_multiset_sha256"))
                and pos(w["dtype_bytes"].get("torch.bfloat16"))
                and all(ident.get(k) and entry.get(k,"").endswith("."+ident[k]) for k in ("executor","runtime"))
                and all(k in limits and (pos(limits[k]) or (k in controls[4:] and limits[k] is None)) for k in controls)
                and ident.get("actual_scheduler_controls")==[limits[k] for k in controls],
                "wrong SDPA loaded service, writer or checkpoint")
        inv=ident.get("weight_inventory") or {};source=ident.get("source_weights",w)
        require(sha(inv.get("frozen_files_sha256")) and all(source.get(k)==w[k] for k in
                ("unique_payload_multiset_sha256","unique_weight_bytes","dtype_bytes","logical_tensors","unique_tensors")),
                "different SDPA loaded payload or missing frozen files")
        assess(inv,source,card,uid,qualified=False)

def bind_work(t,req,arm,layers,providers,*,limits=None):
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
        key=(route_ok(b,providers),b[8])
        require(key not in routes,"duplicate operator count")
        routes[key]=n
    require(sum(width.values())==cnt["work_items"] and width and
            all(sum(w*n for (p,w),n in width.items() if p==phase)==v for phase,v in per_phase.items()) and
            {k:n*layers for k,n in width.items()}==dict(routes),"missing scheduled/physical phase, width or owner")
    if providers["decode"]=="native_practical_sdpa":
        schedule=t.get("executed_schedule")
        require(type(schedule) is list and len(schedule)==cnt["work_items"],"missing actual SDPA schedule")
        seen=Counter();positions=Counter();chunks=Counter()
        for step in schedule:
            ids=step["request_ids"];phase=step["phase"];qs=step["input_lengths"];ss=step["sequence_lengths"]
            require(phase in per_phase and ids and len(ids)==len(set(ids))==len(qs)==len(ss)
                    and step["layers"]==list(range(layers)) and all(type(i) is int for i in step["layers"]),
                    "wrong SDPA execution order or lengths")
            seen[phase,len(ids)]+=1
            for rid,q,s in zip(ids,qs,ss):
                require(type(rid) is int and rid in owners and type(q) is int and q>0 and type(s) is int
                        and positions[rid]+q==s,"wrong SDPA owner or visible positions")
                prompt=len(owners[rid]["prefill"])
                if phase=="prefill":
                    require(s<=prompt,"Prefill exceeds owner prompt")
                    chunks[rid]+=1
                else:
                    require(q==1 and s>prompt,"Decode before prompt completion")
                positions[rid]=s
            if limits is not None:
                usage={"max_active":len(ids),"max_batch_size":len(ids),"max_work_item_requests":len(ids),
                       "max_context_tokens":max(ss),"max_work_item_tokens":sum(qs),"prefill_chunk_tokens":max(qs)}
                require(all(limits[k] is None or n<=limits[k] for k,n in usage.items()),
                        "SDPA work exceeds effective scheduler limits")
        require(seen==width and all(positions[r]==len(o["prefill"])+len(o["decode"])
                and chunks[r]==o["prefill_chunks"] for r,o in owners.items()),"SDPA schedule coverage")
        if t.get("ticks"):
            require(len(t["ticks"])==len(schedule) and all(
                step[k]==x[k] for x,step in zip(t["ticks"],schedule)
                for k in ("phase","request_ids","input_lengths","sequence_lengths")),
                "SDPA profile differs from executed schedule")

def check_gemm(tick, geometry, linear):
    """The profiler groups calls by left shape. Linear M can be packed or per owner."""
    qs = tick["input_lengths"]
    require(qs and all(type(extent) is int and extent > 0 for extent in qs), "invalid GEMM input lengths")
    query_width = geometry[0]*geometry[2]
    widths = {query_width, *(linear or ())}
    input_features = linear[0] if linear else query_width
    rows = {*qs, sum(qs), 1}
    observed = False
    for event in tick["aten"]:
        op = event["op"]
        if op not in ("aten::mm", "aten::addmm", "aten::bmm"):
            continue
        shape = event.get("lhs")
        batched = op == "aten::bmm"
        rank = 3 if batched else 2
        require(isinstance(shape,(list,tuple)) and len(shape) == rank
                and all(type(extent) is int and extent > 0 for extent in shape), "invalid GEMM operand shape")
        m, k = shape[-2:]
        if batched:
            # RoPE and a math SDPA leaf can also contribute ATen bmm events.
            attention_extents = {geometry[2], *tick["sequence_lengths"]}
            require((m == geometry[2]//2 and k == 1)
                    or (m in qs and k in attention_extents),
                    "incompatible batched GEMM dimensions")
        else:
            require(m in rows and k in widths, "incompatible linear GEMM M or K")
            observed |= k == input_features
    require(observed, "missing hidden-input linear GEMM in work item")


def inspect_diag(t,device,arm,nlayers,providers,*,card_uuid=None,geometry=None,linear=None):
    ticks=t["ticks"];routes=t["routes"]
    require(bool(ticks),"missing physical diagnostic run")
    if arm=="sequential":require(max(x["selected_width"] for x in ticks)==1,"baseline not actually sequential")
    if device == "cuda" and providers.get("decode") == "native_practical_sdpa":
        require(isinstance(geometry,(list,tuple)) and len(geometry)==3, "missing GEMM geometry")
        for tick in ticks:
            check_gemm(tick,geometry,linear)
    gemm=[{"phase":x["phase"],"op":a["op"],"m":a["lhs"][-2],"k":a["lhs"][-1],"calls":a["calls"]}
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
    from .d3_operand_proof import verify_tick
    from .release_d2_routes import LEAVES
    from .native_varlen_evidence import VARLEN_OP
    from layer_streaming.attention.paged.native_varlen_research import SDPA,SDPA_OP
    requestwise=providers.get("decode")==SDPA
    require(bool(gemm),"no observed GEMM shapes")
    require(nlayers>0 and len(routes)==len(ticks)*nlayers and t["cuda_events_completed"]==len(routes),"per-layer completion receipts missing")
    marks["per_layer_calls"]=[]
    if requestwise:
        require(all(type(r["tick"]) is type(r["layer"]) is int and (r["tick"],r["layer"])==divmod(i,nlayers)
                    for i,r in enumerate(routes)),"wrong SDPA tick/layer order")
    for index,x in enumerate(ticks):
        require(type(x["selected_width"]) is int and len(x["request_ids"])==x["selected_width"] and
                len(set(x["request_ids"]))==x["selected_width"],"wrong selected owners")
        rr=routes[index*nlayers:(index+1)*nlayers] if requestwise else [r for r in routes if r["tick"]==index]
        require(len(rr)==nlayers,"missing/extra attention invocation")
        require(all(r["fallback"] is None and r["status"]=="submitted" for r in rr),"fallback/incomplete operator")
        require({r["layer"] for r in rr}==set(range(nlayers)) and all(r["request_ids"]==x["request_ids"]
            and r["path"]=="paged_dispatcher" and r["engine_invoked"] is True for r in rr),"wrong layer, owner or path")
        phase=x["phase"];w=x["selected_width"]
        counts=Counter()
        for a in x["aten"]:
            require(type(a["calls"]) is int and a["calls"]>0,"invalid ATen counts")
            counts[a["op"]]+=a["calls"]
        if requestwise:
            operands=x.get("operands",[]);events=x.get("leaf_events",[])
            expected=[i for i in range(nlayers) for _ in range(w)]
            require([e["layer"] for e in operands]==expected
                    and [e["layer"] for e in events if e["op"] in LEAVES]==expected
                    and all(type(e["layer"]) is int and 0<=e["layer"]<nlayers for e in (*operands,*events))
                    and x.get("host_dispatch_collector")=="torch.autograd.profiler_legacy.profile.cpu",
                    "SDPA layer attribution, dispatch collector or operand order")
            require(set(counts)<=LEAVES|{VARLEN_OP,SDPA_OP,"aten::mm","aten::addmm","aten::bmm"}
                    and counts[SDPA_OP]==w*nlayers and Counter(e["op"] for e in events)==
                    {op:n for op,n in counts.items() if op in LEAVES|{VARLEN_OP}},
                    "SDPA root/leaf counts differ from ATen events")
            qs=x["input_lengths"];ss=x["sequence_lengths"]
            workload_kind=("decode" if phase=="decode" else "full_prefill" if qs==ss else
                           "short_suffix" if max(qs)<=4 else "chunked_prefill")
            require(all(r.get("engine")==r.get("dispatcher_selected")==r.get("dispatcher_backend")==providers[phase]
                        and r.get("workload")==workload_kind for r in rr),"wrong SDPA dispatch or workload")
        if phase=="prefill" or requestwise:
            require(sum(counts[n] for n in LEAVES)==w*nlayers and
                    counts[VARLEN_OP]<=counts["aten::_scaled_dot_product_flash_attention"],"missing actual per-row Gather SDPA")
        else:
            require(counts[VARLEN_OP]==nlayers and not any(counts[k] for k in LEAVES|{SDPA_OP}),
                    "ATen/operator receipt mismatch")
        for r in rr:
            b=r["binding"]
            require(route_ok(b,providers)==x["phase"] and b[8]==x["selected_width"],"diagnostic route and scheduler disagree")
            widths=verify_tick(x,r["layer"],geometry,b[10])
            if requestwise or phase=="decode":
                require(widths==[b[11]]*b[12],"declared width or call count differs from physical Q")
            marks["physical_"+phase+"_widths"].extend(widths)
            marks["per_layer_calls"].append(dict(tick=index,layer=r["layer"],phase=phase,
                scheduled=w,physical_width=widths[0],operator_calls=len(widths)))
    marks["operator_calls"]={p:len(marks["physical_"+p+"_widths"]) for p in ("prefill","decode")}
    return marks

def validate_ledger(t):
    """Reconcile software counters across warmups, diagnostics and measured bursts."""
    ledger = t.get("ledger") or {}
    link = t.get("pcie_link_observation", {})
    require("physical_pcie_bytes" in ledger and ledger["physical_pcie_bytes"] is None
            and isinstance(link, dict) and link.get("integrated_physical_pcie_bytes") is None,
            "software counters and link samples cannot establish physical PCIe bytes")
    total = ledger.get("software_weight_h2d_bytes")
    transformer = ledger.get("software_transformer_payload_bytes")
    vocab = ledger.get("software_vocab_payload_bytes")
    require(type(total) is int and total >= 0, "invalid software transfer total")
    require(type(vocab) is dict and vocab.keys() <= {"embedding","head"}
            and all(type(x) is int and x >= 0 for x in (transformer,*vocab.values())),
            "invalid software transfer component")
    require(total == transformer + sum(vocab.values()), "software transfer sum mismatch")
    for label, count in (("step", t["route_counter"]["work_items"]),
                     ("output_token",sum(len(r["token_ids"]) for r in t["requests"]))):
        value = ledger.get("software_weight_h2d_bytes_per_"+label)
        require(type(count) is int and count > 0 and finite(value) and value == total/count,
                "wrong software transfer normalization per "+label)


def score(records,*,over_vram_checkpoint=None):
    """Input = receipts from separately launched processes. Diagnostic passes cannot enter timing."""
    require(bool(records),"no receipts")
    first=records[0];spec=first["workload"];req=workload(spec)
    ident=first["identity"];device=ident["device_type"];key=digest(ident)
    providers=(ident.get("entry_identity") or {}).get("phase_providers",{})
    require(device in ("cpu","cuda"),"invalid measurement device")
    requestwise=providers.get("decode")=="native_practical_sdpa"
    require(not requestwise or device=="cuda","SDPA hardware receipts require CUDA")
    shared=requestwise or any(r.get("scope")=="SHARED" for r in records)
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
        if requestwise:
            load=f.get("after_load") or {}
            require(f.get("scope","SHARED")=="SHARED" and all(type(load.get(k)) is int and load[k]>0 for k in
                   ("host_process_lifetime_peak_bytes","cuda_process_allocated_peak_bytes","cuda_process_reserved_peak_bytes"))
                   and load["cuda_process_allocated_peak_bytes"]<=load["cuda_process_reserved_peak_bytes"]
                   <=ident["card"]["physical_vram_bytes"],"invalid SDPA load or shared scope")
        a=f["arm"];require(a in arms,"unknown arm")
        require(len(f["warmups"])>=2,"fewer than two warmups")
        for t in [*f["warmups"],f["trial"]]:
            validate_trial(t,req)
            if device=="cuda":
                bind_work(t,req,a,ident["layer_count"],providers,
                          limits=ident["entry_identity"]["effective_limits"] if requestwise else None)
                cnt=t["route_counter"]
                if requestwise:
                    require(type(cnt["invalid"]) is int and type(cnt["work_items"]) is int
                            and type(t["cuda_events_completed"]) is int,
                            "missing integer execution counts")
                    validate_ledger(t)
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
            d[a]=inspect_diag(t,device,a,ident.get("layer_count",0),providers,
                              card_uuid=(ident.get("card") or {}).get("uuid"),
                              geometry=ident.get("attention_geometry"),linear=ident.get("linear_geometry"))
        else:
            require(mode=="timing" and not(t["ticks"] or t["routes"]),"diagnostic data used in timing")
            i=f["repeat_id"];require(i not in arms[a],"duplicate arm in pair");arms[a][i]=t
    require(set(d)==set(arms),"diagnostic counterpart missing")
    require(set(arms["batch"])==set(arms["sequential"]) and len(arms["batch"])>=3,"need >=3 complete paired independent repeats")
    pairs=sorted(arms["batch"]);g=[tps(arms["batch"][i])/tps(arms["sequential"][i])-1 for i in pairs]
    card=ident["card"];v=card["physical_vram_bytes"] if card else None
    actual_batch=any(w>1 for w in d["batch"]["physical_decode_widths"]) and all(any(
        row[2]=="native_decode" and row[11]>1 for row in t["route_counter"]["rows"]) for t in arms["batch"].values())
    scheduled_batch=device=="cuda" and any(w>1 for w in d["batch"]["selected_decode_widths"]) and all(any(
        row[2]=="native_decode" and row[8]>1 for row in t["route_counter"]["rows"]) for t in arms["batch"].values())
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
        loaded=ident.get("source_weights",ident["weights"]) if requestwise else ident["weights"]
        over=assess(inv,loaded,card,card["uuid"],qualified=resources_complete and actual_batch)
    return {"scope":"performance_only; independent logits, external comparator and suite coverage are separate mandatory gates",
       "device_type":device,"identity":ident,"workload_sha256":digest(spec),"pairs":pairs,"paired_fractional_gains":g,
       "median_fractional_gain":median(g),"completion_rate":1.0,"diagnostic":d,"actual_weights_exceed_card":(over["inventory"]["payload_bytes"]>over["physical_vram_bytes"] if "inventory" in over else None),
       "over_vram_qualification":over,
       "observation_scope":"SHARED" if shared else "UNSPECIFIED",
       "exclusive_claim":False,"scheduled_multi_request_decode":scheduled_batch,
       "physical_multi_request_decode":actual_batch,
       "workload_file_sha256":first.get("workload_file_sha256"),
       "release_qualification":"NOT_ESTABLISHED: independent full-logit/HF/stress and complete model matrix must be joined separately",
       "matched_measurement":"real_card" if device=="cuda" and resources_complete else "cpu_or_incomplete",
       "hardware_speedup_claim":bool(device=="cuda" and not shared and resources_complete and actual_batch and len(req)>1 and min(g)>0 and median(g)>=.1-1e-12),
       "by_arm":{a:summarize(list(rr.values())) for a,rr in arms.items()}}

def historical(current,previous):
    if previous is None:return {"status":"first_measurement"}
    a,b=dict(current["identity"]),dict(previous["identity"])
    for x in (a,b):
        x.pop("source_sha256",None)
        if x.get("device_authorization"):
            x["device_authorization"]={k:v for k,v in x["device_authorization"].items() if k!="session_id"}
    if a!=b or current["workload_sha256"]!=previous["workload_sha256"] or current["matched_measurement"]!=previous["matched_measurement"]:
        return {"status":"incomparable","reason":"actual runtime configuration or workload differs"}
    x,y=current["by_arm"]["batch"],previous["by_arm"]["batch"]
    fields=("throughput_median","ttft_median","tpot_median")
    if any(not x.get(k) or not y.get(k) for k in fields):return {"status":"incomparable","reason":"missing/zero metric"}
    delta={k:x[k]/y[k]-1 for k in fields}
    passed=delta[fields[0]]>=-.05-1e-12 and all(delta[k]<=.1+1e-12 for k in fields[1:])
    return {"status":"within_bounds" if passed else "regression_reproduce_and_investigate","deltas":delta}
