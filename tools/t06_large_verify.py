"""CPU-only replay of G3+ launches, independent weight proofs and ordinary free trajectories."""
import json
import math
from pathlib import Path

from . import l40s_large as g3
from . import t06_large_plan as spec
from .practical_bench import binding_digest
from .practical_device import require
from .t06_large import _common, _files, _path, _snapshot


def exact(actual, expected, why):
    # Scalar bool/int confusion must not authorize a different control or event.
    require(binding_digest(actual)==binding_digest(expected),why)


def numerical(native, hf):
    """Include the first disagreeing prediction; its successors have different inputs."""
    import torch
    from .practical_score import aggregate, measure
    require(native.dtype==torch.float32 and hf.dtype==torch.bfloat16 and
            native.device.type==hf.device.type=="cpu" and native.shape==hf.shape==(g3.OUTPUT,g3.VOCAB)
            and torch.isfinite(native).all().item() and torch.isfinite(hf).all().item(),
            "expected three complete finite 70B logits rows")
    actual, reference = native.argmax(-1).tolist(), hf.float().argmax(-1).tolist()
    rows = []
    for i,(x,y) in enumerate(zip(native,hf,strict=True)):
        row = measure(x,y.float())
        rows.append(dict(row,position=g3.INPUT-1+i,phase="decode" if i else "prefill"))
        if row["candidate"] != row["hf"]:
            break
    summary = {"prefill":aggregate(rows[:1]),"decode":aggregate(rows[1:]) if len(rows)>1 else None}
    ok = actual==reference and all(s and s["practical_pass"] and
            -1e-12<=s["mean_kl_hf_to_cascade_nats"]<=spec.THRESHOLDS["mean_kl"]
            and s["min_raw_cosine"]>=spec.THRESHOLDS["min_cosine"]
            and s["top1_rate"]>=spec.THRESHOLDS["top1"]
            and s["top5_overlap"]>=spec.THRESHOLDS["top5"] for s in summary.values())
    return dict(candidate_tokens=actual,hf_tokens=reference,common_prefix_rows=rows,by_phase=summary,
                excluded_positions=list(range(g3.INPUT-1+len(rows),g3.INPUT-1+g3.OUTPUT)),
                first_divergence=None if actual==reference else rows[-1]["position"],passed=ok)


def check_bytes(checks, arm, prompt, tokens):
    dims = spec.shapes()
    names = spec.units(0,g3.LAYERS)
    resident = spec.units(0,spec.ARMS[arm][0])
    startup = {name:2*math.prod(shape) for name,shape in dims.items()
               if name=="lm_head.weight" or len(shape)==1}
    rows = [dict(unit=u,storage="resident" if u in resident else "streamed",
                 weights=[[name,2*math.prod(dims[name])] for name in group]) for u,group in names.items()]
    embeddings = [dict(ids=ids,bytes=len(ids)*g3.HIDDEN*2) for ids in [prompt,*([t] for t in tokens[:-1])]]
    exact(checks,dict(chunk_bytes=spec.CHUNK,startup=startup,embeddings=embeddings,passes=[rows]*g3.OUTPUT,
                      scope="diagnostic_same_stream"),"missing or misplaced BF16 bytes")
    return (sum(startup.values())+sum(item["bytes"] for item in embeddings)
            +g3.OUTPUT*sum(size for row in rows for _,size in row["weights"]))


def check_layout(plan):
    expected = spec.byte_layout()
    exact(plan["host_offsets"],expected["host"],"noncanonical 70B host offsets")
    def pieces(ts):
        return [[t["weight_name"],t["storage_region"],t["host_offset"],t["storage_bytes"],t["device_offset"]]
                for t in ts]
    exact(pieces(plan["resident"]),expected["base"],"noncanonical head or norm offsets")
    exact([[unit["unit_id"],pieces(unit["tensors"])] for unit in plan["units"]],
          list(expected["shards"].items()),"noncanonical slot offsets, layer order or weight shards")
    require(plan["slot_bytes"]==spec.expected("stream0")["slot_bytes"] and plan["slot_count"]==2
            and plan["workspace_bytes"]==0 and not plan.get("source_names")
            and plan["resident_bytes"]==g3._expected()["resident_payload_bytes"]
            and plan["host_arena_bytes"]==g3._expected()["payload_bytes"]
            and all(u["transfer_bytes"]==sum(t["storage_bytes"] for t in u["tensors"])
                    and u["workspace_bytes"]==0 for u in plan["units"]),"unexpected slots or storage policy")
    return expected


def check_transfers(ledger, layout, arm, tick):
    """Independent complete prefix, device offset, consumer and streaming partition."""
    prefix, depth = spec.ARMS[arm]
    e, base = spec.expected(arm), g3._expected()
    resident = spec.units(0,prefix)
    streamed = spec.units(prefix,g3.LAYERS)
    entries = ledger["entries"]
    require(ledger["resident_units"]==list(resident) and [row["unit"] for row in entries]==list(streamed)
            and set(row["slot"] for row in entries)==({0,1} if depth else {0})
            and ledger["commands"]==len(streamed) and ledger["payload_bytes"]==e["streamed_transformer_bytes"]
            and all(row["commands"]==1 and row["payload_bytes"]==base["unit_bytes"][row["unit"].split(".")[1]]
                    for row in entries),"wrong active slots, prefetch, order or actual transfer bytes")
    exact([row["shards"] for row in entries],[layout["shards"][key] for key in streamed],
          "actual streaming source or destination differs from the canonical 70B layout")
    if not prefix:
        require(not {"resident_entries","resident_completion"}.intersection(ledger),"unexpected resident evidence")
        return
    cursor = base["resident_payload_bytes"]
    dims = spec.shapes()
    rows = []
    for unit, names in resident.items():
        shards, consumers = [], {}
        for name in names:
            nbytes = 2*math.prod(dims[name])
            shards.append([name,"bfloat16",layout["host"][name],nbytes,cursor])
            consumers[name] = [[[1],1 if tick else g3.INPUT]]
            cursor += nbytes
        rows.append(dict(unit=unit,shards=shards,consumers=consumers))
    require(cursor==e["resident_total_bytes"], "70B arena extent")
    exact(ledger["resident_entries"],rows,"resident offset, owner, row count or shard mismatch")
    exact(ledger["resident_completion"],dict(device="cuda:0",event_complete=True,ordered_by="last_streamed_event"),
          "unconfirmed resident compute")


def check_work(work, run, arm, original, tokens):
    from .native_d2_identity import validate_work
    entry = run["entry"]
    p = work["placement"]
    plan = p["execution_plan"]
    prefix = spec.ARMS[arm][0]
    dims = spec.shapes()
    require(p["store_mode"]=="pinned_staging" and p["slot_count"]==2
            and p["store_generation"]==run["store_generation"]
            and p["streamed"]==spec.units(prefix,g3.LAYERS) and p["resident"]==spec.units(0,prefix)
            and plan["aliases"]=={} and plan["weights"].keys()==dims.keys()
            and all(w["storage_shape"]==w["logical_shape"]==dims[name] and w["storage_dtype"]=="bfloat16"
                    for name,w in plan["weights"].items()) and work["projection"]=="ordinary_selected"
            and len(work["calls"])==len(work["physical_work"])==g3.OUTPUT,
            "foreign generation, geometry, alias or placement")
    canonical = check_layout(plan)
    work["entry_identity"] = entry
    validate_work(work,g3.LAYERS,entry["writer"],g3.VOCAB,"resident",
                  prompt_lengths={1:g3.INPUT},hidden_size=g3.HIDDEN)
    fences = set()
    for i, event in enumerate(work["events"]):
        tick, layer = divmod(i,g3.LAYERS)
        engine = "native_practical_sdpa" if tick else "gather_sdpa_prefill"
        fence = event["completion_fence_id"]
        require(event["tick"]==tick and event["layer"]==layer and event["status"]=="completed"
                and event["fallback"] is False and event["unresolved_error"] is False
                and event["engine_invoked"] is True and event["request_ids"]==[1]
                and event["engine"]==event["dispatcher_backend"]==event["dispatcher_selected"]==engine
                and fence and fence!="unavailable" and fence not in fences,"missing or changed attention fence")
        fences.add(fence)
    for tick,(call,physical) in enumerate(zip(work["calls"],work["physical_work"],strict=True)):
        ids = [tokens[tick-1]] if tick else original["prompt_tokens"]
        start = g3.INPUT+tick-1 if tick else 0
        require(call["tick"]==tick and call["ids"]==[ids] and call["owners"]==call["request_ids"]==[1]
                and call["selected"]==[tokens[tick]] and call["phase"]==("decode" if tick else "prefill")
                and call["positions"]==[list(range(start,start+len(ids)))],"70B input, page boundary or delivery")
        check_transfers(physical["transfers"],canonical,arm,tick)
    return check_bytes(work["byte_checks"],arm,original["prompt_tokens"],tokens)


def check_request(sample, rid, arm, body, tokens):
    e = spec.expected(arm)
    exact(sample["request"],dict(body,request_id=rid),"ordinary request or timing inputs changed")
    require(sample["done"]==dict(status="finished",finish_reason="length",output_tokens=g3.OUTPUT)
            and len({s["thread"] for s in sample["steps"]})==1
            and len(sample["steps"])==g3.OUTPUT and 0<sample["elapsed_s"]<math.inf,"wrong request termination")
    cleanup = ("active_requests","kv_pool_allocated_pages","total_pin_count",
               "pending_append_fences","pending_attention_fences","provider_fallback_count")
    exact(sample["cleanup"],dict.fromkeys(cleanup,0),"undrained KV runtime")
    a = sample["attention"]
    require(a["total_calls"]==g3.LAYERS*g3.OUTPUT*rid and a["configured_prefill_calls"]==g3.LAYERS*rid
            and all(a[k]==0 for k in ("failed_calls","pending_calls","unresolved_error_calls","fallback_calls")),
            "partial attention or fallback")
    prior = 0
    measured = 0
    for tick,s in enumerate(sample["steps"]):
        count = (rid-1)*g3.OUTPUT+tick+1
        payload, commands = e["streamed_transformer_bytes"], e["streamed_units"]
        require(s["step"]==tick and type(s["token"]) is int and s["token"]==tokens[tick]
                and s["phase"]==s["copy_phase"]==("decode" if tick else "prefill") and s["capture"] is (rid==1)
                and s["owners"]==[rid] and s["starts"]==[g3.INPUT+tick-1 if tick else 0]
                and s["lengths"]==[1 if tick else g3.INPUT] and s["fusions"]==[]
                and s["precision_count"]==count and prior<s["elapsed_s"]<=sample["elapsed_s"]
                and s["embedding"]==(1 if tick else g3.INPUT)*g3.HIDDEN*2
                and s["copy_payload"]==payload and s["copy_commands"]==commands,
                "70B timed step or token mismatch")
        exact(s["counters"],dict(scope="streamed_transformer_units_only",physical_pcie_bytes=None,
                 cumulative_completed_copy_payload_bytes=count*payload,cumulative_completed_copy_commands=count*commands,
                 completed_work_items=count,capture_errors=0,failed_or_quarantined=False,
                 owned_transfer_slots_live=0,unproved_transfer_slots=0),"incorrect copy counters or undrained slot")
        measured += s["copy_payload"]+s["embedding"]
        prior = s["elapsed_s"]
    require(measured==e["request_h2d_bytes"],"inconsistent H2D accounting")
    return measured


def service_times(folder, report, arm, checkpoint, samples):
    from layer_streaming.timing import config_fingerprint
    startup,*requests,shutdown = [json.loads(line,object_pairs_hook=g3._unique)
                                  for line in (folder/"service.jsonl").read_bytes().splitlines()]
    init = startup["c6_initialization"]
    cfg = init["resource_config"]
    limits = spec.controls(arm)
    ready = init["timestamps_seconds"]["ready"]
    started = init["timestamps_seconds"]["init_start"]
    require(startup["event"]=="service_startup" and startup["rank"]==0 and startup["device"]=="cuda"
            and cfg["model_type"]=="llama" and cfg["device"]=="cuda:0" and cfg["checkpoint"]==checkpoint
            and cfg.get("resident_prefix_layers")==limits.get("resident_prefix_layers")
            and cfg["policy"]["prefetch_depth"]==limits["prefetch_depth"] and cfg["policy"]["slot_count"]==2
            and cfg["policy"]["embedding_mode"]=="streamed" and cfg["policy"]["lm_head_mode"]=="resident"
            and all(cfg[k+"_bytes"]==limits[k+"_mib"]*g3.MIB for k in ("gpu_weight_budget","pinned_budget"))
            and all(cfg["kv_"+k]==limits[k] for k in ("page_size","page_count"))
            and init["config_fingerprint"]==config_fingerprint(cfg) and started<ready
            and init["initialization_seconds"]==ready-started
            and shutdown==dict(event="service_shutdown",rank=0,kv_allocated_pages=0)
            and sum(s["elapsed_s"] for s in samples)<=report["elapsed_s"]<math.inf,
            "wrong service budget, initialization or shutdown")
    times = []
    prior = ready
    for rid,(record,sample) in enumerate(zip(requests,samples,strict=True),1):
        t = record["timing"]
        clock = t["timestamps_seconds"]
        start,first,last,end = (clock[k] for k in ("request_start","first_token","last_token","request_end"))
        require(record["event"]=="request_timing" and record["request_id"]==rid
                and t["config_fingerprint"]==init["config_fingerprint"]
                and t["scope"]=="in_process_to_service_queue" and t["actual_new_tokens"]==g3.OUTPUT
                and prior<=start<first<last<=end and t["request_ttft_seconds"]==first-start<=sample["steps"][0]["elapsed_s"]
                and t["measurement_kind"]=="complete_generate" and t["clock_domain"]=="process_monotonic_perf_counter"
                and t["warm_ttft_seconds"]==first-start
                and t["cold_first_token_seconds"]==(first-started if rid==1 else None)
                and t["generation_seconds"]==end-start<=sample["elapsed_s"]
                and t["decode_tokens_per_second"]==(g3.OUTPUT-1)/(last-first)
                and t["output_tokens_per_second"]==g3.OUTPUT/(end-start)
                and last-start<=sample["steps"][-1]["elapsed_s"],"timing clocks, identity or token count")
        prior = end
        if rid>1:
            times.append(dict(ttft_s=first-start,decode_s=last-first,decode_tokens_s=(g3.OUTPUT-1)/(last-first),
                              generation_s=end-start,elapsed_s=sample["elapsed_s"]))
    return dict(scope="in_process_to_service_queue",warmup_requests=1,timed=times,initialization_s=ready-started,
                mean_ttft_s=math.fsum(t["ttft_s"] for t in times)/len(times),
                decode_tokens_s=(g3.OUTPUT-1)*len(times)/math.fsum(t["decode_s"] for t in times))


def resources(report, arm, binding, plan, reference, original_entry):
    from layer_streaming.benchmarking import comparison_fingerprint
    run = report["run"]
    cfg = plan["controls"][arm]
    e = spec.expected(arm)
    b = cfg["receipt"]["ranks"][0]["streaming_budget"]
    entry = dict(original_entry,configured_limits=spec.controls(arm))
    del entry["plan_sha256"]
    entry["plan_sha256"] = comparison_fingerprint(entry)
    exact(run["entry"],entry,"different Native implementation, writer, checkpoint or execution contract")
    exact(run["loaded"],reference["loaded"],"HF and Native weight inventories differ")
    exact(run["placement"],spec.placement(arm),"different runtime placement")
    require(type(run["store_generation"]) is int and run["store_generation"]>=0
            and run["prefetch_depth"]==e["prefetch_depth"] and run["physical_pcie_bytes"] is None
            and run["pinned"]==b["host_pinned_bytes"],"generation, pinned or depth mismatch")
    exact(run["startup"],dict(store_generation=run["store_generation"],device="cuda:0",
          commands=e["resident_commands"],payload_bytes=e["resident_total_bytes"],
          transformer_commands=e["prefix"]*7,transformer_bytes=e["resident_matrix_bytes"],
          arena_bytes=e["resident_total_bytes"]),"startup load bytes, commands or arena changed")
    exact(run["stats"],dict(transfer_units=g3.LAYERS*4,slot_count=2,transfer_slot_bytes=e["slot_bytes"],
          workspace_bytes_per_slot=0,device_transfer_slots_bytes=b["gpu_transfer_slots_bytes"],
          device_dequant_workspaces_bytes=0,resident_bytes=e["resident_total_bytes"],
          resident_transformer_weight_bytes=e["resident_matrix_bytes"],
          streamed_transformer_weight_bytes=e["streamed_transformer_bytes"],weight_gpu_bytes=b["gpu_weight_bytes"]),
          "runtime reservations disagree with service plan")
    host = b["host_total_bytes"]+spec.CHUNK
    reserve = max(binding["limits"]["min_free_mib"],g3.LIMITS["safety_margin_mib"])*g3.MIB
    require(report["card"]==reference["physical_card"] and report["hardware"]==reference["card"]
            and report["reserve"]==reserve and report["host_available"]>=host
            and (report["cgroup_free"] is None or report["cgroup_free"]>=host)
            and (report["memlock"]==-1 or report["memlock"]>=8*g3.GIB)
            and 0<report["rss_peak"]<=g3.LIMITS["host_budget_mib"]*g3.MIB
            and b["gpu_weight_bytes"]<=report["allocated"]<=report["reserved"]<=report["free_cuda"]-reserve
            and b["gpu_total_bytes"]-g3.LIMITS["safety_margin_mib"]*g3.MIB<=report["free_cuda"]-reserve
            and report["free_cuda"]<=report["total_cuda"]<=report["card"]["physical_vram_bytes"],
            "wrong hardware or observed memory exceeds held reservations")


def window(root, binding, action, receipt, path, pins, *, physical=None, prior=0):
    from .practical_monitor import supervised
    label = "large-plus-"+action
    launch = g3._load(root.parent/(label+"-launch.json"))
    cmd = launch["argv"]
    expected = ["-B","-m","tools.t06_large",action,"--models",str(path.parent),"--pins",str(pins),
                "--out",str(root)]
    require(cmd[1:] in (expected,expected+["--g3",str(root.parent/"large")])
            and launch["label"]==label and launch["session_id"]==binding["session_id"]
            and g3._load(root.parent/"binding.json")==binding and launch["completed"] is True
            and launch["exit_code"]==0 and launch["log_sha256"]==g3._digest(root.parent/(label+".log"))
            and type(receipt["pid"]) is int and launch["pid"]==receipt["pid"]>0
            and type(receipt["started_ns"]) is type(receipt["ended_ns"]) is int
            and max(prior,binding["issued_at"])<=launch["start"]<=receipt["started_ns"]/1e9
            <receipt["ended_ns"]/1e9<=launch["end"]<binding["authorization"]["expires_at"],
            "wrong G3+ command, process, lease or time window: "+action)
    if physical is not None:
        supervised(root.parent,label,binding,physical)
    return launch["end"]


def receipt(root, action, binding, prepared):
    from .t06_large_run import FILES
    folder = root/action
    require(not folder.is_symlink() and folder.is_dir() and not (folder/"complete.json").is_symlink(),
            "missing or foreign actor directory")
    item = g3._load(folder/"complete.json")
    names = ("admission.json","reference.json","raw.pt") if action=="hf" else FILES
    exact(item,dict(_snapshot(binding,action),files=_files(folder,names),
          prepared_sha256=prepared,pid=item["pid"],started_ns=item["started_ns"],ended_ns=item["ended_ns"]),
          "changed G3+ actor evidence")
    return item


def compare_arm(root,arm,binding,ticket,origin,plan,reference,hf_rows,policy,actor):
    import torch
    from layer_streaming.execution_precision import verify_observations
    folder = root/arm
    report = g3._load(folder/"run.json")
    require(report["pid"]==actor["pid"] and all(report[k]==v for k,v in _snapshot(binding,arm).items())
            and report["entry_sha256"]==ticket["files"][arm+"-entry.json"],"unbound Native actor")
    resources(report,arm,binding,plan,reference,origin["run"]["entry"])
    run = report["run"]
    rows = torch.load(folder/"logits.pt",map_location="cpu",weights_only=True)
    comparison = numerical(rows,hf_rows)
    tokens = comparison["candidate_tokens"]
    body = g3._load(root.parent/"large"/"request.json")
    verified = check_work(g3._load(folder/"work.json"),run,arm,body,tokens)
    samples = [run["diagnostic"],*run["timed"]]
    require(len(run["timed"])==spec.COUNTS["timed"]
            and all(a["started_ns"]<b["started_ns"] for a,b in zip(samples,samples[1:]))
            and actor["started_ns"]<samples[0]["started_ns"]<samples[-1]["started_ns"]<actor["ended_ns"],
            "missing or misordered ordinary requests")
    payloads = [check_request(sample,i,arm,body,tokens) for i,sample in enumerate(samples,1)]
    steps = [s for sample in samples for s in sample["steps"]]
    # An idle non-fused service may start a new pump thread between requests.
    require(verify_observations(steps,report["hardware"],pid=actor["pid"])==policy,
            "actual Native worker precision differs from HF")
    perf = service_times(folder,report,arm,plan["checkpoint"],samples)
    return rows,dict(pid=actor["pid"],comparison=comparison,performance=perf,request_h2d_bytes=payloads,
                     startup=run["startup"],diagnostic_weight_bytes_checked=verified,
                     prefetch_depth=run["prefetch_depth"],placement=run["placement"],
                     peaks={k:report[k] for k in ("allocated","reserved","rss_peak")},
                     same_as_g3_tokens=tokens==ticket["original_tokens"])


def grade(root,binding,path,pins):
    from layer_streaming.execution_precision import verify_observations
    from . import practical_oversize_hf as hf
    from .practical_monitor import supervised
    from .practical_score import same
    require(binding["name"]=="NVIDIA L40S" and binding["mode"]=="rental" and binding["sm"]==g3.SM
            and binding["diagnostic"]["run_large"] is binding["diagnostic"]["run_large_plus"] is True
            and binding["authorization"]["host_memory_mib"]>=192*1024 and not list(root.glob("*-failure.json"))
            and root.name=="large-plus" and not root.is_symlink() and not (root/"prepared.json").is_symlink(),
            "foreign, unauthorized or failed G3+ evidence")
    plan = spec.plan(path,pins,live=True)
    ticket = g3._load(root/"prepared.json")
    exact(ticket,dict(_common(root,binding,plan),pid=ticket["pid"],started_ns=ticket["started_ns"],
                      ended_ns=ticket["ended_ns"]),"changed inputs or original G3")
    origin = g3._load(root.parent/"large"/"result.json")
    large_launch,_ = supervised(root.parent,"large",binding,origin["card"])
    require(large_launch["pid"]==origin["pid"] and large_launch["start"]<=origin["started_ns"]/1e9
            <origin["ended_ns"]/1e9<=large_launch["end"],"unbound original G3 launch")
    prior = window(root,binding,"prepare",ticket,path,pins,prior=large_launch["end"])
    prepared = g3._digest(root/"prepared.json")
    actors = {a:receipt(root,a,binding,prepared) for a in spec.ACTORS}
    ref,records = hf.validate(root/"hf",root/"hf-entry.json",root/"requests.json",root/"headers.json",binding=binding)
    reference = actors["hf"]
    require(reference["pid"]==ref["pid"] and reference["started_ns"]<=ref["started_ns"]<ref["ended_ns"]
            <=reference["ended_ns"] and ref["card"]==origin["hardware"] and ref["physical_card"]==origin["card"]
            and ref["checkpoint_sha256"]==plan["checkpoint_sha256"],"foreign HF run, device or G3 stack")
    policy = verify_observations([dict(thread=x["thread"],precision=x)
                                  for x in ref["placement"]["forward_precision"]],ref["card"],pid=ref["pid"])
    steps = origin["run"]["steps"]
    require(verify_observations(steps,origin["hardware"],pid=origin["pid"])==policy
            and [s["precision_count"] for s in steps]==[1,2,3] and len({s["thread"] for s in steps})==1,
            "original G3 and HF execution policy differ")
    pids = {origin["pid"],ticket["pid"]}
    require(len(pids)==2,"reused prepare process")
    for action,item in actors.items():
        prior = window(root,binding,action,item,path,pins,physical=ref["physical_card"],prior=prior)
        require(item["pid"] not in pids,"reused actor process")
        pids.add(item["pid"])
    arms, baseline = {}, None
    for arm in spec.ARMS:
        rows,result = compare_arm(root,arm,binding,ticket,origin,plan,ref,records[0]["logits"],policy,actors[arm])
        if baseline is None:
            baseline = rows
        arms[arm] = dict(result,bitwise_vs_stream0=same(baseline,rows))
    ok = all(a["comparison"]["passed"] and a["bitwise_vs_stream0"] and a["same_as_g3_tokens"] for a in arms.values())
    return dict(_snapshot(binding,"grade"),schema="cascade.t06.large.v1",status="PASS" if ok else "FAIL",
                scope="G3_PLUS_ONE_PROMPT_128_THREE_ORDINARY_PREDICTIONS",pins_sha256=plan["pins_sha256"],
                checkpoint_sha256=plan["checkpoint_sha256"],prepared_sha256=prepared,thresholds=spec.THRESHOLDS,
                original=ticket["original"],hf_tokens=records[0]["tokens"],hf_peaks=ref["peaks"],
                precision=policy,actors={k:v["pid"] for k,v in actors.items()},arms=arms,
                evidence={k:g3._digest(root/k/"complete.json") for k in actors},last_actor_end=prior,
                physical_pcie_bytes=None,performance_qualification=False)


def verify_saved(root,binding,config):
    """Re-open the checkpoint, verify each raw trace and recompute the grade."""
    require(not (root/"result.json").is_symlink(),"foreign G3+ result")
    result = g3._load(root/"result.json")
    paths = config["paths"]
    path = _path(Path(paths["models"]))
    pins = Path(paths["pins"])
    require(config["pins_sha256"]==g3._digest(pins) and result["status"]=="PASS",
            "unapproved pins or nonpassing G3+")
    expected = grade(root,binding,path,pins)
    exact(result,dict(expected,pid=result["pid"],started_ns=result["started_ns"],ended_ns=result["ended_ns"]),
          "G3+ summary differs from raw reassessment")
    require(result["pid"] not in result["actors"].values(),"grade ran in a candidate actor")
    window(root,binding,"grade",result,path,pins,prior=result["last_actor_end"])
    return result
