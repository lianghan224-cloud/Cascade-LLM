"""One-request, ordinary service comparison against independent Accelerate CPU offload.

Each process owns a fresh server. Only the final Prefill position and actual
Decode deliveries are compared. A fork ends the shared history. This narrow
check does not stand in for a model suite or a release grade.
"""
import argparse
import os
from pathlib import Path

from . import practical_oversize_hf as hf
from .practical_bench import binding_digest, read, require, save, sha

OWNER = "oversize"
ROLE = "free-ordinary"
REPEATS = ("ordinary", "repeat")


def case_for(manifest, record):
    """Use the D2 case contract. The free arm consumes its own previous token."""
    from layer_streaming.entry_manifest import BASE
    from .release_d2_evidence import case_check
    limits = {**BASE, **manifest["limits"]}
    native = manifest["native"]
    require("prefill_batch_tokens" in native, "oversize arm requires an explicit prefill budget")
    prompt, tail = record["prompt"], record["tokens"][:-1]
    budget = {k:limits[k] for k in ("max_active","prefill_chunk_tokens","page_count","page_size")}
    budget.update(max_batch_requests=limits["max_batch_size"],
                  max_batch_tokens=native["prefill_batch_tokens"],
                  max_context_tokens=native["max_context"])
    case = dict(schema="cascade.d2.case.v1", case_id=OWNER, panel="boundary", limits=budget,
                requests=[dict(id=OWNER, prompt_ids=prompt, forced_ids=tail)],
                assertions=dict(required_widths=[1],
                    require_chunked_prefill=len(prompt)>min(budget["prefill_chunk_tokens"],budget["max_batch_tokens"]),
                    require_cross_page=len(prompt)+len(tail)>budget["page_size"]))
    case_check(case)
    return case


def numerical(reference, first, repeat, installed):
    """Score every comparable delivery, including the first differing prediction."""
    import torch
    from .practical_score import aggregate, measure, same
    truth = reference["logits"].float()
    require(truth.ndim == 2 and len(truth) >= 2 and truth.shape[1] >= 10 and
            truth.argmax(-1).tolist() == reference["tokens"], "bad reference rows")
    for rows in (truth,first,repeat):
        require(rows.dtype == torch.float32 and rows.device.type == "cpu" and rows.shape == truth.shape
                and torch.isfinite(rows).all().item(), "missing, nonfinite or wrong full-vocabulary rows")
    tokens = first.argmax(-1).tolist()
    rows = []
    fork = None
    for i,(x,y) in enumerate(zip(first,truth,strict=True)):
        m = measure(x,y)
        rows.append(dict(m,index=i,position=len(reference["prompt"])-1+i,phase="decode" if i else "prefill"))
        if m["candidate"] != m["hf"]:
            fork = i
            break
    phases = dict(prefill=aggregate(rows[:1]),decode=aggregate(rows[1:]) if len(rows)>1 else None)
    serial = same(first,repeat)
    delivered = installed == tokens
    complete = len(rows)==len(truth)
    return dict(positions=rows,by_phase=phases,first_divergent_generated_index=fork,
                hf_tokens=reference["tokens"], candidate_tokens=tokens, installed_tokens=installed,
                serial_independent_bitwise=serial, installed_equal=delivered,
                strict_diagnostic=complete and all(x["strict_pass"] for x in phases.values()),
                practical=bool(complete and serial and delivered and all(x["practical_pass"] for x in phases.values())))


def observe_server(service):
    """Executed on the actual private server, after draining and before unloading."""
    import resource
    import torch
    from .d3_observe import runtime_id, loaded_weights
    from .practical_device import active
    binding = active(os.environ)
    scheduler = service.scheduler
    require(not scheduler.requests and not scheduler.active and not scheduler.queued and
            not service.streams and not service.cleanup_errors, "incomplete oversize service drain")
    runtime = runtime_id(service)
    store = scheduler.model_runtime.store
    if store.plan.source_names:
        runtime["source_weights"] = loaded_weights((store.plan.source_name(k), store.view(k))
                                                  for k in store.plan.weights)
    require(active(os.environ) == binding, "oversize grant changed")
    return dict(runtime=runtime, binding=binding_digest(binding), source_sha256=sha(Path(__file__)),
                host_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                allocated=torch.cuda.max_memory_allocated(0), reserved=torch.cuda.max_memory_reserved(0))


def capture(args):
    from .practical_device import active, visible_identity
    binding = active(os.environ)
    visible_identity(binding)
    import torch
    from .native_sdpa_capture import collect
    from layer_streaming.entry_manifest import SDPA
    entry = read(args.manifest)
    ref = read(args.root/"hf"/"reference.json")
    raw = args.root/"hf"/"raw.pt"
    require(entry["profile"] == SDPA and entry["native"]["sm"] == binding["sm"]
            and ref["session_id"] == binding["session_id"] and ref["scope"] == "SHARED"
            and ref["allocation_sha256"] == binding_digest(binding)
            and all(ref[k]==v for k,v in hf.evidence_files(args.manifest,args.requests,args.headers).items())
            and ref["raw_sha256"] == sha(raw), "missing HF run from this session or changed input")
    checkpoint = (args.manifest.parent/entry["checkpoint"]).resolve(strict=True)
    cfg = hf.geometry_config(checkpoint)
    prompt, count = hf.fixed_request(read(args.requests),cfg,entry["native"]["max_context"])
    record, = torch.load(raw, map_location="cpu", weights_only=True)
    require(record["prompt"]==prompt and len(record["tokens"])==count, "different HF prompt or length")
    state = hf.host_state()
    state["free_cuda"], state["total_cuda"] = torch.cuda.mem_get_info(0)
    from layer_streaming.entry_manifest import GPU
    effective = dict(entry,limits={**GPU,**entry["limits"]})
    plan = hf.budget(effective,cfg,prompt,count,read(args.headers),binding,state)
    torch.cuda.set_per_process_memory_fraction((state["free_cuda"]-plan["reserve"])/state["total_cuda"],0)
    torch.cuda.reset_peak_memory_stats(0)
    case = args.root/(args.action+"-input.json")
    save(case,case_for(entry,record))
    collect(case,args.manifest,args.root/args.action,[ROLE],single_greedy=observe_server)

def actor_evidence(folder, runs, binding, physical):
    from .practical_monitor import supervised
    require(len(runs)==3 and len({x["pid"] for x in runs})==3,
            "reference and both candidates must be separate processes")
    previous = binding["issued_at"]
    result = []
    for label,run in zip(("over-reference","over-ordinary","over-repeat"),runs,strict=True):
        record, (actor,) = supervised(folder,label,binding,physical)
        require(previous <= actor["start"] <= run["started_ns"]/1e9 < run["ended_ns"]/1e9 <= actor["end"]
                and run["pid"]==actor["pid"], "wrong process or observation outside launch")
        previous = actor["end"]
        result.append(dict(actor, launch_sha256=sha(folder/(label+"-launch.json"))))
    return result


def load_candidate(folder, case, manifest, ref, binding, installed):
    import torch
    from layer_streaming.entry_manifest import BASE,GPU,SDPA
    from layer_streaming.model_config import load_local_model_config
    from layer_streaming.model_registry import resolve_model
    from .native_d2_identity import native_identity,validate_work
    from .practical_score import check_sources
    from .qualify_generic_decode import ROOT
    from .release_d2_evidence import validate_runs
    from .release_d2_routes import validate_sdpa_operands
    from .soak_route_proof import verify_weights

    observed = read(folder/"observed.json")
    path = folder/(ROLE+".pt")
    cfg = read(manifest)
    model = load_local_model_config((manifest.parent/cfg["checkpoint"]).resolve())
    resolved = resolve_model(model)
    heads = resolved.family.dense_math.heads(model)
    storage = "streamed" if resolved.adapter().declare_research_batch_model(model).dense_numerics.stream_lm_head else "resident"
    stamp = native_identity(binding["sm"])
    check_sources(observed,ROOT,ref["version"],stamp)
    require(observed["session_id"]==binding["session_id"] and observed["policy_sha256"]==binding["policy_sha256"]
            and {"tools/d3_capture.py","tools/d3_operand_proof.py","tools/replay_validation_service.py",
                 "layer_streaming/service.py","layer_streaming/chat.py"} <= observed["runtime_sources"].keys()
            and observed["scope"]=="DIAGNOSTIC_ONLY" and observed["operator"]==cfg["profile"]==SDPA
            and observed["card"]==ref["card"] and observed["torch"]==ref["torch"]
            and observed["storage"]==storage and observed["hidden_size"]==model.hidden_size
            and observed["case_sha256"]==sha(folder/"case.json") and read(folder/"case.json")==case
            and observed["entry_sha256"]==sha(folder/"entry.json")==sha(manifest)
            and observed["started_ns"]<observed["ended_ns"] and set(observed["roles"])=={ROLE},
            "wrong ordinary capture, reference or source")
    proof = observed["roles"][ROLE]
    require(sha(path)==proof["digest"], "changed oversize rows")
    cap = torch.load(path,map_location="cpu",weights_only=True)
    limits = {**BASE,**GPU,**cfg["limits"]}
    entry = cap["entry_identity"]
    require(proof["entry"]==entry==installed and proof["events"]==len(cap["events"])
            and proof["end_pages"]==cap["kv_allocated_at_end"]==0
            and entry["configured_limits"]==limits and entry["native"]==cfg["native"]
            and all(entry[k]==ref[k] for k in ("checkpoint_sha256","weights_sha256",
                                               "model_config_sha256","tokenizer_sha256"))
            and entry["plan_sha256"]==binding_digest({k:v for k,v in entry.items() if k!="plan_sha256"})
            and entry["phase_providers"]==dict(prefill="gather_sdpa_prefill",decode=SDPA)
            and entry["writer"]==stamp["writer"] and entry["production_admitted"] is False
            and observed["chunk_bytes"]==limits["vocab_chunk_mib"]*hf.MIB, "wrong installed execution identity")
    witness = cap["runtime_observation"]
    runtime = witness["runtime"]
    require(runtime["device_type"]=="cuda" and runtime["card"]==ref["physical_card"]
            and runtime["torch"]==ref["torch"] and runtime["transformers"]==ref["transformers"]
            and entry["executor"].endswith("."+runtime["executor"]) and entry["runtime"].endswith("."+runtime["runtime"])
            and witness["binding"]==binding_digest(binding) and witness["source_sha256"]==sha(Path(__file__))
            and 0 < witness["host_peak"] <= ref["budget"]["host"]
            and 0 < witness["allocated"] <= witness["reserved"] <= runtime["card"]["cuda_visible_bytes"]-ref["budget"]["reserve"],
            "wrong Native runtime or resource envelope")
    loaded = runtime.get("source_weights",runtime["weights"])
    verify_weights(ref["inventory"],loaded)
    require(loaded==ref["loaded"] and
            runtime["weights"]["unique_payload_multiset_sha256"]==loaded["unique_payload_multiset_sha256"],
            "HF and Native loaded different tensor data")
    require(proof["run"]==validate_runs(case,cap,"free",practical=True,ordinary=True)
            and all("output_indices" in call for call in cap["calls"]), "incomplete ordinary trace")
    geometry = (heads.query_heads,heads.key_value_heads,heads.head_dim)
    physical = validate_sdpa_operands(cap["calls"],cap["events"],ref["layers"],geometry)
    require(proof["physical"]==physical, "changed SDPA operand witness")
    validate_work(cap,ref["layers"],entry["writer"],ref["vocab"],storage,hidden_size=model.hidden_size,
                  chunk_bytes=observed["chunk_bytes"],prompt_lengths={OWNER:len(case["requests"][0]["prompt_ids"])})
    payload = sum(step["transfers"]["payload_bytes"] for step in cap["physical_work"])
    require(payload>0 and cap["placement"]["streamed"], "no actual weight stream in over-VRAM run")
    return cap["raw"][OWNER], dict(run=observed["run_id"],pid=observed["pid"],
           started_ns=observed["started_ns"],ended_ns=observed["ended_ns"],
           observed_sha256=sha(folder/"observed.json"), raw_sha256=proof["digest"],physical=physical,
           runtime=runtime,software_transformer_h2d_bytes=payload,
           peaks={k:witness[k] for k in ("host_peak","allocated","reserved")})


def grade(args):
    from .entry_probe import verify_installed_monitor, compare_deliveries, verify_streams
    from .over_vram_qualification import assess
    env = args.environment
    binding = read(env/"binding.json")
    base = args.root
    ref, (record,) = hf.validate(base/"hf",args.manifest,args.requests,args.headers,binding=binding)
    case = case_for(read(args.manifest),record)
    installed = base/"installed"
    run = read(installed/"run.json")
    cli = read(installed/"cli.json")
    http = read(installed/"http.json")
    smoke = read(installed/"oversize.json")
    monitor = verify_installed_monitor(installed,binding)
    requests = read(args.requests)
    streams = verify_streams(installed,requests,http)
    control = compare_deliveries(requests,cli["results"],http,None,vocab=ref["vocab"])
    stored = read(installed/"comparison.json")
    require(run["allocation"]==binding and run["uuid"]==binding["uuid"] and run["wheel"]==sha(args.wheel)
            and run["manifest"]==read(args.manifest) and run["requests"]==requests
            and cli["identity"]==http["identity"] and all(stored[k]==v for k,v in control.items())
            and smoke["exceeds_card"] is True and smoke["numerical_qualification"] is False
            and smoke["gpu_uuid"]==binding["uuid"] and smoke["bytes"]==ref["inventory"]["payload_bytes"]
            and smoke["card_bytes_from_mib"]==monitor==ref["physical_card"]["nvidia_smi_mib"]*hf.MIB,
            "foreign service or oversize smoke evidence")
    captures = [load_candidate(base/key,case,args.manifest,ref,binding,cli["identity"]) for key in REPEATS]
    (a,left),(b,right) = captures
    require(left["runtime"]==right["runtime"] and left["run"]!=right["run"]
            and left["physical"]==right["physical"], "inconsistent or repeated trial")
    observed = actor_evidence(env,[ref,left,right],binding,ref["physical_card"])
    verdict = numerical(record,a,b,http["rows"][0])
    capacity = assess(ref["inventory"],ref["loaded"],ref["physical_card"],binding["uuid"],qualified=verdict["practical"])
    result = dict(scope="SHARED_SINGLE_GREEDY_OVERSIZE",reference_sha256=sha(base/"hf"/"reference.json"),
                  session_id=binding["session_id"], version=ref["version"], wheel=run["wheel"],
                  monitor_sha256=sha(env/"live.jsonl"),installed_monitor_sha256=sha(installed/"monitor.jsonl"),
                  processes=observed, streams=streams, capacity=capacity, trials=[left,right], service=control, numerical=verdict,
                  full_model_qualification=False, production_admitted=False)
    save(args.report,result)
    return 0 if capacity["claim"] and verdict["practical"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("action",choices=(*REPEATS,"grade"))
    for key in ("root","manifest","requests","headers"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("wheel","environment","report"):
        p.add_argument("--"+key,type=Path)
    args = p.parse_args(argv)
    if args.action=="grade":
        if not args.environment or not args.wheel or not args.report:
            p.error("grade requires --environment, --wheel and a fresh --report")
        return grade(args)
    capture(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
