"""G4 only. Paired teacher-forced compact Dense runs on a supervised L40S.

Use --inputs SUITE --sha256 DIGEST --out NEW_DIR. With --plan-only no
framework, checkpoint, authorization or device is opened. Instrumented timings
include observation and full-vocabulary readback. No release grade is issued.
"""
import argparse
from contextlib import ExitStack
import gc
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time
from unittest.mock import patch

from .l40s_suite import MODELS, NEW, read, sha, verify
from .practical_device import active, require, visible_identity
from .practical_device_evidence import _load, binding_tag, validate_gemm_shapes
from .release_d2_evidence import case_check
from . import r6_diagnostic as r6

SCENE = "p128"
MODES = ("requestwise", "packed_live_rows")
BOUND = ("uuid", "sm", "name", "session_id", "policy_sha256")


def plan(root, digest):
    verify(root, digest)
    panels = {}
    for key in MODELS:
        panel = root/key/SCENE
        case, entry = read(panel/"case.json"), read(panel/"entry.json")
        requests = case_check(case)
        require(case["case_id"] == SCENE and entry["profile"] == NEW and entry["native"]["sm"] == "sm89"
                and [len(r["prompt_ids"]) for r in requests] == [127, 128, 129]
                and all(len(r["forced_ids"]) == 3 and not r.get("admit_tick", 0)
                        and r.get("cancel_tick") is None for r in requests)
                and case["limits"]["prefill_chunk_tokens"] == entry["limits"]["prefill_chunk_tokens"] == 64
                and case["limits"]["max_batch_tokens"] == entry["native"]["prefill_batch_tokens"] == 192,
                "expected the original compact p128 workload")
        panels[key] = dict(case_sha256=sha(panel/"case.json"), entry_sha256=sha(panel/"entry.json"),
                           checkpoint_sha256=entry["checkpoint_sha256"],
                           inputs=sum(len(r["prompt_ids"])+len(r["forced_ids"]) for r in requests),
                           projected_rows=sum(1+len(r["forced_ids"]) for r in requests))
    return dict(schema="cascade.l40s.compute.v1", scope="G4_DIAGNOSTIC_ONLY", qualification=False,
                suite_sha256=digest, scene=SCENE, modes=list(MODES), panels=panels,
                trajectory="teacher_forced_selected_rows",
                timing="instrumented_work_item_including_observation_and_logit_readback")


def _lease(previous=None):
    from .l40s_device import _admit
    binding = active(os.environ)
    _admit(binding)
    grant = binding.get("diagnostic")
    require(isinstance(grant, dict) and grant.get("compute_compare") is True
            and (previous is None or previous == binding), "missing or changed compute comparison grant")
    return binding


def _save(path, value):
    temp = path.with_suffix(".partial")
    with temp.open("x", encoding="utf8") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))
    temp.replace(path)


def _routes(steps, events, layers):
    wanted = [(s, i) for s in steps for i in range(layers)]
    require(wanted and len(wanted) == len(events), "missing attention completion")
    fences = set()
    for (step, layer), event in zip(wanted, events, strict=True):
        provider = NEW if step["phase"] == "decode" else "gather_sdpa_prefill"
        fence = event["completion_fence_id"]
        require(event["status"] == "completed" and event["fallback"] is False
                and event["execution_path"] == "paged_dispatcher" and event["route_result"] == "engine_returned"
                and event["unresolved_error"] is False and event["engine_invoked"] is True
                and event["engine"] == event["dispatcher_backend"] == event["dispatcher_selected"] == provider
                and event["layer"] == layer and event["request_ids"] == step["owners"]
                and isinstance(fence, str) and fence and fence != "unavailable" and fence not in fences,
                "unexpected SDPA route, owner or completion")
        fences.add(fence)


def _observe(scheduler, identity, case, mode, binding, folder, *, arm=None, card=None, trials=None,
             records=None, expected=None, producer=None, base=False):
    spec=None if base else binding["diagnostic"].get("fusion")
    ARMS,_,_=r6.layout(spec)
    names=r6.variants(spec).get(arm,[])
    from . import t05_capture as cap
    label=arm or mode
    attention=ARMS[arm][1] if arm else "requestwise"
    grouped=attention=="bucketed_sdpa"
    monitor=None
    import torch
    from layer_streaming.execution_precision import observe,verify_observations
    from .t06_gemm_proof import plan_receipt
    from layer_streaming import batch_scheduler as bs
    from layer_streaming.chat import SamplingConfig
    from layer_streaming.dense_compute import capture_gemm_shapes
    from .d3_capture import diagnostic_profiler, physical_witness
    from .d3_operand_proof import attach, verify_tick
    from .native_varlen_http_capture import RouteSink
    from .release_d2_routes import SDPA_OP

    ex, kv = scheduler.executor, scheduler.kv_runtime
    requests = case_check(case, ex.config.vocab_size)
    require(ex.dense_compute_mode == (None if mode == MODES[0] else mode)
            and ex.requestwise_linear is (mode == MODES[0]) and identity["device"] == "cuda:0"
            and identity["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=NEW)
            and identity["production_admitted"] is False, "wrong executor or service route")
    geometry = [kv.num_query_heads, kv.num_kv_heads, kv.head_dim]
    steps, events, outputs = [], [], {}
    sink = RouteSink()
    kv.enable_attention_route_events(sink)
    storage = "streamed" if ex.vocab_runtime is not None and ex.vocab_runtime.vocab.stream_lm_head else "resident"
    work = bs.run_batch_work_item
    cursors = [0]*len(requests)
    doc = dict(mode=mode, identity=identity, geometry=geometry, layers=kv.layer_count, device="cuda:0", storage=storage,
               binding=dict(pid=os.getpid(), **{k:binding[k] for k in BOUND}),
               hidden_size=ex.config.hidden_size, vocab_size=ex.config.vocab_size, steps=steps,
               gemm_schema="cascade.dense.linear.v1", gemm_plan=plan_receipt(expected),
               intermediate_size=ex.config.intermediate_size,events=events,routes=sink.events)
    if producer is not None:
        doc.update(producer=producer, card=card)

    if arm:
        require(ARMS[arm][0]==mode and kv.attention_backend.plan.attention_mode==attention
                and identity["native"].get("attention_mode","requestwise")==attention,"arm differs from executor")
        doc.update(arm=arm,attention_mode=attention,card=card)
        if spec is not None:
            doc.update(fusion_names=names,intermediate_size=ex.config.intermediate_size,
                       matmul_policy=r6.matmul_policy(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))
            require(ex.config.rms_norm_eps==trials["rms_norm_eps"],"mismatched layer norm")
    def measured(executor, runtime, ids, tokens, positions):
        meta = executor.kv_cache.work_item_meta
        owners, lengths = list(ids), list(map(len, tokens))
        require(executor is ex and runtime is scheduler.model_runtime and tuple(ids) == meta.request_ids
                and tuple(lengths) == meta.query_lengths, "wrong work item")
        selected = []
        for rid, submitted, pp in zip(ids, tokens, positions, strict=True):
            r = requests[rid-1]
            start, stop = cursors[rid-1], cursors[rid-1]+len(submitted)
            p = len(r["prompt_ids"])
            require(start == pp[0] and list(pp) == list(range(start, stop))
                    and list(submitted) == (r["prompt_ids"]+r["forced_ids"])[start:stop]
                    and (stop <= p if meta.phase == "prefill" else start >= p and stop == start+1),
                    "changed teacher prefix or positions")
            cursors[rid-1] = stop
            if stop >= p:
                selected.append((rid, stop-p))
        step = dict(tick=len(steps), phase=meta.phase, owners=owners, request_ids=owners,
                    submitted=[list(t) for t in tokens], positions=[list(p) for p in positions],
                    thread=threading.get_native_id(), q_lengths=lengths, input_lengths=lengths,
                    sequence_lengths=[p[-1]+1 for p in positions], operands=[], leaf_events=[],
                    tensors=[], selected_rows=selected)
        step["precision"]=observe()
        require(scheduler.precision_policy.last==step["precision"],"wrong service thread precision")
        step["start_positions"]=[p[0] for p in positions]
        if arm:
            step.update(attention_mode=attention,sdpa_events=[],page_size=kv.page_size)
            if grouped:
                step.update(operand_checks=[],inverse_checks=[])
            else:
                step["requestwise_workspace"]=0
        if spec is not None:
            require(not records, "unattributed fusion")
            step.update(rms_norm_eps=ex.config.rms_norm_eps,rotary_checks=[],
                        vocab_chunk_mib=identity["configured_limits"]["vocab_chunk_mib"])
            if storage=="streamed":
                step.update(vocab_chunk_rows=ex.vocab_runtime.vocab.chunk_rows,
                            vocab_slot_bytes=ex.vocab_runtime.device_slots[0].numel())
        steps.append(step)
        snapshots = []

        def logits(value):
            require(value.shape == (1, len(selected), doc["vocab_size"]) and value.is_cuda
                    and value.dtype == torch.float32, "missing selected full vocabulary")
            snapshots.append(value[0].detach().cpu())

        def gemm(receipt):
            events.append(dict(receipt, name="dense_gemm", tick=step["tick"],
                               thread=threading.get_native_id(), host_ns=time.perf_counter_ns()))

        first = len(events)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        context=cap.record_step(folder,step) if arm else diagnostic_profiler("cuda")
        with capture_gemm_shapes(gemm), patch.object(ex, "logits_observer", logits), context as prof:
            step["started_ns"] = time.perf_counter_ns()
            begin.record()
            result = work(executor, runtime, ids, tokens, positions)
            end.record()
            end.synchronize()
            step["ended_ns"] = time.perf_counter_ns()
        step["wall_ms"] = (step["ended_ns"]-step["started_ns"])/1e6
        step["stream_ms"] = begin.elapsed_time(end)
        require(step["wall_ms"] > 0 and step["stream_ms"] > 0 and len(snapshots) == 1,
                "invalid work duration or projection count")
        if producer is not None:
            from .practical_cuda_capture import _hash_rows
            step["selected_sha256"] = _hash_rows(snapshots[0]) if selected else []
        linears = []
        require(step["precision"]==observe(),"precision changed during forward")
        stats=runtime.transfer_stats()
        require(stats["completed_work_items"]==step["tick"]+1 and not stats["capture_errors"]
                and not stats["failed_or_quarantined"] and stats["owned_transfer_slots_live"]==0,
                "incomplete G4 slot lifecycle")
        step["transfers"]=json.loads(json.dumps(stats["last_work_item"],allow_nan=False))
        if arm:
            trace=folder/(arm+"-"+str(step["tick"])+".trace.json")
            _save(trace,prof.trace)
            step["trace_sha256"]=sha(trace)
            if spec is not None:
                require(doc["matmul_policy"]==r6.matmul_policy(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                        "BF16 reduction policy changed within the comparison")
                require(stats["cumulative_completed_copy_payload_bytes"]==
                            trials["weight_layout"]["payload"]*(step["tick"]+1),"unproved slot lifecycle")
                step["fusions"]=json.loads(json.dumps(records,allow_nan=False))
                records.clear()
            if monitor is not None:
                monitor.finish()
            linears,step["leaf_events"],step["sdpa_events"],step["device_activity"]=cap.read_step(
                prof.trace,step,layers=kv.layer_count,pid=os.getpid(),card=card,geometry=geometry,mode=attention)
        for e in (() if arm else prof.function_events):
            if e.name == "aten::linear":
                linears.append(tuple(tuple(x) for x in e.input_shapes[:2]))
            leaf = physical_witness(e, prof.function_events, step)
            if leaf is not None:
                step["leaf_events"].append(leaf)
        require(linears and linears == [(e["input_shape"], e["weight_shape"]) for e in events[first:] if e.get("implementation")!="cooperative"],
                "ATen Linear observations differ from submitted projections")
        step["aten_linear_calls"] = len(linears)
        step["aten_linear_shapes"] = linears
        for layer in range(kv.layer_count):
            from .d3_operand_proof import verify_attention
            verify_attention(step,layer,geometry,attention)
        require([rid for rid in ids if result[rid] is not None] == [r for r, _ in selected],
                "changed emission owners")
        for key, scores in zip(selected, snapshots[0], strict=True):
            rid, index = key
            require(key not in outputs and torch.isfinite(scores).all().item()
                    and int(scores.argmax()) == int(result[rid][1][0]), "invalid logit row")
            outputs[key] = scores
            step["tensors"].append(dict(name="logits", owner=rid, shape=[1, scores.numel()]))
        return result

    with ExitStack() as stack, torch.inference_mode():
        scheduler.model_runtime.enable_transfer_capture(True)
        stack.callback(scheduler.model_runtime.enable_transfer_capture, False)
        if grouped:
            monitor=cap.OperandMonitor(stack,kv,lambda:steps[-1],torch.device("cuda:0"))
        else:
            attach(stack, kv, lambda: steps[-1], torch.device("cuda:0"))
        stack.enter_context(patch.object(bs, "run_batch_work_item", measured))
        for rid, req in enumerate(requests, 1):
            scheduler.submit(rid, req["prompt_ids"], SamplingConfig(temperature=0., top_k=1,
                             max_new_tokens=1+len(req["forced_ids"])), eos_token_ids=())
        while scheduler.active or scheduler.queued:
            _lease(binding)
            tick = len(steps)
            emitted = scheduler.step()
            require(len(steps) == tick+1, "scheduler replay or missing work")
            steps[-1]["emitted"] = list(emitted.items())
            for rid, token in emitted.items():
                request = scheduler.requests[rid]
                if token is not None and request.status == "active":
                    require(request.pending_token == token, "unexpected sampling state")
                    request.pending_token = requests[rid-1]["forced_ids"][len(request.generated)-1]
        for rid, req in enumerate(requests, 1):
            emitted = scheduler.requests[rid].generated
            require(cursors[rid-1] == len(req["prompt_ids"])+len(req["forced_ids"])
                    and len(emitted) == len(req["forced_ids"])+1
                    and all(int(outputs[rid, i].argmax()) == tok for i, tok in enumerate(emitted))
                    and scheduler.retire(rid) == "finished", "incomplete teacher trajectory")
        kv.quiesce()
        kv.confirm_attention_execution()
    require(kv.page_pool.allocated_pages == 0 and not kv.request_table, "KV cleanup failed")
    _routes(steps, sink.events, kv.layer_count)
    kv.detach_attention_route_events(sink)
    doc["routes"]=list(sink.events)
    verify_observations(steps,card,pid=os.getpid())
    doc["gemm"] = validate_gemm_shapes(doc, storage, fusions=names,plan=expected)
    if spec is not None:
        doc["r6"]=r6.validate(json.loads(json.dumps(doc,allow_nan=False)),trials,names)
    require(doc["gemm"]["mode"] == mode and all(any(
        s["phase"] == phase and len(s["owners"]) > 1 for s in steps) for phase in ("prefill", "decode")),
        "missing multi-owner comparison")
    if arm:
        from .t05_factorial import activity
        doc["attention"]=activity(doc)
    raw = folder/(label+".pt")
    torch.save(dict(binding=binding_tag(doc), logits=outputs), raw)
    doc["logits_sha256"] = sha(raw)
    _save(folder/(label+".json"), doc)
    return doc, outputs


def _pair(left, right):
    """Keep both arms on the same input trajectory even after a top-1 difference."""
    import torch
    threads = torch.get_num_threads()
    try:
        # Recompute the same FP64 reductions in the offline verifier.
        torch.set_num_threads(1)
        return _score(left, right)
    finally:
        torch.set_num_threads(threads)


def _score(left, right):
    from .practical_score import aggregate, measure
    a, x = left
    b, y = right
    require((a["mode"], b["mode"]) == MODES and a["identity"] == b["identity"] and a["storage"] == b["storage"]
            and x.keys() == y.keys() == {(r, j) for r in range(1, 4) for j in range(4)}, "changed comparison scope")
    for before, after in zip(a["steps"], b["steps"], strict=True):
        require(all(before[k] == after[k] for k in ("phase", "owners", "q_lengths",
                    "sequence_lengths", "selected_rows", "operands", "leaf_events")),
                "changed work schedule or physical SDPA")
    require(a["gemm"]["transformer_calls"] > b["gemm"]["transformer_calls"] > 0
            and a["gemm"]["head_calls"] > b["gemm"]["head_calls"] > 0,
            "missing true multi-owner projections")
    phases = {}
    rows = []
    for phase in ("prefill", "decode"):
        values = []
        for rid, index in sorted(x):
            if (index == 0) != (phase == "prefill"):
                continue
            diff = measure(y[rid, index], x[rid, index])
            values.append(diff)
            row = dict(diff, phase=phase, request_id=rid, output_index=index)
            row["requestwise"] = row.pop("hf")
            row["packed_live_rows"] = row.pop("candidate")
            rows.append(row)
        stats = aggregate(values)
        stats["mean_kl_requestwise_to_packed_nats"] = stats.pop("mean_kl_hf_to_cascade_nats")
        phases[phase] = stats
    return dict(phases=phases, rows=rows, passed=all(s["practical_pass"] for s in phases.values()),
                top1_differences=[r for r in rows if r["requestwise"] != r["packed_live_rows"]])


def _replay_steps(doc, outputs, requests, summary):
    from .d3_operand_proof import verify_tick
    from .release_d2_routes import SDPA_OP
    steps, layers = doc["steps"], doc["layers"]
    _routes(steps, doc["routes"], layers)
    cursors = [0]*len(requests)
    seen = set()
    start = 0
    for tick, step in enumerate(steps):
        ids, lengths = step["owners"], step["q_lengths"]
        require(step["tick"] == tick and ids == step["request_ids"] and lengths == step["input_lengths"]
                and all(type(r) is int and 1 <= r <= len(requests) for r in ids)
                and all(0 <= x["layer"] < layers for k in ("operands", "leaf_events") for x in step[k])
                and step["wall_ms"] == (step["ended_ns"]-step["started_ns"])/1e6 > 0
                and math.isfinite(step["stream_ms"]) and step["stream_ms"] > 0,
                "wrong physical work item")
        for layer in range(layers):
            from .d3_operand_proof import verify_attention
            verify_attention(step,layer,doc["geometry"],doc.get("attention_mode","requestwise"))
        end = start+step["aten_linear_calls"]+int(bool(step["selected_rows"]) and "final_head" in doc.get("fusion_names",()))
        require(end > start and step["aten_linear_shapes"] == [
            [e["input_shape"], e["weight_shape"]] for e in doc["events"][start:end] if e.get("implementation")!="cooperative"],
            "ATen Linear coverage differs from observed GEMMs")
        start = end
        selected, emitted = [], []
        for rid, q, stop, submitted, positions in zip(ids, lengths, step["sequence_lengths"],
                                                     step["submitted"], step["positions"], strict=True):
            req = requests[rid-1]
            first, p = cursors[rid-1], len(req["prompt_ids"])
            require(stop == first+q and positions == list(range(first, stop))
                    and submitted == (req["prompt_ids"]+req["forced_ids"])[first:stop]
                    and (q == min(64, p-first) if step["phase"] == "prefill" else first >= p and q == 1),
                    "wrong saved teacher trajectory")
            cursors[rid-1] = stop
            token = None
            if stop >= p:
                key = rid, stop-p
                require(key in outputs and key not in seen, "duplicate or missing projection")
                seen.add(key)
                selected.append(list(key))
                token = int(outputs[key].argmax())
            emitted.append([rid, token])
        require(step["selected_rows"] == selected and step["emitted"] == emitted
                and step["tensors"] == [dict(name="logits", owner=r, shape=[1, doc["vocab_size"]])
                                        for r, _ in selected], "wrong saved row or argmax")
    require(start == len(doc["events"]) and seen == outputs.keys()
            and cursors == [len(r["prompt_ids"])+len(r["forced_ids"]) for r in requests]
            and summary["sdpa_leaf_calls"] == sum(len(s["operands"]) for s in steps)
            and summary["work_ms"] == {p:sum(s["wall_ms"] for s in steps if s["phase"] == p)
                                       for p in ("prefill", "decode")}
            and summary["actor_wall_ms"] >= sum(summary["work_ms"].values())
            and all(any(s["phase"] == p and len(s["owners"]) > 1 for s in steps) for p in ("prefill", "decode")),
            "incomplete saved work items or timings")


def _load_arm(folder, mode, panel, family, binding, requests, entry, *, arm=None, card=None, fusion=None, trials=None, budget=None):
    names=r6.variants(fusion).get(arm,[])
    label=arm or mode
    import torch
    from .qualify_generic_decode import PROFILES
    _, layers, heads, kv, vocab = PROFILES[family]
    summary = panel["runs"][label]
    log, raw = folder/(label+".json"), folder/(label+".pt")
    doc = _load(log)
    require(doc["steps"] and doc["events"] and doc["binding"] == binding and doc["mode"] == mode
            and sha(log) == summary["capture_sha256"] and raw.is_file() and not raw.is_symlink()
            and 0 < raw.stat().st_size <= 12*vocab*4+(1 << 20)
            and sha(raw) == summary["logits_sha256"] == doc["logits_sha256"], "unbound G4 files")
    ident = doc["identity"]
    require(ident["model_type"] == family and ident["profile"] == NEW
            and ident["checkpoint_sha256"] == panel["checkpoint_sha256"] == entry["checkpoint_sha256"]
            and ident["native"] == entry["native"] and ident["native"]["sm"] == "sm89"
            and ident["configured_limits"] == entry["limits"] and ident["production_admitted"] is False
            and ident["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=NEW)
            and ident["device"] == doc["device"] == "cuda:0" and doc["layers"] == layers
            and doc["geometry"] == [heads, kv, 128] and doc["hidden_size"] == 4096
            and doc["vocab_size"] == vocab, "wrong G4 model or geometry")
    from .t06_gemm_proof import plan_for_case,plan_receipt
    expected=plan_for_case(entry,_load(folder/"case.json"),role="g4",mode=mode,fusions=names,budget=budget)
    require(doc["gemm_plan"]==plan_receipt(expected),"altered independent projection plan")
    require(doc["storage"] == summary["storage"] and doc["storage"] in ("resident", "streamed")
            and validate_gemm_shapes(doc, doc["storage"],fusions=names,plan=expected) == doc["gemm"] == summary["gemm"]
            and doc["gemm"]["mode"] == mode, "changed G4 projections")
    if expected.model is not None:
        from layer_streaming.execution_precision import verify_observations
        verify_observations(doc["steps"],card,pid=binding["pid"])
    if arm:
        from .t05_factorial import activity,review_step
        ARMS,_,_=r6.layout(fusion)
        if fusion is not None:
            require(doc["r6"]==summary["r6"]==r6.validate(doc,trials,names),"wrong R6 evidence")
        else:
            require("fusion_names" not in doc and "r6" not in doc,"mixed fusion contracts")
        require(doc["arm"]==arm and (mode,doc["attention_mode"])==ARMS[arm] and doc["card"]==card
                and doc["attention"]==summary["attention"]==activity(doc),"wrong G4 attention or identity")
        for i,s in enumerate(doc["steps"]):
            require(s["page_size"] == ident["kv"]["page_size"] == entry["limits"]["page_size"]
                    and s["start_positions"] == [p[0] for p in s["positions"]], "changed KV geometry or prefix")
            path=folder/(arm+"-"+str(i)+".trace.json")
            require(not path.is_symlink() and sha(path)==s["trace_sha256"],"trace bytes differ")
            review_step(doc,s,_load(path),card)
    else:
        require("attention_mode" not in doc and "arm" not in doc,"mixed G4 evidence contracts")
    archive = torch.load(raw, map_location="cpu", weights_only=True)
    require(type(archive) is dict and archive.keys() == {"binding", "logits"}
            and archive["binding"] == binding_tag({k:v for k, v in doc.items() if k != "logits_sha256"}),
            "G4 logits do not belong to this observation")
    outputs = archive["logits"]
    require(type(outputs) is dict and len(outputs) == 12
            and all(type(t) is torch.Tensor and t.shape == (vocab,) and t.device.type == "cpu"
                    and t.dtype == torch.float32 and t.is_contiguous() and torch.isfinite(t).all()
                    for t in outputs.values()),
            "invalid saved full-vocabulary logits")
    _replay_steps(doc, outputs, requests, summary)
    if arm:
        from .t06_control import verify as verify_plain
        path=folder/(label+"-ordinary.json")
        require(not path.is_symlink() and sha(path)==summary["ordinary_sha256"],"missing ordinary evidence")
        verify_plain(_load(path),requests,doc,outputs)
    return doc, outputs


def verify_saved(root: Path, report: dict, *, comparison=None, reference_stage=None):
    """Replay saved evidence on CPU. The supervisor independently binds process and device."""
    from .t05_factorial import compare,derive
    spec=report.get("fusion")
    ARMS,_,contract=r6.layout(spec)
    abcd="arms" in report
    if abcd:
        require(isinstance(comparison,dict) and set(comparison)==set(MODELS),"missing independent G4 budgets")
        require(report["arms"]==contract and report["modes"]==list(ARMS),"missing G4 arm")
    if spec is not None:
        require(abcd and report["r6"]["variants"]==r6.variants(spec)
                and report["r6"]["identity"]==r6.identities(),"unbound fusion identity")
    require(not root.is_symlink() and not (root/"failure.json").exists()
            and _load(root/"result.json") == report and report["status"] == "PASS"
            and report["schema"] == "cascade.l40s.compute.v1" and report["scope"] == "G4_DIAGNOSTIC_ONLY"
            and report["qualification"] is False and report["scene"] == SCENE
            and (abcd or report["modes"] == list(MODES)) and report["panels"].keys() == MODELS.keys()
            and report["sm"] == report["card"]["sm"] == "sm89" and report["name"] == "NVIDIA L40S"
            and report["uuid"].removeprefix("GPU-").replace("-", "").lower() == report["card"]["gpu_uuid"]
            and sha(root/"inputs.json") == report["suite_sha256"], "wrong G4 report or input seal")
    index = _load(root/"inputs.json")
    binding = {k:report[k] for k in (*BOUND, "pid")}
    for key, family in MODELS.items():
        panel, folder = report["panels"][key], root/key
        require(not folder.is_symlink() and set(panel["runs"]) == set(report["modes"])
                and panel["inputs"] == 393 and panel["projected_rows"] == 12, "wrong G4 denominator")
        for name in ("entry", "case"):
            require(sha(folder/(name+".json")) == panel[name+"_sha256"] == index[f"{key}/{SCENE}/{name}.json"],
                    "changed saved G4 inputs")
        case, entry = _load(folder/"case.json"), _load(folder/"entry.json")
        requests = case_check(case)
        require(case["case_id"] == SCENE and entry["profile"] == NEW
                and [len(r["prompt_ids"]) for r in requests] == [127, 128, 129]
                and all(len(r["forced_ids"]) == 3 for r in requests), "wrong saved p128 workload")
        if abcd:
            variant=_load(folder/"attention-entry.json")
            require(variant==derive(entry),"changed bucket manifest or model controls")
            captures={arm:_load_arm(folder,linear,panel,family,binding,requests,
                entry if att=="requestwise" else variant,arm=arm,card=report["card"],fusion=spec,
                trials=report["r6"]["models"][key] if spec is not None else None,
                budget=comparison[key]["D" if spec else arm]["budget"])
                for arm,(linear,att) in ARMS.items()}
            replayed=compare(captures,fusion=spec)
            for i,arm in enumerate(ARMS,1):
                if i > 1:
                    through=folder/("through-"+arm+".json")
                    require(not through.is_symlink() and
                            _load(through)==compare(dict(list(captures.items())[:i]),fusion=spec),
                            "changed partial comparison")
        else:
            pair = [_load_arm(folder, mode, panel, family, binding, requests, entry,card=report["card"]) for mode in MODES]
            captures = dict(zip(MODES,pair,strict=True))
            replayed = _pair(*pair)
        require(replayed["passed"] is True and replayed == panel["comparison"] == _load(folder/"comparison.json"),
                "G4 numerical replay mismatch")
        # Production arms have passed plan_for_case against pinned local
        # headers. Explicit in-memory synthetic plans cannot issue this grade.
        if reference_stage is not None or "checkpoint" in entry or "producer" in report:
            from .t07_formal_hf import load_reference, score_arm
            from .t06_gemm_proof import _same
            require(reference_stage is not None, "original independent p128 reference required for replay")
            ref = load_reference(reference_stage,key,case,entry,panel,report)
            require(_same(ref.receipt,panel["hf_reference"]), "changed p128 HF receipt")
            for label,(doc,outputs) in captures.items():
                path = folder/(label+"-hf.json")
                scored = score_arm(ref,report,case,entry,label,doc,outputs)
                run = panel["runs"][label]
                require(_same(scored,run["hf_score"]) and _same(scored,_load(path))
                        and sha(path) == run["hf_score_sha256"], "changed direct HF score")
            del ref
    return True


def _run(inputs, binding, dest, report, *, reference_stage=None):
    from .practical_diagnostic_plan import check_panel
    from .t05_factorial import derive,compare
    spec=report.get("fusion")
    ARMS,_,contract=r6.layout(spec)
    grant = binding["diagnostic"]
    abcd="arms" in report
    g5 = bool(binding.get("g5")) and grant.get("matrix") == "g2"
    base = bool(g5 and spec is None and grant.get("fusion") is not None)
    require(abcd is (grant.get("factorial") is True) and (base or spec==grant.get("fusion")),
            "unauthorized compute contract")
    require(reference_stage is not None and "plan" in grant, "missing bound p128 reference")
    if abcd:
        require(report["arms"]==contract and "plan" in grant,"missing G4 plan")
    if "plan" in grant or "plan_sha256" in grant:
        frozen = Path(grant["plan"])
        require(sha(frozen) == grant["plan_sha256"], "changed supervised plan")
        authorized = read(frozen)
        stage = Path(grant["out"])/authorized["version"][0]/binding["uuid"]/binding["session_id"]
        require(Path(reference_stage) == stage and _load(stage/"allocation.json") == binding
                and _load(stage/"plan.json") == authorized, "reference stage differs from supervised allocation")
        require(authorized["suite_sha256"] == report["suite_sha256"]
                and Path(authorized["paths"]["inputs"]).resolve() == inputs.resolve(),
                "suite differs from supervised plan")
        if abcd:
            from .t05_factorial import plan_comparison
            require(authorized["comparison"]==plan_comparison(inputs,authorized["panels"]),
                    "unbound G4 budgets or inputs")
            if spec is not None:
                report["r6"]=r6.plan(spec,authorized["panels"])
                require(report["r6"]==authorized["r6"] and (grant["matrix"]=="g4" or g5)
                        and grant.get("run_large") is False,"unauthorized R6 plan")
    _lease(binding)
    visible_identity(binding)
    import torch
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.entry_manifest import load_manifest, service_arguments
    from .qualification_common import verify_bound_device
    from .research_old_model_replay import research_hw
    from .serve_native_varlen_research import main as serve
    from .t07_formal_hf import load_reference, producer, score_arm
    report["card"] = research_hw(torch, AttentionTarget("sm89"))
    report["producer"] = producer(authorized["paths"]["wheel"])
    require(report["producer"]["wheel"] == authorized["wheel"], "candidate wheel differs from HF plan")
    shutil.copyfile(inputs/"inputs.json", dest/"inputs.json")
    for key, family in MODELS.items():
        _lease(binding)
        root = inputs/key/SCENE
        case, entry, _ = check_panel(root, key, SCENE, "sm89")
        panel = report["panels"][key]
        require(sha(root/"entry.json") == panel["entry_sha256"]
                and sha(root/"case.json") == panel["case_sha256"], "changed p128 files")
        ref = load_reference(stage,key,case,entry,panel,report)
        panel["hf_reference"] = ref.receipt
        manifest = load_manifest(root/"entry.json")
        require(manifest.sha256 == panel["checkpoint_sha256"] and manifest.profile == NEW,
                "changed comparison checkpoint")
        original=manifest
        folder = dest/key
        folder.mkdir()
        for name in ("case.json", "entry.json"):
            shutil.copyfile(root/name, folder/name)
        captures = {}
        panel["runs"] = {}
        if abcd:
            _save(folder/"attention-entry.json",derive(entry))
            variant=load_manifest(folder/"attention-entry.json")
            require(variant.sha256==original.sha256 and set(authorized["comparison"][key])==set("ABCD"),
                    "wrong G4 weights or plan")
        for label in report["modes"]:
            arm=label if abcd else None
            mode,att=ARMS[label] if abcd else (label,"requestwise")
            manifest=variant if att=="bucketed_sdpa" else original
            args=service_arguments(manifest.profile,manifest.checkpoint,manifest.limits,manifest.native)
            report["in_progress"] = dict(model=key, mode=label)
            records=[]
            trial=report["r6"]["models"][key] if spec is not None else None
            from .t06_gemm_proof import plan_for_case
            expected=plan_for_case(derive(entry) if att=="bucketed_sdpa" else entry,case,role="g4",
                mode=mode,fusions=r6.variants(spec).get(label,[]),
                budget=authorized["comparison"][key]["D" if spec else label]["budget"] if abcd else None)
            def ready(service, identity):
                require(identity["model_type"] == family and identity["checkpoint_sha256"] == manifest.sha256
                        and identity["native"] == dict(manifest.native), "wrong model or phase")
                result=_observe(service.scheduler, identity, case, mode, binding, folder,arm=arm,card=report["card"],
                                trials=trial,records=records,expected=expected,producer=report["producer"],base=base)
                if arm:
                    from .t06_control import measure as plain
                    data=plain(service,case_check(case),*result,lease=lambda:_lease(binding))
                    _save(folder/(label+"-ordinary.json"),data)
                return result

            options = [] if mode == MODES[0] else ["--dense-compute-mode", mode]
            _lease(binding)
            verify_bound_device(binding, torch)
            manifest.verify()
            started = time.perf_counter_ns()
            with ExitStack() as stack:
                if spec is not None:
                    from layer_streaming.dense_fusion import fusion_scope
                    stack.enter_context(fusion_scope(r6.variants(spec)[label],records.append))
                result = serve([*args, *options], _manifest=manifest, _on_ready=ready)
                require(not records,"unclaimed fusion after last step")
            elapsed = (time.perf_counter_ns()-started)/1e6
            _lease(binding)
            manifest.verify()
            doc, _ = result
            captures[label]=result
            panel["runs"][label] = dict(capture_sha256=sha(folder/(label+".json")),
                logits_sha256=doc["logits_sha256"], gemm=doc["gemm"], actor_wall_ms=elapsed, storage=doc["storage"],
                work_ms={phase:sum(s["wall_ms"] for s in doc["steps"] if s["phase"] == phase)
                         for phase in ("prefill", "decode")},
                sdpa_leaf_calls=sum(len(s["operands"]) for s in doc["steps"]))
            direct = score_arm(ref,report,case,entry,label,*result)
            score_path = folder/(label+"-hf.json")
            _save(score_path,direct)
            panel["runs"][label].update(hf_score=direct,hf_score_sha256=sha(score_path))
            if abcd:
                panel["runs"][label]["attention"]=doc["attention"]
                panel["runs"][label]["ordinary_sha256"]=sha(folder/(label+"-ordinary.json"))
                if spec is not None:
                    panel["runs"][label]["r6"]=doc["r6"]
                if len(captures)>1:
                    compared=compare(captures,fusion=spec)
                    _save(folder/("through-"+label+".json"),compared)
                    require(all(r["passed"] for r in compared["pairs"].values()), "G4 numeric failure at "+label)
            gc.collect()
            torch.cuda.empty_cache()
        del report["in_progress"]
        panel["comparison"] = compare(captures,fusion=spec) if abcd else _pair(*captures.values())
        _save(folder/"comparison.json", panel["comparison"])
        del ref
    verify_bound_device(binding, torch)
    verify(inputs, report["suite_sha256"])
    require(all(p["comparison"]["passed"] for p in report["panels"].values()),
            "selected-row comparison failed, see per-model differences")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--reference-stage", type=Path, help="completed same-allocation diagnostic stage")
    cli.add_argument("--plan-only", action="store_true")
    cli.add_argument("--factorial", action="store_true",help="compare A/B/C/D with a separate Attention axis")
    cli.add_argument("--fusion")
    args = cli.parse_args(argv)
    if args.fusion is not None and not args.factorial:
        cli.error("--fusion requires --factorial")
    def requested():
        info=plan(args.inputs,args.sha256)
        if args.factorial:
            modes,_,contract=r6.layout(args.fusion)
            info.update(arms=contract,modes=list(modes))
            if args.fusion is not None:
                info["fusion"]=args.fusion
        return info
    if args.plan_only:
        print(json.dumps(dict(requested(), status="PLAN_ONLY"), indent=2))
        return
    if args.out is None:
        cli.error("--out must name a new directory")
    binding = _lease()
    report = requested()
    require(not args.out.resolve().is_relative_to(args.inputs.resolve()), "output inside frozen suite")
    args.out.mkdir(mode=0o700, exist_ok=False)
    report.update(pid=os.getpid(), started_ns=time.time_ns(), **{k:binding[k] for k in BOUND})
    try:
        _run(args.inputs, binding, args.out, report,reference_stage=args.reference_stage)
        _lease(binding)
        _save(args.out/"result.json", dict(report, status="PASS", ended_ns=time.time_ns()))
    except Exception as error:
        _save(args.out/"failure.json", dict(report, status="FAIL", ended_ns=time.time_ns(),
                                           error=type(error).__name__, message=str(error)[:2048]))
        raise


if __name__ == "__main__":
    main()
