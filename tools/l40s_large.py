"""G3 single-request 70B streaming smoke. No release or speed qualification.

Plan reads config, index and safetensors headers, including sparse metadata
mirrors. Run replays the same service controls against a full pinned manifest.
"""
import argparse
from contextlib import ExitStack, closing, redirect_stdout
from io import StringIO
import math
import hashlib
import json
import os
from pathlib import Path
import re
import time

from tools.l40s_device import MIB, SM, _admit, _live
from tools.practical_device import active, require, visible_identity

GIB = 1024 * MIB
MODEL = "Llama-3.1-70B-Instruct"
INPUT, OUTPUT = 128, 3
LAYERS, HIDDEN, INTERMEDIATE, VOCAB = 80, 8192, 28672, 128256
KV_HEADS, HEAD_DIM = 8, 128
INDEX = "model.safetensors.index.json"
SHARDS = {f"model-{i:05d}-of-00030.safetensors" for i in range(1, 31)}
FRONTEND = {"generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"}
LIMITS = dict(page_size=16, page_count=9, max_active=1, max_batch_size=1, max_queued=1,
              prefill_chunk_tokens=INPUT, slots=2, prefetch_depth=2, vocab_chunk_mib=4,
              gpu_weight_budget_mib=8192, pinned_budget_mib=4096, host_budget_mib=160 * 1024,
              safety_margin_mib=4096)
NATIVE = dict(sm=SM, max_context=INPUT + OUTPUT, prefill_batch_tokens=INPUT, workspace_mib=64)


def _unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate metadata key")
    return d


def _load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pins(pins):
    large = pins["large"]
    files = large["files"]
    require(large["name"] == MODEL and large["dtype"] == "BF16" and large["shards"] == len(SHARDS)
            and large["tensors"] == LAYERS * 9 + 3 and files.keys() == SHARDS | FRONTEND | {"config.json", INDEX}
            and all(type(row["bytes"]) is int and row["bytes"] > 0
                    and re.fullmatch("[a-f0-9]{64}", row["sha256"]) for row in files.values())
            and large["bytes"] == sum(row["bytes"] for row in files.values()), "wrong 70B pins")
    return large


def _catalog(root, large, *, live):
    files = large["files"]
    for name, row in files.items():
        path = root / name
        if not live and name in FRONTEND and not path.exists():
            continue
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == row["bytes"],
                "missing or wrong-sized pinned file " + name)
        if name not in SHARDS:
            require(_digest(path) == row["sha256"], "metadata differs from pins " + name)
    cfg = _load(root / "config.json")
    require(cfg["model_type"] == "llama" and cfg["torch_dtype"] == "bfloat16"
            and cfg["num_hidden_layers"] == LAYERS and cfg["hidden_size"] == HIDDEN
            and cfg["num_attention_heads"] == HIDDEN // HEAD_DIM and cfg["num_key_value_heads"] == KV_HEADS
            and cfg["intermediate_size"] == INTERMEDIATE and cfg["vocab_size"] == VOCAB
            and cfg["tie_word_embeddings"] is False, "unexpected 70B geometry or dtype")
    index = _load(root / INDEX)
    weights = index["weight_map"]
    require(len(weights) == large["tensors"] and set(weights.values()) == SHARDS
            and {p.name for p in root.glob("*.safetensors")} == SHARDS, "wrong tensor or shard inventory")
    # Same content digest that load_manifest() independently recomputes from
    # every byte at execution. No full-shard I/O or content claim in plan mode.
    from layer_streaming.benchmarking import comparison_fingerprint as fingerprint
    return dict(weights=fingerprint(dict(weight_map=weights,
                                         shards={k: files[k]["sha256"] for k in SHARDS})),
                config=files["config.json"]["sha256"],
                tokenizer=fingerprint({k: files[k]["sha256"] for k in FRONTEND}))


def _expected():
    """Cross-check the model's untied BF16 layout independently of rank budgets."""
    row = HIDDEN * 2
    units = dict(qkv=row * (HIDDEN + 2 * KV_HEADS * HEAD_DIM), o_proj=row * HIDDEN,
                 gate_up=row * 2 * INTERMEDIATE, down_proj=row * INTERMEDIATE)
    transformer = LAYERS * sum(units.values())
    head, norms = row * VOCAB, row * (2 * LAYERS + 1)
    resident = head + norms
    kv = LAYERS * LIMITS["page_count"] * LIMITS["page_size"] * KV_HEADS * HEAD_DIM * 4
    return dict(transformer_bytes_per_forward=transformer, embedding_bytes_per_row=row,
                prefill_h2d_bytes=transformer + INPUT * row, decode_h2d_bytes=transformer + row,
                total_request_h2d_bytes=OUTPUT * transformer + (INPUT + OUTPUT - 1) * row,
                unit_bytes=units, units_per_forward=LAYERS * len(units), resident_lm_head_bytes=head,
                resident_norm_bytes=norms, resident_payload_bytes=resident, full_resident_layers=0,
                resident_transformer_matrix_bytes=0, kv_bytes=kv, payload_bytes=transformer + resident + head,
                transfer_slots_bytes=LIMITS["slots"] * max(units.values()),
                physical_pcie_bytes=None, scope="planned weight H2D payload, excludes startup, KV and control")


def _residency_estimate(gpu_total, gpu_weights):
    """Arithmetic bound if rank placement and its weight cap were changed."""
    e = _expected()
    layer_bytes = sum(e["unit_bytes"].values())
    spare = 48 * GIB - gpu_total
    layers = min(LAYERS, spare // layer_bytes)
    saved = layers * layer_bytes
    return dict(estimate_only=True, implemented_in_this_route=False, measured=False,
                assumptions="48 GiB nominal, keep all current reservations, increase GPU weight cap, "
                            "exclude allocator overhead and extra initial load",
                current_resident_layers=0, layer_matrix_bytes=layer_bytes,
                nominal_max_additional_full_layers=layers, additional_resident_bytes=saved,
                minimum_changed_gpu_weight_budget_mib=(gpu_weights + saved + MIB - 1) // MIB,
                saved_weight_h2d_bytes_per_forward=saved,
                remaining_decode_h2d_bytes=e["decode_h2d_bytes"] - saved,
                remaining_prefill_h2d_bytes=e["prefill_h2d_bytes"] - saved,
                remaining_after_reserves_bytes=spare - saved)


def _reconcile(raw, root, writer):
    expected = _expected()
    native = raw["native_phased_decode"]
    require(raw["model_compatibility"]["structural"]["status"] == "headers_valid"
            and raw["mode"] == "single" and raw["device"] == "cuda" and raw["checkpoint"] == str(root)
            and raw["weight_mode"] == "pinned_staging" and raw["host_arena"] == "pageable"
            and raw["lm_head"] == "resident" and native["decode"] == "native_practical_sdpa"
            and native["prefill"] == "gather_sdpa_prefill" and native["planned_writer"] == writer
            and native["fallback"] is False and native["phase_separated"] is True
            and native["max_context"] == NATIVE["max_context"]
            and all(raw[k] == LIMITS[k] for k in ("slots", "prefetch_depth", "safety_margin_mib"))
            and all(raw["kv"][k] == LIMITS[k] for k in ("page_count", "page_size"))
            and all(raw["scheduler"][k] == LIMITS[k] for k in
                    ("max_queued", "max_active", "max_batch_size", "prefill_chunk_tokens")),
            "unexpected 70B service route or controls")
    rank, = raw["ranks"]
    budget = rank["streaming_budget"]
    attn = native["execution"]["total_reserved_bytes"]
    gpu = budget["gpu_total_bytes"]
    require(rank["layers"] == [0, LAYERS] and rank["kv_layers"] == list(range(LAYERS))
            and rank["host_weight_bytes"] == expected["payload_bytes"]
            and rank["resident_weight_bytes"] == expected["resident_payload_bytes"] == budget["gpu_resident_bytes"]
            and rank["kv_capacity_bytes"] == expected["kv_bytes"] == budget["gpu_kv_bytes"]
            and budget["gpu_transfer_slots_bytes"] == expected["transfer_slots_bytes"]
            and budget["host_pinned_bytes"] == expected["transfer_slots_bytes"] + INPUT * HIDDEN * 2
            and budget["host_pinned_bytes"] <= LIMITS["pinned_budget_mib"] * MIB
            and budget["host_total_bytes"] == sum(budget[k] for k in
                ("host_pageable_bytes", "host_pinned_bytes", "host_load_temp_bytes")) <= LIMITS["host_budget_mib"] * MIB
            and budget["gpu_weight_bytes"] == sum(budget[k] for k in
                ("gpu_transfer_slots_bytes", "gpu_resident_bytes", "gpu_workspace_bytes"))
            and gpu == budget["gpu_weight_bytes"] + budget["gpu_kv_bytes"] + budget["gpu_activation_bytes"]
                       + LIMITS["safety_margin_mib"] * MIB + attn
            and 0 < gpu < 48 * GIB < expected["payload_bytes"], "70B resource estimate mismatch")
    return dict(budget=budget, planned=expected, writer=writer, attention_reserved_bytes=attn,
                residency_estimate=_residency_estimate(gpu, budget["gpu_weight_bytes"]),
                nominal_gpu_bytes=48 * GIB, nominal_remaining_after_reserves_bytes=48 * GIB - gpu,
                nominal_utilization_including_reserves=gpu / (48 * GIB), measured=False)


def _plan(root, folder):
    from layer_streaming.entry_manifest import SDPA, service_arguments
    from layer_streaming.kv.cuda_writer import writer_identity
    from tools.serve_native_varlen_research import main as service
    args = service_arguments(SDPA, root, LIMITS, NATIVE) + ["--plan-only"]
    raw = folder / "service-plan.json"
    with raw.open("x", encoding="utf8") as stream, redirect_stdout(stream):
        service(args)
    analysis = _reconcile(_load(raw), root, writer_identity(SM))
    return dict(analysis, service_args=args, service_plan_sha256=_digest(raw),
                limits=LIMITS, native=NATIVE, checkpoint=str(root))


EVENTS = ("copy_record", "compute_wait", "compute_record", "coordinator_drained")


def _step(row, stats, tick, embedding):
    expected = _expected()
    units = {f"layer_{layer:04d}.{op}": size for layer in range(LAYERS)
             for op, size in expected["unit_bytes"].items()}
    payload = expected["transformer_bytes_per_forward"]
    phase = "prefill" if tick == 0 else "decode"
    require(0 <= tick < OUTPUT and row["phase"] == phase and tuple(row["request_ids"]) == (1,)
            and tuple(row["starts"]) == (INPUT + tick - 1 if tick else 0,)
            and row["device"] == "cuda:0" and row["store_mode"] == "pinned_staging"
            and not row["resident_units"] and row["checked_physical_pcie"] is False
            and row["scope"] == "streamed_transformer_units_only"
            and row["commands"] == row["expected_units"] == row["actual_units"] == len(units)
            and row["payload_bytes"] == payload and len(row["entries"]) == len(units)
            and embedding == expected["embedding_bytes_per_row"] * (1 if tick else INPUT),
            "incomplete step or wrong request, device, phase or weight placement")
    slots = set()
    for entry in row["entries"]:
        require(entry["commands"] == 1 and tuple(entry["events"]) == EVENTS
                and entry["slot"] in range(LIMITS["slots"])
                and units.pop(entry["unit"], None) == entry["payload_bytes"] > 0
                and sum(shard[3] for shard in entry["shards"]) == entry["payload_bytes"],
                "missing or duplicate transfer, wrong size, slot or completion order")
        slots.add(entry["slot"])
    require(not units and len(slots) == LIMITS["slots"]
            and stats["completed_work_items"] == tick + 1
            and stats["cumulative_completed_copy_payload_bytes"] == payload * (tick + 1)
            and stats["cumulative_completed_copy_commands"] == row["commands"] * (tick + 1)
            and stats["failed_or_quarantined"] is False and stats["capture_errors"] == 0
            and stats["owned_transfer_slots_live"] == stats["unproved_transfer_slots"] == 0,
            "transfer counters diverged or outstanding transfer ownership")
    return dict(phase=phase, transformer_h2d_bytes=row["payload_bytes"],
                embedding_h2d_bytes=embedding, completed_weight_h2d_bytes=row["payload_bytes"] + embedding,
                transformer_copy_commands=row["commands"], physical_pcie_bytes=None)


def _observe(svc, entry, binding, folder, plan):
    _live(binding)
    scheduler = svc.scheduler
    rt, kv = scheduler.model_runtime, scheduler.kv_runtime
    vocab = scheduler.executor.vocab_runtime
    expected, budget = plan["planned"], plan["budget"]
    require(svc.pull_delivery and entry["profile"] == "native_practical_sdpa"
            and entry["device"] == "cuda:0" and entry["dtype"] == "torch.bfloat16"
            and entry["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=entry["profile"])
            and entry["native"] == NATIVE and entry["configured_limits"] == LIMITS
            and entry["writer"] == plan["writer"] and entry["production_admitted"] is False,
            "70B entry identity mismatch")
    kv.attention_backend.verify_runtime_writer(kv)
    stats = rt.stats
    pinned = rt.store.pinned_bytes + vocab.extra_pinned_cpu_bytes
    require(rt.transformer_placement.strategy == "rank_streamed" and not rt.resident_units
            and rt.slot_count == LIMITS["slots"] == len(rt.store.staging_slots)
            and rt.prefetch_depth == LIMITS["prefetch_depth"] and vocab.stream_embedding
            and not vocab.stream_lm_head and rt.store.mode.value == "pinned_staging"
            and all(slot.is_pinned() for slot in rt.store.staging_slots)
            and pinned == budget["host_pinned_bytes"] and stats["resident_transformer_weight_bytes"] == 0
            and stats["resident_bytes"] == expected["resident_payload_bytes"]
            and stats["streamed_transformer_weight_bytes"] == expected["transformer_bytes_per_forward"]
            and stats["device_transfer_slots_bytes"] == expected["transfer_slots_bytes"],
            "runtime resource or placement drift")
    prompt = svc.tokenizer.encode(" Explain how water travels from the ocean to a mountain lake." * 32,
                                  add_special_tokens=True)[:INPUT]
    require(len(prompt) == INPUT and all(type(i) is int and 0 <= i < VOCAB for i in prompt), "bad prompt")
    body = dict(request_id=1, prompt_tokens=prompt, eos_token_ids=[], seed=0,
                sampling=dict(max_new_tokens=OUTPUT, temperature=0, top_k=1))
    _save(folder / "request.json", body)
    return dict(_serve_request(svc, binding, body, folder), entry=entry, runtime=stats, pinned_bytes=pinned)


def _capture(scheduler, stack):
    """Instrument the unchanged service worker using the existing D2 transfer hooks."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from layer_streaming import batch_scheduler
    from tools.native_d2_identity import NativeWorkCapture
    from tools.native_varlen_http_capture import RouteSink

    sink = RouteSink()
    scheduler.kv_runtime.enable_attention_route_events(sink)
    state = SimpleNamespace(s=scheduler, current=None, gens={})
    capture = NativeWorkCapture(state, stack)
    calls = []
    original = batch_scheduler.run_batch_work_item

    def observed(ex, rt, ids, tokens, positions):
        _meta = ex.kv_cache.work_item_meta
        tick = len(calls)
        require(ex is scheduler.executor and rt is scheduler.model_runtime and state.current is None
                and list(ids) == [1] and tick < OUTPUT, "overlapping or unbound 70B invocation")
        _meta.check_live(ex.kv_cache.states)
        _meta.check_positions(positions)
        call = dict(tick=tick, phase=_meta.phase, owners=list(ids), request_ids=list(ids),
                    ids=list(map(list, tokens)), positions=list(map(list, positions)),
                    gens=[[state.gens.setdefault(g, len(state.gens)+1), v] for g, v in _meta.generations])
        state.current = call
        start = len(sink.events)
        capture.begin(tick)
        try:
            output = original(ex, rt, ids, tokens, positions)
            capture.finish()
            require(len(sink.events) - start == LAYERS, "missing attention events")
            for event in sink.events[start:]:
                event["tick"] = tick
            call["selected"] = [int(output[1][1].reshape(-1)[0])]
            calls.append(call)
            return output
        finally:
            state.current = None

    stack.enter_context(patch.object(batch_scheduler, "run_batch_work_item", observed))
    return dict(calls=calls, events=sink.events, placement=capture.placement,
                physical_work=capture.rows, projection="ordinary_selected")


def _serve_request(svc, binding, body, folder):
    rt, kv = svc.scheduler.model_runtime, svc.scheduler.kv_runtime
    vocab = svc.scheduler.executor.vocab_runtime
    steps, done = [], None
    with ExitStack() as stack:
        work = _capture(svc.scheduler, stack)
        _live(binding)
        started = last = time.perf_counter()
        request = svc.submit_body(body, started, _timing_scope="in_process_to_service_queue")
        with closing(svc.events(request.request_id)) as stream:
            for kind, info in stream:
                stamp = time.perf_counter()
                if kind == "done":
                    done = info
                    continue
                require(kind == "token", "70B service failure: " + str(info)[:512])
                _live(binding)
                tick = len(steps)
                require(len(work["physical_work"]) == tick + 1 and 0 <= info["token_id"] < VOCAB,
                        "wrong step count or token")
                row = work["physical_work"][tick]
                stats = rt.transfer_stats()
                require(stats.pop("last_work_item") is row["transfers"], "foreign transfer capture")
                row["counters"] = stats
                step = _step(row["transfers"], stats, tick, vocab.profile_stats()["embedding_h2d_bytes"])
                if binding["diagnostic"].get("run_large_plus") is True:
                    policy = svc.scheduler.precision_policy
                    require(policy.count == tick + 1, "absent G3 precision observation")
                    step.update(precision=policy.last, thread=policy.last["thread"], precision_count=policy.count)
                steps.append(dict(step, token_id=info["token_id"], elapsed_s=stamp - started, step_s=stamp - last))
                last = stamp
        elapsed = time.perf_counter() - started
        profile = kv.quiesce()
    rows = [row.pop("transfers") for row in work["physical_work"]]
    work["kv_allocated_at_end"] = profile["kv_pool_allocated_pages"]
    _save(folder / "transfers.json", rows)
    _save(folder / "work.json", work)
    require(len(steps) == OUTPUT and done == dict(status="finished", finish_reason="length", output_tokens=OUTPUT)
            and not svc.cleanup_errors and len({(r["runtime_instance"], r["store_generation"]) for r in rows}) == 1,
            "incomplete request, runtime changed or cleanup failure")
    summary = profile["actual_attention_execution_summary"]
    appends = [a for row in work["physical_work"] for a in row["appends"]]
    count = LAYERS * OUTPUT
    require(len(appends) == count and all(a["completed"] and a["cuda_event"] for a in appends),
            "incomplete KV writer evidence")
    require(summary["total_calls"] == count and summary["configured_prefill_calls"] == LAYERS
            and all(summary[k] == 0 for k in ("failed_calls", "pending_calls", "unresolved_error_calls", "fallback_calls"))
            and all(profile[k] == 0 for k in ("active_requests", "kv_pool_allocated_pages", "total_pin_count",
                    "pending_append_fences", "pending_attention_fences", "provider_fallback_count")),
            "unexpected attention route, errors or retained pages")
    actual = sum(step["completed_weight_h2d_bytes"] for step in steps)
    require(actual == _expected()["total_request_h2d_bytes"], "request H2D mismatch")
    return dict(steps=steps, done=done, request_elapsed_s=elapsed, ttft_s=steps[0]["elapsed_s"],
                timing_scope="in process, includes verification", completed_weight_h2d_bytes=actual,
                physical_pcie_bytes=None, writer_completed=len(appends), attention=summary,
                work_sha256=_digest(folder / "work.json"), request_sha256=_digest(folder / "request.json"),
                transfers_sha256=_digest(folder / "transfers.json"))


def _run(binding, root, folder, report, identity):
    import resource
    from layer_streaming.benchmarking import comparison_fingerprint
    from layer_streaming.entry_manifest import SCHEMA, SDPA, load_manifest, serve_manifest
    from layer_streaming.memory import linux_host_headroom
    _live(binding)
    locked = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    require(locked == resource.RLIM_INFINITY or locked >= 8 * GIB, "requires 8 GiB memlock")
    path = folder / "entry.json"
    _save(path, dict(schema=SCHEMA, profile=SDPA, checkpoint=str(root),
                     checkpoint_sha256=comparison_fingerprint(identity), limits=LIMITS, native=NATIVE))
    manifest = load_manifest(path)
    report["entry_sha256"] = _digest(path)
    report["weight_content_verified"] = True
    _live(binding)
    visible_identity(binding)
    import torch
    from layer_streaming.attention_target import AttentionTarget
    from tools.research_old_model_replay import research_hw
    from tools.d3_observe import card_identity
    report["hardware"] = research_hw(torch, AttentionTarget(SM))
    card = card_identity(torch.device("cuda:0"))
    require(card["uuid"].lower() == binding["uuid"].lower() and card["name"] == binding["name"]
            and card["sm"] == [8, 9] and 44 * GIB <= card["physical_vram_bytes"] <= 48 * GIB
            and torch.cuda.is_bf16_supported(), "wrong rental GPU")
    available, cgroup = linux_host_headroom()
    free = torch.cuda.mem_get_info(0)[0]
    budget = report["plan"]["budget"]
    require(available >= budget["host_total_bytes"] and (cgroup is None or cgroup >= budget["host_total_bytes"])
            and free >= budget["gpu_total_bytes"], "insufficient memory headroom")
    report.update(card=card, host_available_bytes=available, cgroup_available_bytes=cgroup,
                  gpu_available_bytes=free, memlock_limit_bytes=locked)
    _live(binding)
    torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    log = folder / "service.jsonl"
    with log.open("x", encoding="utf8") as f, redirect_stdout(f):
        run = serve_manifest(manifest, on_ready=lambda svc, entry: _observe(svc, entry, binding, folder, report["plan"]))
    elapsed = time.perf_counter() - start
    _live(binding)
    manifest.verify()
    shutdown = json.loads(log.read_text(encoding="utf8").splitlines()[-1])
    require(isinstance(run, dict) and run["writer_completed"] == LAYERS * OUTPUT
            and shutdown["event"] == "service_shutdown" and shutdown["kv_allocated_pages"] == 0,
            "incomplete service shutdown")
    report.update(run=run, service_elapsed_s=elapsed, service_log_sha256=_digest(log),
                  peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0),
                  peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(0),
                  peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)



def _verify_plan(root, report):
    """Recalculate the official plan from headers, without writing into the evidence directory."""
    from layer_streaming.entry_manifest import SCHEMA, SDPA, service_arguments
    from layer_streaming.kv.cuda_writer import writer_identity
    from layer_streaming.benchmarking import comparison_fingerprint
    from tools.serve_native_varlen_research import main as service

    plan, run = report["plan"], report["run"]
    checkpoint = Path(plan["checkpoint"])
    require(checkpoint.is_absolute() and checkpoint.name == MODEL and checkpoint.resolve() == checkpoint,
            "unexpected 70B checkpoint path")
    entry = run["entry"]
    identity = comparison_fingerprint(dict(weights=entry["weights_sha256"], config=entry["model_config_sha256"],
                                           tokenizer=entry["tokenizer_sha256"]))
    require(_load(root / "entry.json") == dict(schema=SCHEMA, profile=SDPA, checkpoint=str(checkpoint),
            checkpoint_sha256=identity, limits=LIMITS, native=NATIVE)
            and entry["profile"] == SDPA and entry["checkpoint_sha256"] == identity
            and entry["plan_sha256"] == comparison_fingerprint({k: v for k, v in entry.items() if k != "plan_sha256"})
            and entry["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=SDPA)
            and entry["production_admitted"] is False and entry["native"] == NATIVE
            and entry["configured_limits"] == LIMITS and entry["device"] == "cuda:0"
            and entry["dtype"] == "torch.bfloat16" and entry["writer"] == writer_identity(SM),
            "70B manifest or runtime identity changed")
    args = service_arguments(SDPA, checkpoint, LIMITS, NATIVE) + ["--plan-only"]
    saved = _load(root / "service-plan.json")
    buf = StringIO()
    with redirect_stdout(buf):
        service(args)
    fresh = json.loads(buf.getvalue(), object_pairs_hook=_unique)
    canonical = _reconcile(fresh, checkpoint, writer_identity(SM))
    require(saved == fresh and plan == dict(canonical, service_args=args, service_plan_sha256=_digest(
            root / "service-plan.json"), limits=LIMITS, native=NATIVE, checkpoint=str(checkpoint)),
            "changed service plan or budget")
    b, stats = canonical["budget"], run["runtime"]
    require(run["pinned_bytes"] == b["host_pinned_bytes"]
            and stats["transfer_units"] == canonical["planned"]["units_per_forward"]
            and stats["slot_count"] == LIMITS["slots"]
            and stats["device_transfer_slots_bytes"] == b["gpu_transfer_slots_bytes"]
            and stats["resident_bytes"] == b["gpu_resident_bytes"]
            and stats["weight_gpu_bytes"] == b["gpu_weight_bytes"]
            and stats["device_dequant_workspaces_bytes"] == b["gpu_workspace_bytes"]
            and stats["resident_transformer_weight_bytes"] == 0
            and stats["streamed_transformer_weight_bytes"] == canonical["planned"]["transformer_bytes_per_forward"]
            and report["host_available_bytes"] >= b["host_total_bytes"]
            and (report["cgroup_available_bytes"] is None or report["cgroup_available_bytes"] >= b["host_total_bytes"])
            and (report["memlock_limit_bytes"] == -1 or report["memlock_limit_bytes"] >= 8 * GIB)
            and report["card"]["uuid"].lower() == report["uuid"].lower()
            and report["card"]["sm"] == [8, 9] and report["card"]["name"] == "NVIDIA L40S"
            and 44 * GIB <= report["card"]["physical_vram_bytes"] <= 48 * GIB
            and report["card"]["cuda_visible_bytes"] >= report["gpu_available_bytes"] >= b["gpu_total_bytes"]
            and b["gpu_weight_bytes"] <= report["peak_gpu_allocated_bytes"] <= report["peak_gpu_reserved_bytes"]
            <= report["card"]["cuda_visible_bytes"], "70B runtime placement or memory evidence differs from plan")


def _verify_service(root, report):
    from layer_streaming.timing import config_fingerprint
    run = report["run"]
    startup, request, shutdown = [json.loads(line, object_pairs_hook=_unique)
                                 for line in (root / "service.jsonl").read_bytes().splitlines()]
    init = startup["c6_initialization"]
    cfg = init["resource_config"]
    limits = ("gpu_weight_budget", "pinned_budget")
    timing = request["timing"]
    clock = timing["timestamps_seconds"]
    start, first, last, end = (clock[k] for k in ("request_start", "first_token", "last_token", "request_end"))
    require(startup["event"] == "service_startup" and startup["rank"] == 0 and startup["device"] == "cuda"
            and cfg["model_type"] == "llama" and cfg["device"] == "cuda:0"
            and cfg["checkpoint"] == report["plan"]["checkpoint"]
            and all(cfg[k+"_bytes"] == LIMITS[k+"_mib"] * MIB for k in limits)
            and all(cfg["kv_"+k] == LIMITS[k] for k in ("page_size", "page_count"))
            and request["event"] == "request_timing" and request["request_id"] == 1
            and timing["config_fingerprint"] == init["config_fingerprint"] == config_fingerprint(cfg)
            and timing["scope"] == "in_process_to_service_queue" and timing["actual_new_tokens"] == OUTPUT
            and init["timestamps_seconds"]["init_start"] < init["timestamps_seconds"]["ready"]
            <= start < first < last <= end
            and timing["request_ttft_seconds"] == first - start <= run["ttft_s"]
            and timing["generation_seconds"] == end - start <= run["request_elapsed_s"]
            and last - start <= run["steps"][-1]["elapsed_s"] <= run["request_elapsed_s"]
            <= report["service_elapsed_s"] and math.isfinite(report["service_elapsed_s"])
            and shutdown == dict(event="service_shutdown", rank=0, kv_allocated_pages=0),
            "invalid startup, completion timing or KV cleanup")


def _verify_steps(work, rows, body, run):
    prompt = body["prompt_tokens"]
    require(len(prompt) == INPUT and all(type(t) is int and 0 <= t < VOCAB for t in prompt)
            and body == dict(request_id=1, prompt_tokens=prompt, eos_token_ids=[], seed=0,
                             sampling=dict(max_new_tokens=OUTPUT, temperature=0, top_k=1))
            and len(rows) == len(run["steps"]) == len(work["calls"]) == len(work["physical_work"]) == OUTPUT
            and run["done"] == dict(status="finished", finish_reason="length", output_tokens=OUTPUT)
            and run["physical_pcie_bytes"] is None, "wrong G3 workload or terminal state")
    last, total = 0, 0
    for i, (row, step, call, physical) in enumerate(zip(rows, run["steps"], work["calls"], work["physical_work"],
                                                       strict=True)):
        expected = _step(row, physical["counters"], i, step["embedding_h2d_bytes"])
        token = step["token_id"]
        ids = prompt if not i else [run["steps"][i-1]["token_id"]]
        pos = INPUT + i - 1 if i else 0
        require(all(step[k] == v for k, v in expected.items())
                and type(token) is int and 0 <= token < VOCAB
                and math.isfinite(step["elapsed_s"]) and step["elapsed_s"] > last
                and math.isclose(step["elapsed_s"] - last, step["step_s"], rel_tol=1e-9, abs_tol=1e-9)
                and call["tick"] == i and call["phase"] == expected["phase"]
                and call["request_ids"] == call["owners"] == [1] and call["selected"] == [token]
                and call["ids"] == [ids] and call["positions"] == [list(range(pos, pos + len(ids)))]
                and "transfers" not in physical, "changed token, step, owner or measured H2D")
        last = step["elapsed_s"]
        total += expected["completed_weight_h2d_bytes"]
        physical["transfers"] = row
    require(run["ttft_s"] == run["steps"][0]["elapsed_s"]
            and total == run["completed_weight_h2d_bytes"] == _expected()["total_request_h2d_bytes"],
            "invalid request H2D or TTFT")


def verify_saved(root: Path, report: dict):
    """CPU replay for a supervised child. Original checkpoint headers must remain available."""
    from tools.native_d2_identity import validate_work
    require(report["schema"] == "cascade.l40s.large.v1" and report["status"] == "PASS"
            and report["action"] == "run" and report["qualification"] is False
            and report["mode"] == "rental" and report["sm"] == SM and report["weight_content_verified"] is True,
            "not a completed 70B diagnostic")
    run = report["run"]
    for path, sha in (("entry.json", report["entry_sha256"]), ("service.jsonl", report["service_log_sha256"]),
                      ("work.json", run["work_sha256"]), ("transfers.json", run["transfers_sha256"]),
                      ("request.json", run["request_sha256"]), ("service-plan.json", report["plan"]["service_plan_sha256"])):
        require(not (root / path).is_symlink() and _digest(root / path) == sha, "changed 70B evidence " + path)
    _verify_plan(root, report)
    _verify_service(root, report)
    work = _load(root / "work.json")
    _verify_steps(work, _load(root / "transfers.json"), _load(root / "request.json"), run)
    summary = run["attention"]
    require(run["writer_completed"] == summary["total_calls"] == len(work["events"]) == LAYERS * OUTPUT
            and summary["configured_prefill_calls"] == LAYERS
            and all(summary[k] == 0 for k in ("failed_calls", "pending_calls", "unresolved_error_calls", "fallback_calls"))
            and not work["placement"]["resident"] and work["placement"]["store_mode"] == "pinned_staging"
            and work["projection"] == "ordinary_selected", "70B attention or placement drift")
    fences = set()
    for i, event in enumerate(work["events"]):
        tick, layer = divmod(i, LAYERS)
        provider = "native_practical_sdpa" if tick else "gather_sdpa_prefill"
        fence = event["completion_fence_id"]
        require(event["tick"] == tick and event["layer"] == layer and event["status"] == "completed"
                and event["fallback"] is False and event["unresolved_error"] is False
                and event["engine_invoked"] is True and event["request_ids"] == [1]
                and event["engine"] == event["dispatcher_backend"] == event["dispatcher_selected"] == provider
                and fence and fence != "unavailable" and fence not in fences, "invalid attention completion")
        fences.add(fence)
    work["entry_identity"] = run["entry"]
    validate_work(work, LAYERS, report["plan"]["writer"], VOCAB, "resident",
                  prompt_lengths={1: INPUT}, hidden_size=HIDDEN)


def _admit_large(binding):
    _admit(binding)
    require(isinstance(binding.get("diagnostic"), dict) and binding["diagnostic"].get("run_large") is True,
            "G3 requires explicit run_large authorization")
    require(binding["authorization"].get("host_memory_mib", 0) >= 192 * 1024,
            "70B rental requires at least 192 GiB host allowance")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("plan", "run"))
    for key in ("models", "pins", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args(argv)
    live = args.action == "run"
    if live:
        binding = active(os.environ)
        _admit_large(binding)
    root = (args.models / MODEL).resolve(strict=True)
    require(root.parent == args.models.resolve(strict=True) and root.name == MODEL,
            "checkpoint must be in the supplied model root")
    folder = args.out
    folder.mkdir(mode=0o700, exist_ok=False)
    report = dict(schema="cascade.l40s.large.v1", action=args.action, qualification=False,
                  started_ns=time.time_ns(), pid=os.getpid())
    if live:
        report.update({k: binding[k] for k in ("uuid", "session_id", "sm", "mode", "policy_sha256")})
    try:
        report["pins_sha256"] = _digest(args.pins)
        large = _pins(_load(args.pins))
        identity = _catalog(root, large, live=live)
        report["plan"] = _plan(root, folder)
        report["weight_content_verified"] = False
        if live:
            _run(binding, root, folder, report, identity)
            _live(binding)
        require(_digest(args.pins) == report["pins_sha256"], "pins changed")
        tmp = folder / "result.partial"
        _save(tmp, dict(report, ended_ns=time.time_ns(), status="PASS" if live else "PLAN_ONLY"))
        if live:
            _live(binding)
        tmp.replace(folder / "result.json")
    except (Exception, SystemExit) as e:
        _save(folder / "failure.json", dict(report, status="FAIL", error=type(e).__name__,
                                           message=str(e)[:2048], ended_ns=time.time_ns()))
        raise


if __name__ == "__main__":
    main()
