#!/usr/bin/env python3
"""Legacy single-request CUDA benchmark; use cascade benchmark --execution-manifest for shared-service workload comparisons."""

import argparse
from contextlib import ExitStack
import ctypes
from dataclasses import replace
import itertools
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import sys
import subprocess
import time
import uuid

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layer_streaming import (  # noqa: E402
    BENCHMARK_REPORT_SCHEMA_VERSION,
    BackendSelection,
    BenchmarkCase,
    BenchmarkMetrics,
    BenchmarkResult,
    BenchmarkSuiteReport,
    ExecutionPolicy,
    GenerationSession,
    PagedKVRuntime,
    MemoryPlanner,
    adapter_for_config,
    build_static_transformer_placement,
    hardware_metadata,
    median_metrics,
)
from layer_streaming.benchmarking import (  # noqa: E402
    COMPARISON_FACTORS, BenchmarkCheckpointIdentity, _stream_sha256,
    compare_benchmark_reports, comparison_fingerprint, summarize_variability,
)
from layer_streaming.checkpoint import _unique_json_object  # noqa: E402
from layer_streaming.config_cli import parse_with_config  # noqa: E402
from layer_streaming.engine import open_dense_streaming_resources  # noqa: E402
from layer_streaming.timing import GenerationTiming, resource_config  # noqa: E402
from layer_streaming.model_config import (  # noqa: E402
    load_local_model_config, require_dense_executor,
)
from layer_streaming.policy_resolution import (  # noqa: E402
    effective_policy_report,
)
from layer_streaming.kv.api import RequestKVCacheV1


BACKEND_FOR_FORMAT = {
    "bf16": "bf16_linear",
    "fp16": "fp16_linear",
    "int8_dequant_bf16_fallback": "int8_dequant_bf16_fallback",
    "int8_dequant_fp16_fallback": "int8_dequant_fp16_fallback",
    "int4_dequant_bf16_fallback": "int4_dequant_bf16_fallback",
    "int4_dequant_fp16_fallback": "int4_dequant_fp16_fallback",
}
SELECTABLE_BACKENDS = tuple(
    sorted(
        set(BACKEND_FOR_FORMAT.values()).union(
            {"fused_w8a16", "fused_w4a16", "fused_w8a8"}
        )
    )
)


def parse_byte_size(value):
    text = str(value).strip().lower()
    multipliers = {
        "gib": 1024 ** 3,
        "mib": 1024 ** 2,
        "gb": 1000 ** 3,
        "mb": 1000 ** 2,
        "b": 1,
    }
    for suffix in ("gib", "mib", "gb", "mb", "b"):
        if text.endswith(suffix):
            number = text[: -len(suffix)].strip()
            break
    else:
        number = text
        suffix = "b"
    try:
        result = int(float(number) * multipliers[suffix])
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "invalid byte size {!r}".format(value)
        ) from error
    if result < 0:
        raise argparse.ArgumentTypeError("byte size cannot be negative")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        epilog="Legacy, offline, single-request only. For concurrent serving use cascade benchmark --execution-manifest.",
        description=(
            "Benchmark local Llama-family checkpoints. Synthetic results are "
            "regression evidence, not real-model performance claims."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        required=True,
        help="Repeat for BF16, FP16, INT8 and INT4 checkpoint variants.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--preset",
        choices=("smoke", "core", "full", "m6a"),
        default="core",
    )
    parser.add_argument(
        "--backend",
        choices=("checkpoint",) + SELECTABLE_BACKENDS,
        default="checkpoint",
        help="Explicit backend request; mismatches fail instead of falling back.",
    )
    parser.add_argument(
        "--provider", choices=("none", "cutlass"), default="none"
    )
    parser.add_argument("--provider-library")
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--weight-store", "--host-store", choices=("full_pinned", "pinned_staging"))
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--prefill-tokens", type=int, default=8)
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--kv-block-size", type=int, choices=(16, 32), default=16)
    parser.add_argument("--vocab-chunk-mib", type=float, default=4.0)
    parser.add_argument(
        "--embedding-placement",
        choices=("auto", "resident", "streamed"),
        default="auto",
    )
    parser.add_argument(
        "--lm-head-placement",
        choices=("auto", "resident", "streamed"),
        default="auto",
    )
    parser.add_argument(
        "--gpu-resident-weight-budget",
        type=parse_byte_size,
        default=0,
        help="Static complete-prefix Transformer residency budget, e.g. 4GiB.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional prior benchmark JSON used for automatic deltas.",
    )
    parser.add_argument(
        "--baseline-factor", choices=COMPARISON_FACTORS,
        help="Permit precisely this one experimental factor to differ from the baseline.",
    )
    parser.add_argument(
        "--ignore-memlock-limit",
        action="store_true",
        help=(
            "Treat only RLIMIT_MEMLOCK preflight failures as warnings. "
            "Use this only after verifying that the CUDA pinned allocator works."
        ),
    )
    return parse_with_config(parser, argv)


def preset_axes(preset):
    if preset == "m6a":
        return (
            ("matrix", "matrix_group", "layer"),
            ("pinned_staging",),
            ("streamed",),
        )
    if preset == "smoke":
        return (
            ("matrix_group",),
            ("pinned_staging",),
            ("streamed",),
        )
    if preset == "core":
        return (
            ("matrix_group",),
            ("full_pinned", "pinned_staging"),
            ("resident", "streamed"),
        )
    return (
        ("matrix", "matrix_group", "layer"),
        ("full_pinned", "pinned_staging"),
        ("resident", "streamed"),
    )


def compute_dtype(plan):
    dtype = next(
        spec.compute_dtype
        for spec in plan.weights.values()
        if spec.role == "attention_q"
    )
    return torch.bfloat16 if dtype == "bfloat16" else torch.float16


def sum_profile(profiles, key):
    return float(
        sum(
            profile.get(key, 0.0)
            for profile in profiles
            if profile
        )
    )


def max_profile(profiles, key):
    return int(
        max(
            (profile.get(key, 0) for profile in profiles if profile),
            default=0,
        )
    )


def percentile(values, fraction):
    values = sorted(float(value) for value in values)
    if not values:
        return 0.0
    position = (len(values) - 1) * float(fraction)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def execute_request(
    runtime,
    resident,
    vocab,
    manager,
    config,
    args,
    *, backend_plan=None,
):
    state = manager.create_request(args.prefill_tokens + args.decode_tokens)
    cache = RequestKVCacheV1(manager, state)
    executor = None
    session = None
    profiles = []
    vocab_profiles = []
    decode_latencies = []
    try:
        from layer_streaming.backend_plan import resolve_backend_plan
        executor_type = (backend_plan or resolve_backend_plan(config, "benchmark", width=1)).factory()
        executor = executor_type(
            config, resident, vocab_runtime=vocab, kv_cache=cache,
            top_k=min(10, config.vocab_size), return_full_logits=False,
            kv_dtype=compute_dtype(runtime.plan),
        )
        resident_lm_wall = 0.0

        def finish_step(model_state):
            nonlocal resident_lm_wall
            finish_started = time.perf_counter()
            model_state = executor.finish(model_state)
            torch.cuda.synchronize(runtime.device)
            resident_lm_wall = (time.perf_counter() - finish_started) * 1000.0
            return model_state

        session = GenerationSession(
            executor, runtime, eos_token_ids=(),
            input_device=runtime.device, finish_step=finish_step,
        )
        prompt = torch.tensor(
            [
                [
                    1 if index == 0 else 4 + (
                        index % max(1, config.vocab_size - 4)
                    )
                    for index in range(args.prefill_tokens)
                ]
            ],
            dtype=torch.long,
            device=runtime.device,
        )
        started = time.perf_counter()
        with torch.inference_mode():
            session.prefill(prompt)
        ttft_ms = (time.perf_counter() - started) * 1000.0
        profiles.append(dict(runtime.last_profile or {}))
        vocab_profiles.append(
            dict(vocab.last_profile or {})
            if vocab is not None
            else {"wall_ms": resident_lm_wall}
        )
        for index in range(args.decode_tokens):
            token = torch.tensor(
                [[4 + (index % max(1, config.vocab_size - 4))]],
                dtype=torch.long,
                device=runtime.device,
            )
            started = time.perf_counter()
            with torch.inference_mode():
                session.continue_prefill(token)
            decode_latencies.append(
                (time.perf_counter() - started) * 1000.0
            )
            profiles.append(dict(runtime.last_profile or {}))
            vocab_profiles.append(
                dict(vocab.last_profile or {})
                if vocab is not None
                else {"wall_ms": resident_lm_wall}
            )
    finally:
        try:
            if session is not None:
                session.close()
            else:
                cache.close()
        finally:
            if executor is not None:
                executor.close()
    if manager.page_pool.allocated_pages:
        raise RuntimeError("benchmark request leaked KV blocks")
    return profiles, vocab_profiles, ttft_ms, decode_latencies


def make_metrics(
    profiles,
    vocab_profiles,
    ttft_ms,
    decode_latencies,
    device,
    placement,
):
    latency_window = min(100, len(decode_latencies))
    first_window_ms = (
        sum(decode_latencies[:latency_window]) / latency_window
        if latency_window
        else 0.0
    )
    last_window_ms = (
        sum(decode_latencies[-latency_window:]) / latency_window
        if latency_window
        else 0.0
    )
    forward_count = max(1, len(profiles))
    transformer_h2d_bytes = int(
        sum_profile(profiles, "weight_h2d_bytes")
    )
    lm_head_h2d_bytes = int(sum_profile(vocab_profiles, "h2d_bytes"))
    staging_ms = sum_profile(profiles, "staging_event_sum_ms")
    h2d_ms = sum_profile(profiles, "h2d_event_sum_ms")
    compute_ms = sum_profile(profiles, "compute_event_sum_ms")
    transformer_wall_ms = sum_profile(profiles, "wall_ms")
    source_wait_ms = sum_profile(profiles, "source_prepare_wait_ms")
    compute_wait_ms = sum_profile(profiles, "ready_wait_ms")
    serial_ms = staging_ms + h2d_ms + compute_ms
    return BenchmarkMetrics(
        pageable_to_pinned_ms=staging_ms,
        combined_weight_scale_h2d_ms=h2d_ms,
        weight_h2d_bytes=transformer_h2d_bytes,
        scale_h2d_bytes=int(
            sum_profile(profiles, "scale_h2d_bytes")
        ),
        dequant_ms=sum_profile(profiles, "dequant_event_sum_ms"),
        gemm_ms=sum_profile(profiles, "gemm_event_sum_ms"),
        attention_ms=sum_profile(profiles, "attention_event_sum_ms"),
        embedding_ms=sum_profile(
            vocab_profiles, "embedding_wall_ms"
        ),
        lm_head_ms=sum_profile(vocab_profiles, "wall_ms"),
        source_wait_ms=source_wait_ms,
        compute_wait_ms=compute_wait_ms,
        ttft_ms=float(ttft_ms),
        decode_ms_per_token=(
            sum(decode_latencies) / len(decode_latencies)
            if decode_latencies
            else 0.0
        ),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        source_queue_max_depth=max_profile(
            profiles, "source_queue_max_depth"
        ),
        ready_queue_max_depth=max_profile(
            profiles, "ready_queue_max_depth"
        ),
        transformer_weight_h2d_bytes_per_forward=(
            transformer_h2d_bytes / forward_count
        ),
        lm_head_h2d_bytes_per_forward=(
            lm_head_h2d_bytes / forward_count
        ),
        effective_pageable_to_pinned_gbps=(
            0.0
            if staging_ms <= 0.0
            else transformer_h2d_bytes / (staging_ms * 1.0e6)
        ),
        effective_h2d_gbps=(
            0.0
            if h2d_ms <= 0.0
            else (
                transformer_h2d_bytes
                + int(sum_profile(profiles, "scale_h2d_bytes"))
            )
            / (h2d_ms * 1.0e6)
        ),
        source_stall_ratio=(
            0.0
            if transformer_wall_ms <= 0.0
            else min(1.0, source_wait_ms / transformer_wall_ms)
        ),
        compute_stall_ratio=(
            0.0
            if transformer_wall_ms <= 0.0
            else min(1.0, compute_wait_ms / transformer_wall_ms)
        ),
        overlap_ratio=(
            0.0
            if serial_ms <= 0.0
            else max(0.0, min(1.0, 1.0 - transformer_wall_ms / serial_ms))
        ),
        resident_weight_bytes=placement.resident_weight_bytes,
        streamed_weight_bytes=placement.streamed_weight_bytes,
        resident_hit_ratio=placement.resident_hit_ratio,
        transformer_compute_ms=compute_ms,
        decode_p50_ms=percentile(decode_latencies, 0.50),
        decode_p95_ms=percentile(decode_latencies, 0.95),
        decode_p99_ms=percentile(decode_latencies, 0.99),
        decode_first_window_ms=first_window_ms,
        decode_last_window_ms=last_window_ms,
        decode_latency_drift_ratio=(
            0.0
            if first_window_ms <= 0.0
            else (last_window_ms - first_window_ms) / first_window_ms
        ),
        decode_latency_window_tokens=latency_window,
    )


def benchmark_case(case, config, adapter, args):
    from layer_streaming.backend_plan import resolve_backend_plan
    decision = resolve_backend_plan(config, "benchmark", device=args.device, width=1)
    policy = decision.policy(
        config,
        granularity=case.granularity,
        weight_store=case.weight_store,
        embedding_mode=case.embedding_placement,
        lm_head_mode=case.lm_head_placement,
        slots=case.slot_count,
        prefetch_depth=case.prefetch_depth,
        vocab_chunk_bytes=int(args.vocab_chunk_mib * 1024 * 1024),
        linear_backend=case.backend_requested,
    )
    print(
        "Effective execution policy: "
        + json.dumps(effective_policy_report(policy, args._option_sources), sort_keys=True),
        flush=True,
    )
    plan = adapter.build_execution_plan(config, policy)
    placement = build_static_transformer_placement(
        plan, case.gpu_resident_weight_budget_bytes
    )
    validation = adapter.validate_checkpoint(
        case.checkpoint, config, policy
    )
    if not validation.ok:
        return BenchmarkResult(
            case=case,
            status="error",
            skip_reason=validation.format_errors(),
            actual_backends=(),
            fallback_backends=(),
            samples=(),
            median=None,
        )
    decision = decision.with_linear(
        plan,
        BackendSelection(
            prefill=case.backend_requested,
            decode=case.backend_requested,
        ),
        device=args.device,
        prefill_m_values=(args.prefill_tokens,),
        decode_m_values=(1,),
    )
    backend_phase_plan = decision.linear_for(plan, device=args.device)
    geometry = adapter.build_geometry(config)
    preflight = MemoryPlanner(
        plan,
        geometry,
        policy=policy,
        max_context=args.prefill_tokens + args.decode_tokens,
        max_prefill_tokens=args.prefill_tokens,
        kv_block_size=args.kv_block_size,
        embedding_staging_rows=args.prefill_tokens,
        return_full_logits=False,
        transformer_placement=placement,
    ).preflight(args.device, raise_on_error=False)
    if args.ignore_memlock_limit:
        memlock_errors = tuple(
            item
            for item in preflight.errors
            if "RLIMIT_MEMLOCK" in item
        )
        if memlock_errors:
            preflight = replace(
                preflight,
                errors=tuple(
                    item
                    for item in preflight.errors
                    if item not in memlock_errors
                ),
                warnings=preflight.warnings
                + tuple(
                    "explicitly ignored after CUDA pinned-allocation probe: "
                    + item
                    for item in memlock_errors
                ),
            )
    if not preflight.ok:
        return BenchmarkResult(
            case=case,
            status="skipped",
            skip_reason="; ".join(preflight.errors),
            actual_backends=(),
            fallback_backends=(),
            samples=(),
            median=None,
        )
    samples = []
    comparisons = {}
    actual_backends = set()
    fallback_backends = set()
    timing = GenerationTiming(resource_config(
        case.checkpoint, config, policy, args.device,
        gpu_resident_weight_budget_bytes=case.gpu_resident_weight_budget_bytes,
        kv_block_size=args.kv_block_size,
        kv_capacity_tokens=args.prefill_tokens + args.decode_tokens,
        topology={"pp": 1, "ep": 1, "tp": 1}),
        synchronize=lambda: torch.cuda.synchronize(args.device))
    try:
        with ExitStack() as resources:
            opened = open_dense_streaming_resources(
                resources, plan, case.checkpoint, args.device,
                weight_store=case.weight_store, slots=case.slot_count,
                prefetch_depth=case.prefetch_depth,
                embedding_staging_rows=args.prefill_tokens,
                transformer_placement=placement, profile=True,
                backend_phase_plan=backend_phase_plan,
            )
            store, resident, runtime, vocab = (
                opened.store, opened.resident, opened.runtime,
                opened.vocab_runtime,
            )
            blocks = int(
                math.ceil(
                    (args.prefill_tokens + args.decode_tokens)
                    / float(args.kv_block_size)
                )
            )
            manager = resources.enter_context(
                PagedKVRuntime(
                    layer_count=config.num_hidden_layers,
                    num_query_heads=config.num_attention_heads,
                    num_kv_heads=config.num_key_value_heads,
                    head_dim=adapter.build_geometry(config).head_dim,
                    page_count=blocks,
                    page_size=args.kv_block_size,
                    dtype=compute_dtype(plan),
                    device=args.device,
                )
            )
            timing.ready()
            for _ in range(args.warmup):
                execute_request(
                    runtime,
                    resident,
                    vocab,
                    manager,
                    config,
                    args, backend_plan=decision,
                )
            for _ in range(args.repeats):
                torch.cuda.reset_peak_memory_stats(args.device)
                result = execute_request(
                    runtime,
                    resident,
                    vocab,
                    manager,
                    config,
                    args, backend_plan=decision,
                )
                profiles, vocab_profiles, ttft_ms, decode_latencies = result
                samples.append(
                    make_metrics(
                        profiles,
                        vocab_profiles,
                        ttft_ms,
                        decode_latencies,
                        args.device,
                        placement,
                    )
                )
                for profile in profiles:
                    actual_backends.update(profile.get("backends", ()))
                    fallback_backends.update(
                        profile.get("fallback_backends", ())
                    )
            comparisons = {
                "execution_scope": "legacy_offline_single_request",
                "service_comparable": False,
                "kv_block_size": manager.page_size,
                "vocab_chunk_bytes": policy.vocab_chunk_bytes,
                "policy": effective_policy_report(policy, {})["values"],
                "attention_execution": manager.dispatcher.routing_summary(),
                "backend_phase_plan": backend_phase_plan.as_dict(),
                "placement": placement.as_dict(),
                "measurement": {"warmup": args.warmup, "repeats": args.repeats,
                                "batch": 1, "top_k": min(10, config.vocab_size),
                                "ignore_memlock_limit": args.ignore_memlock_limit},
                "synthetic": args._synthetic_checkpoint,
                "provider": args._provider_identity,
                "source_sha256": args._source_sha256,
            }
        if actual_backends != {case.backend_requested}:
            raise RuntimeError(
                "requested backend {}, actual backends {}".format(
                    case.backend_requested, sorted(actual_backends)
                )
            )
    except BaseException as error:
        return BenchmarkResult(
            case=case,
            status="error",
            skip_reason="{}: {}".format(type(error).__name__, error),
            actual_backends=tuple(sorted(actual_backends)),
            fallback_backends=tuple(sorted(fallback_backends)),
            samples=tuple(samples),
            median=median_metrics(samples),
            initialization=timing.initialization(),
        )
    return BenchmarkResult(
        case=case,
        status="ok",
        skip_reason=None,
        actual_backends=tuple(sorted(actual_backends)),
        fallback_backends=tuple(sorted(fallback_backends)),
        samples=tuple(samples),
        median=median_metrics(samples),
        initialization=timing.initialization(),
        variability=summarize_variability(samples),
        comparison_identity=comparisons,
    )


def compare_to_baseline(report, baseline_path, *, factor=None):
    if baseline_path is None:
        return ()
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"),
                          object_pairs_hook=_unique_json_object)
    return compare_benchmark_reports(report.as_dict(), baseline, factor=factor)


def _sha256_file(path):
    with path.open("rb") as source:
        return _stream_sha256(source)


def _source_identity():
    owned = PROJECT_ROOT / "layer_streaming"
    sources = [Path(__file__).resolve(), *owned.rglob("*.py")]
    return comparison_fingerprint({
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256_file(path)
        for path in sorted(sources)
    })


def _read_optional(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return ""


def _physical_gpu_conditions(device):
    # Bind the query to PyTorch's selected physical card, not a potentially
    # reordered CUDA_VISIBLE_DEVICES ordinal. Fail closed if identity is unavailable.
    try:
        logical = torch.device(device).index
        if logical is None:
            logical = torch.cuda.current_device()
        driver_api = ctypes.CDLL("libcuda.so.1")
        dev = ctypes.c_int()
        driver_api.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        driver_api.cuDeviceGet.restype = ctypes.c_int
        if driver_api.cuDeviceGet(ctypes.byref(dev), logical) != 0:
            return None
        raw = (ctypes.c_ubyte * 16)()
        query_uuid = getattr(driver_api, "cuDeviceGetUuid_v2", None) or driver_api.cuDeviceGetUuid
        query_uuid.argtypes = [ctypes.c_void_p, ctypes.c_int]
        query_uuid.restype = ctypes.c_int
        if query_uuid(ctypes.byref(raw), dev) != 0:
            return None
        gpu_uuid = "GPU-" + str(uuid.UUID(bytes=bytes(raw)))
        fields = subprocess.run(
            ["nvidia-smi", "-i", gpu_uuid,
             "--query-gpu=driver_version,pci.bus_id,pcie.link.gen.max,pcie.link.width.max,power.limit",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip().split(",")
        driver, bus, gen, width, power = (field.strip() for field in fields)
        if not driver or int(gen) <= 0 or int(width) <= 0 or not math.isfinite(float(power)):
            return None
        domain, slot = bus.split(":", 1)
        pci = Path("/sys/bus/pci/devices") / (domain[-4:].lower() + ":" + slot.lower())
        return {"uuid": gpu_uuid, "driver": driver, "pci_bus_id": bus,
                "pcie_gen_max": int(gen), "pcie_width_max": int(width),
                "power_limit_watts": float(power),
                "pci_numa_node": _read_optional(pci / "numa_node") or None}
    except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
        return None


def _comparison_environment(hardware, device):
    # Include static conditions; free-memory telemetry belongs in the raw report,
    # not the equality key. Do not claim exact compatibility if evidence is absent.
    raw_cpu = _read_optional("/proc/cpuinfo")
    models = sorted({line.partition(":")[2].strip() for line in raw_cpu.splitlines()
                     if line.partition(":")[0].strip() in {"model name", "Hardware"}})
    try:
        host_ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        host_ram = None
    ram_limits = [int(raw) for raw in (_read_optional("/sys/fs/cgroup/memory.max"),
                  _read_optional("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
                  if raw.isascii() and raw.isdigit()]
    physical = _physical_gpu_conditions(device)
    deps = {}
    for name in ("transformers", "safetensors"):
        try:
            deps[name] = version(name)
        except PackageNotFoundError:
            deps[name] = None
    return {
        "platform": hardware.get("platform"),
        "cpu": ({"models": models, "affinity_count": len(os.sched_getaffinity(0))}
                if models and hasattr(os, "sched_getaffinity") else None),
        "cpu_quota": _read_optional("/sys/fs/cgroup/cpu.max") or None,
        "host_memory_limit_bytes": min([host_ram, *ram_limits]) if host_ram else None,
        "gpu": ({"name": hardware["gpu_name"],
                 "memory_bytes": hardware["gpu_total_memory_bytes"],
                 "compute_capability": hardware["gpu_compute_capability"]}
                if all(hardware.get(key) for key in ("gpu_name", "gpu_total_memory_bytes",
                                                     "gpu_compute_capability")) else None),
        "driver": physical["driver"] if physical else None,
        "physical_gpu": physical,
        "torch": hardware.get("torch"),
        "cuda": hardware.get("cuda_runtime"),
        "python": hardware.get("python"),
        "runtime_features": hardware.get("runtime_features"),
        "dependencies": deps if all(deps.values()) else None,
        "torch_matmul": {"allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                         "precision": torch.get_float32_matmul_precision()},
    }


def main():
    args = parse_args()
    for name in (
        "slots",
        "prefetch_depth",
        "prefill_tokens",
        "decode_tokens",
        "repeats",
    ):
        if getattr(args, name) < 1:
            raise SystemExit("--{} must be positive".format(name.replace("_", "-")))
    if args.warmup < 0 or args.vocab_chunk_mib <= 0:
        raise SystemExit("warmup must be non-negative and chunk size positive")
    if args.baseline_factor and args.baseline is None:
        raise SystemExit("--baseline-factor requires --baseline")
    from layer_streaming.backend_plan import resolve_backend_plan
    for checkpoint in args.checkpoint:
        try:
            resolve_backend_plan(checkpoint, "benchmark").require()
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the benchmark")
    args._provider_identity = {"name": "none"}
    if args.provider == "cutlass":
        from layer_streaming.providers.cutlass import (
            load_cutlass_w8a16_provider,
        )

        loaded = load_cutlass_w8a16_provider(args.provider_library)
        args._provider_identity = {
            "name": args.provider, "sha256": _sha256_file(loaded.library_path),
        }
    args._source_sha256 = _source_identity()
    granularities, stores, vocab_modes = preset_axes(args.preset)
    if args.weight_store is not None:
        stores = (args.weight_store,)
    results = []
    synthetic_only = True
    started = time.time()
    for checkpoint in args.checkpoint:
        try:
            identity = BenchmarkCheckpointIdentity.capture(checkpoint)
            config = load_local_model_config(checkpoint)
            identity.verify_unchanged()
        except (OSError, ValueError) as error:
            raise SystemExit("checkpoint identity unavailable: {}".format(error)) from error
        try:
            require_dense_executor(config)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if args.prefill_tokens + args.decode_tokens > config.max_position_embeddings:
            raise SystemExit(
                "{} benchmark length exceeds model max_position_embeddings".format(
                    checkpoint
                )
            )
        adapter = adapter_for_config(config)
        inferred = ExecutionPolicy.from_config(config)
        requested = (
            BACKEND_FOR_FORMAT[inferred.weight_format.value]
            if args.backend == "checkpoint"
            else args.backend
        )
        args._synthetic_checkpoint = (checkpoint / "generation_manifest.json").is_file()
        synthetic_only = synthetic_only and args._synthetic_checkpoint
        seen = set()
        for granularity, store, vocab_mode in itertools.product(
            granularities, stores, vocab_modes
        ):
            embedding_placement = (
                vocab_mode
                if args.embedding_placement == "auto"
                else args.embedding_placement
            )
            lm_head_placement = (
                vocab_mode
                if args.lm_head_placement == "auto"
                else args.lm_head_placement
            )
            effective_vocab_mode = (
                embedding_placement
                if embedding_placement == lm_head_placement
                else "mixed"
            )
            case = BenchmarkCase(
                checkpoint=str(checkpoint.resolve()),
                checkpoint_weights_sha256=identity.weights_sha256,
                model_config_sha256=identity.model_config_sha256,
                weight_format=inferred.weight_format.value,
                backend_requested=requested,
                granularity=granularity,
                weight_store=store,
                vocab_mode=effective_vocab_mode,
                slot_count=args.slots,
                prefetch_depth=args.prefetch_depth,
                prefill_tokens=args.prefill_tokens,
                decode_tokens=args.decode_tokens,
                embedding_placement=embedding_placement,
                lm_head_placement=lm_head_placement,
                gpu_resident_weight_budget_bytes=(
                    args.gpu_resident_weight_budget
                ),
            )
            if case in seen:
                continue  # Explicit placement can collapse multiple preset axes.
            seen.add(case)
            try:
                identity.verify_unchanged()
                result = benchmark_case(case, config, adapter, args)
                identity.verify_unchanged()
            except BaseException as error:
                result = BenchmarkResult(
                    case=case,
                    status="error",
                    skip_reason="{}: {}".format(
                        type(error).__name__, error
                    ),
                    actual_backends=(),
                    fallback_backends=(),
                    samples=(),
                    median=None,
                )
            results.append(result)
            print(
                "{}: {}".format(
                    case.case_id,
                    result.status
                    if result.skip_reason is None
                    else "{} ({})".format(
                        result.status, result.skip_reason
                    ),
                )
            )
    hardware = hardware_metadata(args.device)
    report = BenchmarkSuiteReport(
        schema_version=BENCHMARK_REPORT_SCHEMA_VERSION,
        synthetic_only=synthetic_only,
        hardware=hardware,
        comparison_environment=_comparison_environment(hardware, args.device),
        software={
            "python": platform.python_version(),
            "torch": torch.__version__,
            "duration_seconds": time.time() - started,
            "preset": args.preset,
            "measurement_notes": [
                "weight and scale share one transfer-unit copy; time is combined",
                "weight_h2d_bytes and scale_h2d_bytes remain separately reported",
                "synthetic checkpoints are regression data, not real-model performance",
                "backend mismatch is an error; no silent fallback is allowed",
            ],
        },
        results=tuple(results),
    )
    report = replace(report, baseline_comparisons=compare_to_baseline(
        report, args.baseline, factor=args.baseline_factor))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.to_json() + "\n", encoding="utf-8")
    errors = [item for item in results if item.status == "error"]
    print(
        "wrote {} cases ({} error, {} skipped) to {}".format(
            len(results),
            len(errors),
            sum(item.status == "skipped" for item in results),
            args.output,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
