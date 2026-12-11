#!/usr/bin/env python3
"""G8 diagnostic: bounded Active Tier cache across continuous Decode."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from validate_tiered_attention_operator import (
    _error, _native_ulp, _reference, _v2_l1_checks,
)
from layer_streaming.kv.errors import KVLifecycleError
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy


PAGE_SIZE = 16
INITIAL_TOKENS = 16 * PAGE_SIZE
DECODE_STEPS = 33
PAGE_COUNT = 20
PAGE_BYTES = 2 * 1 * 2 * PAGE_SIZE * 128 * 2


def make_runtime(hot_pages, dtype):
    return PagedKVRuntime(
        layer_count=1, num_query_heads=8, num_kv_heads=2, head_dim=128,
        page_count=PAGE_COUNT, page_size=PAGE_SIZE, dtype=dtype,
        device="cuda:0", allow_reference=False,
        policy=KVPolicy(
            storage="gpu_cpu", accuracy="exact", selection="none",
            dtype="bf16" if dtype == torch.bfloat16 else "fp16",
            reuse="request_only", attention_backend="generic_cuda",
            page_size=PAGE_SIZE,
            gpu_hot_budget_bytes=hot_pages * PAGE_BYTES,
            cpu_budget_bytes=PAGE_COUNT * PAGE_BYTES,
            gpu_high_watermark_bytes=hot_pages * PAGE_BYTES,
            gpu_low_watermark_bytes=PAGE_BYTES,
        ),
    )


def run_session(hot_pages, dtype, repeat, output):
    dtype_name = "bf16" if dtype == torch.bfloat16 else "fp16"
    case = f"G8-hot{hot_pages}-{dtype_name}-r{repeat}"
    seed = 86000 + hot_pages * 71 + (0 if dtype == torch.bfloat16 else 1)
    torch.manual_seed(seed)
    key = torch.randn(INITIAL_TOKENS + DECODE_STEPS, 2, 128).to(dtype)
    value = torch.randn(INITIAL_TOKENS + DECODE_STEPS, 2, 128).to(dtype)
    queries = torch.randn(DECODE_STEPS, 8, 128).to(dtype)
    source_path = output / f"{case}-source.safetensors"
    save_file({"key_post_rope": key, "value": value, "query_post_rope": queries},
              str(source_path))
    runtime = make_runtime(hot_pages, dtype)
    state = None
    report = {"case": case, "seed": seed, "hot_capacity_pages": hot_pages,
              "page_pool_capacity": PAGE_COUNT, "initial_pages": 16,
              "decode_steps_expected": DECODE_STEPS, "dtype": dtype_name,
              "source_capture": str(source_path), "steps": [], "status": "RUNNING"}
    session_path = output / f"{case}.json"
    reservations = []
    migrations = []
    worker_times = []
    current_step = {"index": -1}
    try:
        state = runtime.create_request(INITIAL_TOKENS + DECODE_STEPS)
        original_reserve = runtime.store.reserve_gpu
        original_h2d = runtime.active_tier._run_h2d
        original_execute = runtime._tier_streaming_attention.execute

        def reserve(key_for_page, *args, **kwargs):
            handle = original_reserve(key_for_page, *args, **kwargs)
            reservations.append((handle.slot_id, handle.generation,
                                 key_for_page.logical_key, current_step["index"]))
            return handle

        def h2d(*args):
            started = time.perf_counter()
            try:
                return original_h2d(*args)
            finally:
                worker_times.append((current_step["index"],
                                     (time.perf_counter() - started) * 1000))
                migrations.append((current_step["index"], args[0].logical_key))

        step_capture = {}

        def execute(request, page_loader, page_metadata=None):
            if page_metadata is None:
                raise AssertionError("G8 requires trusted page metadata")
            step_capture["metadata"] = tuple(page_metadata)
            step_capture["query"] = request.query.detach().cpu().clone()
            step_capture["query_positions"] = request.batch_view.query_positions.cpu().clone()
            step_capture["scale"] = float(request.softmax_scale)
            step_capture["pages"] = {}
            step_capture["visits"] = []

            @contextmanager
            def capture_loader(index):
                with page_loader(index) as (page_key, page_value):
                    step_capture["visits"].append(index)
                    if index not in step_capture["pages"]:
                        step_capture["pages"][index] = (
                            page_key.detach().cpu().clone(),
                            page_value.detach().cpu().clone(),
                        )
                    if current_step["index"] == 0 and index == 0 and not report.get("compute_pin_checked"):
                        logical = page_metadata[index][0]
                        key_for_page = runtime._tier_registered_key(state.block_table.handles[logical])
                        try:
                            runtime.store.release_gpu(key_for_page)
                        except KVLifecycleError:
                            report["compute_pin_checked"] = True
                        else:
                            raise AssertionError("compute pin did not block GPU slot release")
                    yield page_key, page_value

            started = time.perf_counter()
            try:
                return original_execute(request, capture_loader, page_metadata=page_metadata)
            finally:
                step_capture["attention_diagnostic_wall_ms"] = (
                    time.perf_counter() - started
                ) * 1000

        with patch.object(runtime.store, "reserve_gpu", reserve), \
             patch.object(runtime.active_tier, "_run_h2d", h2d), \
             patch.object(runtime._tier_streaming_attention, "execute", execute):
            for start in range(0, INITIAL_TOKENS, PAGE_SIZE):
                runtime.append((state,), 0,
                               key[start:start + PAGE_SIZE].cuda(),
                               value[start:start + PAGE_SIZE].cuda(),
                               (PAGE_SIZE,))
            if len(state.block_table.handles) != 16:
                raise AssertionError("G8 did not create 16 initial logical pages")
            old_handle = state.block_table.handles[0]
            old_pool_uuid = runtime.page_pool.pool_uuid
            report["initial_page0_identity"] = {
                "physical_id": old_handle.page_id,
                "generation": old_handle.generation,
                "pool_uuid": old_pool_uuid,
            }
            for step in range(DECODE_STEPS):
                current_step["index"] = step
                length = INITIAL_TOKENS + step + 1
                before_append = runtime.active_tier.stats()
                runtime.append((state,), 0,
                               key[length - 1:length].cuda(),
                               value[length - 1:length].cuda(), (1,))
                before_attention = runtime.active_tier.stats()
                worker_start = len(worker_times)
                reserve_start = len(reservations)
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = runtime.attend(
                    (state,), 0, queries[step:step + 1].cuda(), (1,), phase="decode"
                )
                torch.cuda.synchronize()
                step_wall_ms = (time.perf_counter() - started) * 1000
                after = runtime.active_tier.stats()
                profile = runtime.profile_stats()
                metadata = step_capture["metadata"]
                expected_metadata = tuple(
                    (logical, min(PAGE_SIZE, length - logical * PAGE_SIZE))
                    for logical in range((length + PAGE_SIZE - 1) // PAGE_SIZE)
                )
                expected_visits = list(range(len(metadata))) * 2
                pages = [step_capture["pages"][i] for i in range(len(metadata))]
                content_ok = all(
                    torch.equal(pages[i][0][:, :valid],
                                key[logical * PAGE_SIZE:logical * PAGE_SIZE + valid].transpose(0, 1))
                    and torch.equal(pages[i][1][:, :valid],
                                    value[logical * PAGE_SIZE:logical * PAGE_SIZE + valid].transpose(0, 1))
                    for i, (logical, valid) in enumerate(metadata)
                )
                identities = []
                for logical, handle in enumerate(state.block_table.handles):
                    descriptor = runtime.page_pool.descriptor(handle)
                    page_key = runtime._tier_registered_key(handle)
                    if page_key is None or page_key.data_epoch != descriptor.data_version:
                        raise AssertionError("G8 PagePool/HotCache Epoch mismatch")
                    identities.append((logical, handle.page_id, handle.generation,
                                       descriptor.data_version))
                fp32, fp64, native, mask = _reference(
                    step_capture["query"], pages, metadata,
                    step_capture["query_positions"], step_capture["scale"], dtype,
                )
                actual = result.output.detach().cpu().clone()
                candidate = _error(fp32, actual)
                baseline = _error(fp32, native)
                gate = _v2_l1_checks(candidate, baseline, actual, fp32, dtype)
                trace = profile["actual_attention_execution_summary"]["last"]
                checks = {
                    **gate,
                    "engine": result.provider_metrics.get("provider") == "tiered_streaming_exact_torch"
                    and trace["execution_path"] == "active_tier_streaming",
                    "page_order": metadata == expected_metadata and step_capture["visits"] == expected_visits,
                    "query_mask": torch.equal(step_capture["query_positions"],
                                              torch.tensor([length - 1]))
                    and mask.shape == (1, length) and bool(mask.all()),
                    "content": content_ok,
                    "lifecycle": profile["total_pin_count"] == 0
                    and profile["pending_tier_operations"] == 0
                    and profile["active_hot_cache_execution_guards"] == 0
                    and profile["gpu_kv_used_pages"] <= hot_pages,
                    "epoch": all(item[3] > 0 for item in identities),
                }
                tensor_path = output / f"{case}-step{step:02d}.safetensors"
                gathered_key = torch.cat(
                    [pages[i][0][:, :valid].transpose(0, 1)
                     for i, (_, valid) in enumerate(metadata)], dim=0
                )
                gathered_value = torch.cat(
                    [pages[i][1][:, :valid].transpose(0, 1)
                     for i, (_, valid) in enumerate(metadata)], dim=0
                )
                save_file({
                    "query_attention_entry": step_capture["query"].contiguous(),
                    "key_attention_entry": gathered_key.contiguous(),
                    "value_attention_entry": gathered_value.contiguous(),
                    "query_positions": step_capture["query_positions"].contiguous(),
                    "selected_logical_ids": torch.tensor([a for a, _ in metadata], dtype=torch.int32),
                    "selected_valid_tokens": torch.tensor([b for _, b in metadata], dtype=torch.int32),
                    "visible_mask": mask.contiguous(),
                    "actual_output": actual.contiguous(),
                    "reference_fp32": fp32.contiguous(),
                    "reference_fp64": fp64.contiguous(),
                    "native_baseline": native.contiguous(),
                }, str(tensor_path))
                step_record = {
                    "step": step, "sequence_length": length,
                    "visible_tokens": int(mask.sum()),
                    "selected_logical_ids": [a for a, _ in metadata],
                    "selected_valid_tokens": [b for _, b in metadata],
                    "page_id_generation_epoch": identities,
                    "candidate_vs_fp32": candidate,
                    "candidate_vs_fp64": _error(fp64, actual),
                    "native_vs_fp32": baseline,
                    "candidate_ulp_vs_rounded_fp32": _native_ulp(actual, fp32.to(dtype)),
                    "checks": checks, "passed": all(checks.values()),
                    "trace": trace,
                    "h2d_count": after["prefetch_count"] - before_attention["prefetch_count"],
                    "h2d_bytes": after["h2d_kv_bytes"] - before_attention["h2d_kv_bytes"],
                    "h2d_worker_ms": [v for _, v in worker_times[worker_start:]],
                    "page_load_wait_ms": after["prefetch_wait_ms"] - before_attention["prefetch_wait_ms"],
                    "eviction_count": after["eviction_count"] - before_append["eviction_count"],
                    "slot_assignments": reservations[reserve_start:],
                    "gpu_hits": after["gpu_hits"] - before_attention["gpu_hits"],
                    "cpu_hits": after["cpu_hits"] - before_attention["cpu_hits"],
                    "decode_diagnostic_wall_ms": step_wall_ms,
                    "attention_diagnostic_wall_ms": step_capture["attention_diagnostic_wall_ms"],
                    "resources_after_step": {k: profile[k] for k in (
                        "kv_pool_allocated_pages", "total_pin_count",
                        "pending_tier_operations", "active_hot_cache_execution_guards",
                        "gpu_kv_used_pages",
                    )},
                    "tensor_capture": str(tensor_path),
                }
                report["steps"].append(step_record)
                session_path.write_text(json.dumps(report, indent=2) + "\n")
                if not step_record["passed"]:
                    report["status"] = "FAIL_STEP"
                    session_path.write_text(json.dumps(report, indent=2) + "\n")
                    return report
            report["slot_assignments_all"] = reservations
            report["slot_reuse_count"] = sum(
                1 for i, item in enumerate(reservations)
                if any(previous[0] == item[0] for previous in reservations[:i])
            )
            report["migration_events"] = migrations
            report["old_page_reloaded"] = sum(
                1 for step, logical in migrations
                if step >= 0 and "logical:0:" in logical
            )
            report["profile_before_reset"] = runtime.profile_stats()
        runtime.reset(state)
        after_reset = runtime.profile_stats()
        report["after_reset"] = {k: after_reset[k] for k in (
            "kv_pool_allocated_pages", "total_pin_count",
            "pending_tier_operations", "active_hot_cache_execution_guards",
        )}
        replacement = runtime.create_request(1)
        runtime.append((replacement,), 0, key[:1].cuda(), value[:1].cuda(), (1,))
        new_handle = replacement.block_table.handles[0]
        stale_rejected = False
        try:
            runtime.page_pool.descriptor(old_handle)
        except KVLifecycleError:
            stale_rejected = True
        report["page_pool_reuse"] = {
            "old_page_id": old_handle.page_id,
            "old_generation": old_handle.generation,
            "new_page_id": new_handle.page_id,
            "new_generation": new_handle.generation,
            "old_handle_rejected": stale_rejected,
        }
        runtime.reset(replacement)
        runtime.close()
        fresh = make_runtime(hot_pages, dtype)
        try:
            fresh_state = fresh.create_request(1)
            fresh.append((fresh_state,), 0, key[:1].cuda(), value[:1].cuda(), (1,))
            fresh_output = fresh.attend(
                (fresh_state,), 0, queries[:1].cuda(), (1,),
                phase="full_prefill",
            ).output.detach().cpu()
            foreign_rejected = False
            try:
                fresh.page_pool.descriptor(old_handle)
            except KVLifecycleError:
                foreign_rejected = True
            report["fresh_session"] = {
                "new_pool_uuid": fresh.page_pool.pool_uuid,
                "old_pool_uuid": old_pool_uuid,
                "old_handle_rejected": foreign_rejected,
                "single_token_output_equal": torch.equal(
                    fresh_output, value[:1].repeat_interleave(4, dim=1)
                ),
            }
            fresh.reset(fresh_state)
            fresh_profile = fresh.profile_stats()
            report["fresh_after_reset"] = {k: fresh_profile[k] for k in (
                "kv_pool_allocated_pages", "total_pin_count",
                "pending_tier_operations", "active_hot_cache_execution_guards",
            )}
        finally:
            fresh.close()
        report["passed"] = (
            len(report["steps"]) == DECODE_STEPS
            and all(item["passed"] for item in report["steps"])
            and report.get("compute_pin_checked", False)
            and report["old_page_reloaded"] > 0
            and report["slot_reuse_count"] > 0
            and not any(report["after_reset"].values())
            and stale_rejected and old_handle.page_id == new_handle.page_id
            and new_handle.generation > old_handle.generation
            and report["fresh_session"]["new_pool_uuid"] != old_pool_uuid
            and report["fresh_session"]["old_handle_rejected"]
            and report["fresh_session"]["single_token_output_equal"]
            and not any(report["fresh_after_reset"].values())
        )
        report["status"] = "PASS" if report["passed"] else "FAIL_LIFECYCLE"
        session_path.write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        if report["status"] == "RUNNING":
            report["status"] = "FAIL_EXCEPTION"
            session_path.write_text(json.dumps(report, indent=2) + "\n")
        runtime.close()
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    process = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
         "--format=csv,noheader", "-i", "0"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    gpu_free, gpu_total = torch.cuda.mem_get_info(0)
    memory = Path("/proc/meminfo").read_text().splitlines()
    available_kib = int(next(line.split()[1] for line in memory
                             if line.startswith("MemAvailable:")))
    report = {
        "scope": "G8 Active Tier long Decode diagnostic, not model qualification",
        "status": "RUNNING", "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu_free_total_bytes": [gpu_free, gpu_total],
        "cpu_available_bytes": available_kib * 1024,
        "compute_processes_before": process,
        "page_size": PAGE_SIZE, "initial_pages": 16,
        "decode_steps_per_case": DECODE_STEPS,
        "page_pool_capacity": PAGE_COUNT,
        "cases": [],
    }
    path = args.output_dir / "g8-summary.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    if process or gpu_free < 256 * 1024 * 1024 or available_kib * 1024 < 64 * 1024 * 1024:
        report["status"] = "BLOCKED_RESOURCE_PREFLIGHT"
        path.write_text(json.dumps(report, indent=2) + "\n")
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for hot_pages in (2, 4):
        for dtype in (torch.bfloat16, torch.float16):
            for repeat in range(3):
                case = f"G8-hot{hot_pages}-{'bf16' if dtype == torch.bfloat16 else 'fp16'}-r{repeat}"
                try:
                    result = run_session(hot_pages, dtype, repeat, args.output_dir)
                    report["cases"].append({
                        "case": case, "status": result["status"],
                        "steps": len(result["steps"]),
                        "session_report": str(args.output_dir / f"{case}.json"),
                        "slot_reuse_count": result.get("slot_reuse_count"),
                        "old_page_reloaded": result.get("old_page_reloaded"),
                    })
                    report["status"] = "RUNNING" if result.get("passed") else "FAIL"
                except BaseException as error:
                    report["status"] = "FAIL_EXCEPTION"
                    report["failure"] = {"case": case, "error": repr(error)}
                path.write_text(json.dumps(report, indent=2) + "\n")
                if report["status"] != "RUNNING":
                    return 1
    report["status"] = "PASS_12_SESSIONS"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
