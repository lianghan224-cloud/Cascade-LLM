#!/usr/bin/env python3
"""Single-GPU public-runtime RGKV Decode routing validation."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from validate_tiered_attention_operator import (
    _error, _native_ulp, _reference, _v2_l1_checks,
)
from layer_streaming.kv.page_view import DeviceSelectedPageView
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv.stores.active_tier import HotCacheExecutionGuard
from layer_streaming.kv_policy import KVPolicy


def run_case(tiered, dtype, repeat, output_dir):
    name = f"c0e2-{'tiered' if tiered else 'default'}-{'bf16' if dtype == torch.bfloat16 else 'fp16'}-r{repeat}"
    seed = 42000 + 17 * 16 + 31 * 49 + 43
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    page_size, length, page_count = 16, 49, 4
    page_bytes = 2 * 1 * 2 * page_size * 128 * 2
    policy = KVPolicy(
        storage="gpu_cpu", accuracy="sparse",
        dtype="bf16" if dtype == torch.bfloat16 else "fp16",
        selection="rgkv", rgkv_scorer="torch_tensorized",
        rgkv_tiered_decode=tiered, reuse="request_only",
        attention_backend="generic_cuda", page_size=page_size,
        page_budget=2, recent_window=16,
        gpu_hot_budget_bytes=page_count * page_bytes,
        cpu_budget_bytes=page_count * page_bytes,
        gpu_high_watermark_bytes=page_count * page_bytes,
        gpu_low_watermark_bytes=page_bytes,
    )
    runtime = PagedKVRuntime(
        layer_count=1, num_query_heads=8, num_kv_heads=2, head_dim=128,
        page_count=page_count, page_size=page_size, dtype=dtype,
        device="cuda:0", policy=policy, allow_reference=False,
    )
    state = None
    captured = {"selection_calls": 0, "device_execute_calls": 0,
                "bridge_calls": 0, "bridge_ms": 0.0,
                "guard_wait_ms": 0.0, "h2d_worker_ms": [],
                "tiered_execute_ms": 0.0, "pages": {}}
    try:
        state = runtime.create_request(length)
        key = torch.randn(length, 2, 128, device="cuda:0").to(dtype)
        value = torch.randn(length, 2, 128, device="cuda:0").to(dtype)
        query = torch.randn(1, 8, 128, device="cuda:0").to(dtype)
        save_file({"query": query.cpu().contiguous(), "key": key.cpu().contiguous(),
                   "value": value.cpu().contiguous()},
                  str(output_dir / f"{name}-source.safetensors"))
        for start in range(0, length, page_size):
            stop = min(start + page_size, length)
            runtime.append((state,), 0, key[start:stop], value[start:stop],
                           (stop - start,))
        if tiered:
            tail_key = runtime._tier_registered_key(state.block_table.handles[-1])
            runtime.active_tier.evict(tail_key).wait(timeout_seconds=10.0)
        before = runtime.profile_stats()
        select = runtime.selection.select
        execute_device = runtime.dispatcher.execute_device
        resolve = DeviceSelectedPageView.resolve_entries
        guard_close = HotCacheExecutionGuard.close
        run_h2d = runtime.active_tier._run_h2d
        tiered_execute = runtime._tier_streaming_attention.execute

        def capture_select(*args):
            selected = select(*args)
            captured["selection_calls"] += 1
            captured["selected"] = selected
            return selected

        def capture_device(*args, **kwargs):
            captured["device_execute_calls"] += 1
            return execute_device(*args, **kwargs)

        def capture_bridge(view, *args):
            started = time.perf_counter()
            try:
                return resolve(view, *args)
            finally:
                captured["bridge_calls"] += 1
                captured["bridge_ms"] += (time.perf_counter() - started) * 1000

        def capture_close(guard, *args, **kwargs):
            started = time.perf_counter()
            try:
                return guard_close(guard, *args, **kwargs)
            finally:
                captured["guard_wait_ms"] += (time.perf_counter() - started) * 1000

        def capture_h2d(*args):
            started = time.perf_counter()
            try:
                return run_h2d(*args)
            finally:
                captured["h2d_worker_ms"].append((time.perf_counter() - started) * 1000)

        def capture_tiered(request, page_loader, page_metadata=None):
            captured["guard_count_during_attention"] = runtime.store.active_execution_guards
            captured["metadata"] = tuple(page_metadata)

            @contextmanager
            def capture_loader(index):
                with page_loader(index) as (page_key, page_value):
                    captured["pages"].setdefault(index, (
                        page_key.detach().cpu().clone(),
                        page_value.detach().cpu().clone(),
                    ))
                    yield page_key, page_value

            started = time.perf_counter()
            try:
                return tiered_execute(request, capture_loader, page_metadata=page_metadata)
            finally:
                captured["tiered_execute_ms"] += (time.perf_counter() - started) * 1000

        with patch.object(runtime.selection, "select", capture_select), \
             patch.object(runtime.dispatcher, "execute_device", capture_device), \
             patch.object(DeviceSelectedPageView, "resolve_entries", capture_bridge), \
             patch.object(HotCacheExecutionGuard, "close", capture_close), \
             patch.object(runtime.active_tier, "_run_h2d", capture_h2d), \
             patch.object(runtime._tier_streaming_attention, "execute", capture_tiered):
            result = runtime.attend((state,), 0, query, (1,), phase="decode")
        torch.cuda.synchronize()
        profile = runtime.profile_stats()
        selected = captured["selected"]
        if not isinstance(selected, DeviceSelectedPageView):
            raise AssertionError("production RGKV did not return DeviceSelectedPageView")
        logical = selected.logical_block_ids.cpu().tolist()
        valid = selected.page_valid_tokens.cpu().tolist()
        metadata = tuple(zip(logical, valid))
        if len(metadata) >= page_count:
            raise AssertionError("production RGKV did not exclude a candidate page")
        if tiered and tuple(captured.get("metadata", ())) != metadata:
            raise AssertionError("Tiered page order or valid lengths changed")
        if not tiered:
            # Capture the pages after the production Device kernel has completed.
            for index, logical_id in enumerate(logical):
                page_key = runtime._tier_registered_key(state.block_table.handles[logical_id])
                with runtime.active_tier.acquire_wave(
                    (page_key,), request_id=f"c0e2-reference:{name}:{index}",
                    layer=0,
                ) as wave:
                    page = wave.layer_pages(0)[0]
                    captured["pages"][index] = (
                        page.key.detach().cpu().clone(),
                        page.value.detach().cpu().clone(),
                    )
        pages = [captured["pages"][i] for i in range(len(metadata))]
        positions = torch.tensor([length - 1], dtype=torch.int32)
        fp32, fp64, native, mask = _reference(
            query.cpu(), pages, metadata, positions,
            runtime.softmax_scale, dtype,
        )
        actual = result.output.detach().cpu().clone()
        error = _error(fp32, actual)
        baseline = _error(fp32, native)
        checks = _v2_l1_checks(error, baseline, actual, fp32, dtype)
        trace = profile["actual_attention_execution_summary"]["last"]
        expected_engine = "tiered_streaming_exact_torch" if tiered else "generic_cuda"
        expected_path = "active_tier_streaming" if tiered else "active_tier_device_selected"
        expected_bytes = 8 * (2 + 9 * len(metadata)) if tiered else 0
        checks["production_route"] = (
            result.provider_metrics.get("provider") == expected_engine and
            trace["engine"] == expected_engine and
            trace["execution_path"] == expected_path and
            trace["workload"] == "decode" and
            captured["selection_calls"] == 1 and
            captured["device_execute_calls"] == int(not tiered) and
            captured["bridge_calls"] == int(tiered) and
            profile["selected_metadata_d2h"] - before["selected_metadata_d2h"] == int(tiered) and
            profile["selected_metadata_d2h_bytes"] - before["selected_metadata_d2h_bytes"] == expected_bytes and
            (not tiered or captured.get("guard_count_during_attention") == 0)
        )
        for index, (logical_id, count) in enumerate(metadata):
            start = logical_id * page_size
            if not (torch.equal(pages[index][0][:, :count], key[start:start + count].cpu().transpose(0, 1)) and
                    torch.equal(pages[index][1][:, :count], value[start:start + count].cpu().transpose(0, 1))):
                checks["page_content"] = False
                break
        else:
            checks["page_content"] = True
        save_file({
            "attention_entry_q": query.cpu().contiguous(),
            "selected_logical_ids": torch.tensor(logical, dtype=torch.int32),
            "selected_valid_tokens": torch.tensor(valid, dtype=torch.int32),
            "query_positions": positions,
            "visible_mask": mask.contiguous(),
            "actual_output": actual.contiguous(),
            "reference_fp32": fp32.contiguous(),
            "reference_fp64": fp64.contiguous(),
            "native_baseline": native.contiguous(),
            **{f"key_page_{i}": pages[i][0].contiguous() for i in range(len(pages))},
            **{f"value_page_{i}": pages[i][1].contiguous() for i in range(len(pages))},
        }, str(output_dir / f"{name}.safetensors"))
        record = {
            "case": name, "seed": seed, "dtype": str(dtype), "policy_tiered": tiered,
            "selected_pages": logical, "valid_tokens": valid,
            "excluded_pages": sorted(set(range(page_count)) - set(logical)),
            "actual_engine": result.provider_metrics.get("provider"),
            "execution_trace": trace, "configured_provider": profile["paged_attention_provider"],
            "d2h_calls": profile["selected_metadata_d2h"] - before["selected_metadata_d2h"],
            "d2h_bytes": profile["selected_metadata_d2h_bytes"] - before["selected_metadata_d2h_bytes"],
            "d2h_bridge_ms": captured["bridge_ms"],
            "guard_close_wait_ms": captured["guard_wait_ms"],
            "h2d_bytes": profile["h2d_kv_bytes"] - before["h2d_kv_bytes"],
            "h2d_worker_ms": captured["h2d_worker_ms"],
            "prefetch_wait_ms": runtime.active_tier.prefetch_wait_ms,
            "tiered_attention_ms": captured["tiered_execute_ms"],
            "timing_scope": {
                "d2h_bridge_ms": "bulk host bridge wall time including GPU synchronization",
                "guard_close_wait_ms": "guard close and Fence wait wall time",
                "h2d_worker_ms": "worker wall time including copy, Event wait and bookkeeping",
                "tiered_attention_ms": "diagnostic execute wall time including page capture and H2D waves; not kernel-only",
            },
            "candidate_vs_fp32": error, "candidate_vs_fp64": _error(fp64, actual),
            "native_vs_fp32": baseline,
            "candidate_ulp_vs_rounded_fp32": _native_ulp(actual, fp32.to(dtype)),
            "checks": checks, "passed": all(checks.values()),
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        runtime.reset(state)
        after_reset = runtime.profile_stats()
        record["after_reset"] = {k: after_reset[k] for k in (
            "kv_pool_allocated_pages", "total_pin_count", "pending_tier_operations",
            "active_hot_cache_execution_guards",
        )}
        record["passed"] &= not any(record["after_reset"].values())
        (output_dir / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
        return record
    finally:
        runtime.close()
        torch.cuda.synchronize()


def run_wave_failure_case(output_dir):
    """Evict after guard release, then fail inside a compute-pinned wave."""
    torch.manual_seed(42000 + 17 * 16 + 31 * 49 + 43)
    page_bytes = 2 * 1 * 2 * 16 * 128 * 2
    runtime = PagedKVRuntime(
        layer_count=1, num_query_heads=8, num_kv_heads=2, head_dim=128,
        page_count=4, page_size=16, dtype=torch.float16, device="cuda:0",
        policy=KVPolicy(
            storage="gpu_cpu", accuracy="sparse", dtype="fp16",
            selection="rgkv", rgkv_scorer="torch_tensorized",
            rgkv_tiered_decode=True, reuse="request_only",
            attention_backend="generic_cuda", page_size=16,
            page_budget=2, recent_window=16,
            gpu_hot_budget_bytes=4 * page_bytes,
            cpu_budget_bytes=4 * page_bytes,
            gpu_high_watermark_bytes=4 * page_bytes,
            gpu_low_watermark_bytes=page_bytes,
        ),
        allow_reference=False,
    )
    record = {"case": "c0e2-post-guard-evict-wave-error", "status": "RUNNING"}
    state = None
    try:
        state = runtime.create_request(49)
        key = torch.randn(49, 2, 128, device="cuda:0").half()
        value = torch.randn(49, 2, 128, device="cuda:0").half()
        query = torch.randn(1, 8, 128, device="cuda:0").half()
        for start in range(0, 49, 16):
            stop = min(start + 16, 49)
            runtime.append((state,), 0, key[start:stop], value[start:stop],
                           (stop - start,))
        guard_close = HotCacheExecutionGuard.close
        selected = {}

        def capture_select(*args):
            result = original_select(*args)
            selected["view"] = result
            return result

        def evict_after_guard(guard, *args, **kwargs):
            result = guard_close(guard, *args, **kwargs)
            if "view" in selected:
                logical = selected["view"].logical_block_ids.cpu().tolist()
                page_key = runtime._tier_registered_key(state.block_table.handles[logical[0]])
                runtime.active_tier.evict(page_key).wait(timeout_seconds=10.0)
                record["evicted_after_guard"] = logical[0]
            return result

        def fail_inside_wave(request, page_loader, page_metadata=None):
            record["guard_count_inside_wave"] = runtime.store.active_execution_guards
            with page_loader(0):
                record["pin_count_inside_wave"] = runtime.profile_stats()["total_pin_count"]
                raise RuntimeError("injected compute wave failure")

        original_select = runtime.selection.select
        with patch.object(runtime.selection, "select", capture_select), \
             patch.object(HotCacheExecutionGuard, "close", evict_after_guard), \
             patch.object(runtime._tier_streaming_attention, "execute", fail_inside_wave):
            try:
                runtime.attend((state,), 0, query, (1,), phase="decode")
            except RuntimeError as error:
                record["caught_error"] = str(error)
        runtime.active_tier.quiesce(request_id=state.request_id)
        runtime.reset(state)
        profile = runtime.profile_stats()
        record["after_reset"] = {k: profile[k] for k in (
            "kv_pool_allocated_pages", "total_pin_count", "pending_tier_operations",
            "active_hot_cache_execution_guards",
        )}
        record["passed"] = (
            record.get("caught_error") == "injected compute wave failure"
            and record.get("evicted_after_guard") is not None
            and record.get("guard_count_inside_wave") == 0
            and record.get("pin_count_inside_wave", 0) > 0
            and not any(record["after_reset"].values())
        )
        record["status"] = "PASS" if record["passed"] else "FAIL"
        return record
    finally:
        (output_dir / "c0e2-post-guard-evict-wave-error.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        runtime.close()
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fault-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader", "-i", "0"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    report = {
        "scope": "C0-E-2 public PagedKVRuntime.attend single GPU",
        "status": "RUNNING", "qualification": "GPU_ROUTE_DIAGNOSTIC",
        "gpu": torch.cuda.get_device_name(0), "compute_capability": torch.cuda.get_device_capability(0),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "free_total_bytes": torch.cuda.mem_get_info(0),
        "compute_processes_before": processes, "cases": [],
    }
    summary_path = args.output_dir / (
        "c0e2-fault-summary.json" if args.fault_only else "c0e2-summary.json"
    )
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    if processes:
        report["status"] = "BLOCKED_GPU_BUSY"
        summary_path.write_text(json.dumps(report, indent=2) + "\n")
        return 2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.fault_only:
        try:
            report["fault_injection"] = run_wave_failure_case(args.output_dir)
            report["status"] = "PASS_FAULT_INJECTION" if report["fault_injection"]["passed"] else "FAIL_FAULT_INJECTION"
        except BaseException as error:
            report["status"] = "FAIL_FAULT_INJECTION"
            report["fault_injection_error"] = repr(error)
        summary_path.write_text(json.dumps(report, indent=2) + "\n")
        return 0 if report["status"] == "PASS_FAULT_INJECTION" else 1
    for tiered in (False, True):
        for dtype in (torch.bfloat16, torch.float16):
            for repeat in range(3):
                try:
                    record = run_case(tiered, dtype, repeat, args.output_dir)
                    report["cases"].append(record)
                    report["status"] = "RUNNING" if record["passed"] else "FAIL"
                except BaseException as error:
                    report["status"] = "FAIL_EXCEPTION"
                    report["error"] = repr(error)
                summary_path.write_text(json.dumps(report, indent=2) + "\n")
                if report["status"] != "RUNNING":
                    return 1
    try:
        report["fault_injection"] = run_wave_failure_case(args.output_dir)
        report["status"] = "RUNNING" if report["fault_injection"]["passed"] else "FAIL_FAULT_INJECTION"
    except BaseException as error:
        report["status"] = "FAIL_FAULT_INJECTION"
        report["fault_injection_error"] = repr(error)
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] != "RUNNING":
        return 1
    report["status"] = "PASS_12_CASES"
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
