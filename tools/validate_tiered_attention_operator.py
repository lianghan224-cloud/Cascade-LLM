#!/usr/bin/env python3
"""Diagnostic GPU comparison for the existing Active Tier attention path."""

import argparse
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from layer_streaming.kv.runtime import PagedKVRuntime  # noqa: E402
from layer_streaming.kv.page_view import SelectedPageView  # noqa: E402
from layer_streaming.kv_policy import KVPolicy  # noqa: E402


# Each tuple is (group, page size, KV length, Q length).
GEOMETRIES = (
    ("G1", 16, 1, 1),
    ("G1", 32, 1, 1),
    ("G2", 16, 15, 1),
    ("G2", 16, 16, 1),
    ("G2", 16, 17, 1),
    ("G3", 16, 31, 2),
    ("G3", 16, 32, 2),
    ("G3", 16, 32, 4),
    ("G3", 16, 33, 2),
    ("G3", 16, 33, 4),
    ("G3", 16, 33, 1),
    ("G3B", 16, 32, 2),
    ("G3B", 16, 32, 4),
    ("G3B", 16, 33, 2),
    ("G3B", 16, 33, 4),
    ("G3C", 16, 49, 1),
    ("G4", 16, 33, 5),
    ("G4", 16, 33, 17),
    ("G4", 16, 65, 5),
    ("G4", 16, 65, 17),
    ("G5", 16, 64, 64),
    ("G6", 32, 31, 1),
    ("G6", 32, 31, 2),
    ("G6", 32, 32, 1),
    ("G6", 32, 32, 2),
    ("G6", 32, 33, 1),
    ("G6", 32, 33, 2),
)


def _native_ulp(actual, rounded_reference):
    a = actual.contiguous().view(torch.int16).to(torch.int32) & 0xffff
    b = rounded_reference.contiguous().view(torch.int16).to(torch.int32) & 0xffff
    def ordered(bits):
        return torch.where(bits & 0x8000 != 0, (~bits) & 0xffff, bits | 0x8000)
    distance = (ordered(a) - ordered(b)).abs().flatten()
    return {
        "max": int(distance.max()),
        "p50": int(torch.quantile(distance.float(), 0.50)),
        "p90": int(torch.quantile(distance.float(), 0.90)),
        "p99": int(torch.quantile(distance.float(), 0.99)),
        "counts": {
            "zero": int((distance == 0).sum()),
            "one": int((distance == 1).sum()),
            "two": int((distance == 2).sum()),
            "above_two": int((distance > 2).sum()),
        },
    }


def _loss_from_similarity(raw_similarity):
    clamped = max(-1.0, min(1.0, float(raw_similarity)))
    return clamped, 1.0 - clamped


def _cosine_metrics(reference, actual):
    reference = reference.reshape(-1).to(torch.float64)
    actual = actual.reshape(-1).to(torch.float64)
    reference_norm = float(torch.linalg.vector_norm(reference))
    actual_norm = float(torch.linalg.vector_norm(actual))
    # Both zero means identical; one zero means orthogonal by diagnostic convention.
    if reference_norm == 0.0 or actual_norm == 0.0:
        raw = 1.0 if reference_norm == actual_norm else 0.0
    else:
        raw = float(torch.dot(reference, actual)) / (reference_norm * actual_norm)
    clamped, loss = _loss_from_similarity(raw)
    if torch.equal(reference, actual):
        clamped, loss = 1.0, 0.0
    elif torch.equal(reference, -actual):
        clamped, loss = -1.0, 2.0
    return {
        "raw_cosine_similarity": raw,
        "cosine_similarity": clamped,
        "cosine_loss": loss,
    }


class CosineMetricsTest(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(_cosine_metrics(torch.tensor([1., 2.]),
                                         torch.tensor([1., 2.]))["cosine_loss"], 0.0)

    def test_roundoff_above_one(self):
        self.assertEqual(_loss_from_similarity(1.0 + 1e-12), (1.0, 0.0))

    def test_orthogonal(self):
        self.assertEqual(_cosine_metrics(torch.tensor([1., 0.]),
                                         torch.tensor([0., 1.]))["cosine_loss"], 1.0)

    def test_reverse(self):
        self.assertEqual(_cosine_metrics(torch.tensor([1., 0.]),
                                         torch.tensor([-1., 0.]))["cosine_loss"], 2.0)

    def test_zero_convention(self):
        zero = torch.zeros(2)
        self.assertEqual(_cosine_metrics(zero, zero)["cosine_loss"], 0.0)
        self.assertEqual(_cosine_metrics(zero, torch.tensor([1., 0.]))["cosine_loss"], 1.0)


def _error(reference, actual):
    precision = torch.float64 if reference.dtype == torch.float64 else torch.float32
    reference = reference.to(precision)
    actual = actual.to(precision)
    difference = (reference - actual).abs()
    flat = difference.flatten()
    cosine = _cosine_metrics(reference, actual)
    failed = difference > (0.05 + 0.05 * reference.abs())
    first = failed.nonzero()
    unequal = (difference != 0).nonzero()
    maximum = (difference == difference.max()).nonzero()
    return {
        "max_abs": float(flat.max()),
        "mean_abs": float(flat.mean()),
        "p99_abs": float(torch.quantile(flat, 0.99)),
        "rms": float(torch.sqrt((flat * flat).mean())),
        **cosine,
        "failed_elements_atol_rtol_0_05": int(failed.sum()),
        "first_failed_coordinate": first[0].tolist() if first.numel() else None,
        "first_nonzero_coordinate": unequal[0].tolist() if unequal.numel() else None,
        "maximum_error_coordinate": maximum[0].tolist(),
        "nan_count": int(torch.isnan(actual).sum()),
        "inf_count": int(torch.isinf(actual).sum()),
    }


def _v2_l1_checks(candidate, baseline, actual, reference, dtype):
    checks = {
        field: candidate[field] <= 2 * baseline[field] + 1e-12
        for field in ("max_abs", "mean_abs", "p99_abs")
    }
    checks["cosine_loss"] = (
        candidate["cosine_loss"] <= 2 * baseline["cosine_loss"] + 1e-7
    )
    checks["shape_dtype_finite"] = (
        actual.shape == reference.shape and actual.dtype == dtype and
        candidate["nan_count"] == 0 and candidate["inf_count"] == 0
    )
    return checks


def _replay_capture(capture_path, output):
    tensors = load_file(str(capture_path), device="cpu")
    original_path = capture_path.parent / "tiered-operator-g1-g2-g3-g6.json"
    original = json.loads(original_path.read_text())
    case = next(item for item in original["cases"]
                if item["case_id"] == capture_path.stem)
    logical = tensors["selected_logical_ids"].tolist()
    valid = tensors["selected_valid_tokens"].tolist()
    metadata = tuple(zip(logical, valid))
    pages = [
        (tensors[f"attention_entry_k_page_{index}"],
         tensors[f"attention_entry_v_page_{index}"])
        for index in range(len(metadata))
    ]
    actual = tensors["actual_output"]
    fp32, fp64, native, mask = _reference(
        tensors["attention_entry_q_post_rope_state"], pages, metadata,
        tensors["query_positions"], float(case["softmax_scale"]), actual.dtype,
    )
    candidate_error = _error(fp32, actual)
    baseline_error = _error(fp32, native)
    checks = _v2_l1_checks(candidate_error, baseline_error, actual, fp32, actual.dtype)
    difference = (actual.float() - fp32).abs()
    saved_equal = (
        torch.equal(fp32, tensors["reference_fp32"]) and
        torch.equal(fp64, tensors["reference_fp64"]) and
        torch.equal(mask, tensors["visible_mask"])
    )
    report = {
        "status": "PASS_CPU_REPLAY" if all(checks.values()) and not bool(difference.any()) and saved_equal else "FAIL_CPU_REPLAY",
        "case_id": case["case_id"],
        "original_fail_report": str(original_path),
        "capture": str(capture_path),
        "element_count": int(difference.numel()),
        "unequal_elements_vs_fp32": int((difference != 0).sum()),
        "saved_fp32_reference_equal": torch.equal(fp32, tensors["reference_fp32"]),
        "saved_fp64_reference_equal": torch.equal(fp64, tensors["reference_fp64"]),
        "saved_visible_mask_equal": torch.equal(mask, tensors["visible_mask"]),
        "candidate_vs_fp32": candidate_error,
        "candidate_vs_fp64": _error(fp64, actual),
        "native_vs_fp32": baseline_error,
        "v2_l1_checks": checks,
    }
    destination = output / "tiered-operator-g1-cpu-replay-r1.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _reference(q, pages, metadata, query_positions, scale, dtype):
    keys = []
    values = []
    positions = []
    for index, (logical, valid) in enumerate(metadata):
        keys.append(pages[index][0][:, :valid, :].transpose(0, 1))
        values.append(pages[index][1][:, :valid, :].transpose(0, 1))
        positions.extend(range(logical * pages[index][0].shape[1],
                               logical * pages[index][0].shape[1] + valid))
    key = torch.cat(keys, dim=0).repeat_interleave(4, dim=1)
    value = torch.cat(values, dim=0).repeat_interleave(4, dim=1)
    mask = torch.tensor(positions, dtype=torch.long)[None, :] <= query_positions[:, None]

    def math_reference(precision):
        scores = torch.einsum("qhd,khd->qhk", q.to(precision), key.to(precision))
        scores = (scores * scale).masked_fill(~mask[:, None, :], -float("inf"))
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("qhk,khd->qhd", weights, value.to(precision))

    fp32 = math_reference(torch.float32)
    fp64 = math_reference(torch.float64)
    native = F.scaled_dot_product_attention(
        q.to(dtype).transpose(0, 1)[None],
        key.to(dtype).transpose(0, 1)[None],
        value.to(dtype).transpose(0, 1)[None],
        attn_mask=mask[None, None],
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )[0].transpose(0, 1)
    return fp32, fp64, native, mask


def _cross_page_replay(q, pages, metadata, query_positions, scale):
    """Diagnostic FP32 replay of per-page max, denominator, and PV sums."""
    scores_by_page = []
    values_by_page = []
    global_max = torch.full(q.shape[:2], -float("inf"))
    for index, (logical, valid) in enumerate(metadata):
        key = pages[index][0][:, :valid].float().repeat_interleave(4, dim=0)
        value = pages[index][1][:, :valid].float().repeat_interleave(4, dim=0)
        scores = torch.einsum("qhd,htd->qht", q.float(), key) * scale
        positions = torch.arange(logical * pages[index][0].shape[1],
                                 logical * pages[index][0].shape[1] + valid)
        scores.masked_fill_(positions[None, None] > query_positions[:, None, None],
                            -float("inf"))
        global_max = torch.maximum(global_max, scores.amax(dim=-1))
        scores_by_page.append(scores)
        values_by_page.append(value)
    denominator = torch.zeros_like(global_max)
    numerator = torch.zeros((*q.shape[:2], q.shape[2]), dtype=torch.float32)
    for scores, values in zip(scores_by_page, values_by_page):
        weights = torch.exp(scores - global_max.unsqueeze(-1))
        denominator.add_(weights.sum(dim=-1))
        numerator.add_(torch.einsum("qht,htd->qhd", weights, values))
    full_scores = torch.cat(scores_by_page, dim=-1)
    full_weights = torch.exp(full_scores - full_scores.amax(dim=-1, keepdim=True))
    full_values = torch.cat(values_by_page, dim=1)
    full_numerator = torch.einsum("qht,htd->qhd", full_weights, full_values)
    full_denominator = full_weights.sum(dim=-1)
    tensors = {
        "replay_global_max": global_max,
        "replay_denominator": denominator,
        "replay_pv_numerator": numerator,
    }
    metrics = {
        "global_max_vs_full_max": float((global_max - full_scores.amax(dim=-1)).abs().max()),
        "denominator_vs_full_max_abs": float((denominator - full_denominator).abs().max()),
        "pv_numerator_vs_full_max_abs": float((numerator - full_numerator).abs().max()),
    }
    return tensors, metrics


def _run_case(group, page_size, length, query_length, dtype, selection, repeat, output,
              replay_rgkv_capture=None):
    device = torch.device("cuda:0")
    dtype_name = "bf16" if dtype == torch.bfloat16 else "fp16"
    case_id = f"{group}-p{page_size}-l{length}-q{query_length}-{dtype_name}-{selection}-r{repeat}"
    original_tensors = None
    source_tensors = None
    if replay_rgkv_capture is not None:
        original_tensors = load_file(str(replay_rgkv_capture), device="cpu")
        original_source = replay_rgkv_capture.with_name(
            replay_rgkv_capture.stem + "-source.safetensors")
        source_tensors = load_file(str(original_source), device="cpu")
        if (original_tensors["selected_logical_ids"].tolist() != [2, 3] or
                original_tensors["selected_valid_tokens"].tolist() != [16, 1] or
                tuple(source_tensors["key_post_rope_input"].shape) != (49, 2, 128) or
                original_tensors["attention_entry_q_post_rope_state"].dtype != dtype):
            raise AssertionError("C0D source does not match the captured RGKV Decode case")
    seed = 42000 + 17 * page_size + 31 * length + 43 * query_length
    torch.manual_seed(seed)
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    logical_pages = math.ceil(length / page_size)
    page_bytes = 2 * 1 * 2 * page_size * 128 * 2
    policy = KVPolicy(
        storage="gpu_cpu", accuracy="sparse" if selection == "rgkv" else "exact",
        dtype=dtype_name, selection="rgkv" if selection == "rgkv" else "none",
        reuse="request_only", attention_backend="generic_cuda", page_size=page_size,
        page_budget=2 if selection == "rgkv" else 0,
        recent_window=page_size if selection == "rgkv" else 0,
        rgkv_scorer="torch_tensorized" if selection == "rgkv" else "cpu_reference",
        gpu_hot_budget_bytes=(logical_pages if group == "G3C" else 2) * page_bytes,
        cpu_budget_bytes=max(logical_pages, 2) * page_bytes,
        gpu_high_watermark_bytes=(logical_pages if group == "G3C" else 2) * page_bytes,
        gpu_low_watermark_bytes=page_bytes,
    )
    runtime = PagedKVRuntime(
        layer_count=1, num_query_heads=8, num_kv_heads=2, head_dim=128,
        page_count=max(logical_pages, 2), page_size=page_size, dtype=dtype,
        device=device, policy=policy, allow_reference=False,
    )
    captured = {}
    try:
        state = runtime.create_request(max(length, page_size))
        key_source = (source_tensors["key_post_rope_input"].to(device)
                      if source_tensors is not None else
                      torch.randn(length, 2, 128, device=device).to(dtype))
        value_source = (source_tensors["value_attention_input"].to(device)
                        if source_tensors is not None else
                        torch.randn(length, 2, 128, device=device).to(dtype))
        for start in range(0, length, page_size):
            end = min(start + page_size, length)
            runtime.append((state,), 0, key_source[start:end], value_source[start:end],
                           (end - start,))
        forced_eviction = False
        if (group == "G2" and length == 17) or group in {"G3", "G3B", "G4", "G5", "G6", "C0D"}:
            page_index = 0 if group == "G2" else logical_pages - 1
            page_key = runtime._tier_registered_key(state.block_table.handles[page_index])
            if runtime.active_tier._gpu_resident(page_key):
                runtime.active_tier.evict(page_key).wait(timeout_seconds=10.0)
                forced_eviction = True
        h2d_before_attention = runtime.profile_stats()["h2d_kv_bytes"]
        query = (original_tensors["attention_entry_q_post_rope_state"].to(device)
                 if original_tensors is not None else
                 torch.randn(query_length, 8, 128, device=device).to(dtype))
        source_path = output / f"{case_id}-source.safetensors"
        save_file({
            "query_attention_entry_requested": query.detach().cpu().clone(),
            "key_post_rope_input": key_source.detach().cpu().clone(),
            "value_attention_input": value_source.detach().cpu().clone(),
        }, str(source_path))
        phase = ("full_prefill" if query_length == length else
                 "short_suffix" if selection == "rgkv" and query_length == 1 else
                 "decode" if query_length == 1 else "short_suffix")
        if group == "G3C":
            phase = "decode"
        if group == "G4":
            phase = "chunked_prefill"
        if group in {"G3B", "C0D"}:
            fixed = ((1,) if length == 32 else (1, 2)) if group == "G3B" else (2, 3)

            def fixed_selection(requests, layer, query_tensor, batch):
                del requests, layer, query_tensor
                indices = torch.tensor(fixed, device=batch.flat_block_table.device)
                return SelectedPageView(
                    flat_page_ids=batch.flat_block_table[indices],
                    block_table_indptr=torch.tensor(
                        [0, len(fixed)], dtype=batch.block_table_indptr.dtype,
                        device=batch.flat_block_table.device),
                    logical_block_ids=batch.flat_logical_block_ids[indices],
                    page_valid_tokens=batch.flat_page_valid_tokens[indices],
                    selection_name="captured_rgkv_diagnostic" if group == "C0D"
                                   else "fixed_sparse_diagnostic", exact=False,
                    metadata={"fixed_logical_pages": fixed},
                )

            runtime.selection.select = fixed_selection
        if group == "G3C":
            real_selection = runtime.selection.select

            def capture_selection(requests, layer, query_tensor, batch):
                selected = real_selection(requests, layer, query_tensor, batch)
                captured["selected_view"] = selected
                captured["batch_view"] = batch
                return selected

            runtime.selection.select = capture_selection
        original_execute = runtime._tier_streaming_attention.execute

        def capture_execute(request, page_loader, page_metadata=None):
            if page_metadata is None:
                raise AssertionError("diagnostic requires page_metadata")
            captured["query"] = request.query.detach().cpu().clone()
            captured["query_positions"] = request.batch_view.query_positions.detach().cpu().clone()
            captured["scale"] = float(request.softmax_scale)
            captured["metadata"] = tuple((int(a), int(b)) for a, b in page_metadata)
            captured["selected_physical_page_ids"] = request.flat_block_table.detach().cpu().tolist()
            captured["pages"] = {}
            captured["visit_order"] = []

            @contextmanager
            def capture_loader(index):
                with page_loader(index) as (key_page, value_page):
                    captured["visit_order"].append(index)
                    if index not in captured["pages"]:
                        captured["pages"][index] = (
                            key_page.detach().cpu().clone(),
                            value_page.detach().cpu().clone(),
                        )
                    yield key_page, value_page

            return original_execute(request, capture_loader, page_metadata=page_metadata)

        runtime._tier_streaming_attention.execute = capture_execute
        result = runtime.attend((state,), 0, query, (query_length,), phase=phase)
        torch.cuda.synchronize(device)
        profile = runtime.profile_stats()
        if group == "G3C":
            selected = captured["selected_view"]
            captured["query"] = query.detach().cpu().clone()
            captured["query_positions"] = captured["batch_view"].query_positions.detach().cpu().clone()
            captured["scale"] = float(runtime.softmax_scale)
            logical_ids = selected.logical_block_ids.detach().cpu().tolist()
            valid_tokens = selected.page_valid_tokens.detach().cpu().tolist()
            captured["metadata"] = tuple(zip(logical_ids, valid_tokens))
            captured["selected_physical_page_ids"] = selected.flat_page_ids.detach().cpu().tolist()
            captured["pages"] = {}
            for index, logical in enumerate(logical_ids):
                key = runtime._tier_registered_key(state.block_table.handles[logical])
                wave = runtime.active_tier.acquire_wave(
                    (key,), request_id=f"g3c-capture:{case_id}:{index}",
                    timeout=runtime.prefetch_timeout_seconds, layer=0,
                )
                try:
                    page = wave.layer_pages(0)[0]
                    captured["pages"][index] = (
                        page.key.detach().cpu().clone(),
                        page.value.detach().cpu().clone(),
                    )
                finally:
                    wave.close(timeout=runtime.prefetch_timeout_seconds)
            if len(logical_ids) >= logical_pages or selected.exact:
                raise AssertionError("G3C production RGKV Decode did not select sparse pages")
            if profile["actual_attention_execution_summary"]["last"]["execution_path"] != "active_tier_device_selected":
                raise AssertionError("G3C did not use real device-selected Decode")
        elif result.provider_metrics.get("provider") != "tiered_streaming_exact_torch":
            raise AssertionError("actual Attention engine is not tiered_streaming_exact_torch")
        if group != "G3C" and profile["actual_attention_execution_summary"]["last"]["execution_path"] != "active_tier_streaming":
            raise AssertionError("runtime did not trace Active Tier streaming")
        if group == "G2" and length == 17:
            if captured["metadata"] != ((0, 16), (1, 1)):
                raise AssertionError("G2 boundary did not read both logical pages and one-token tail")
            if result.provider_metrics["streamed_page_visits"] != 4:
                raise AssertionError("G2 boundary did not complete both softmax passes")
            if profile["h2d_kv_bytes"] <= h2d_before_attention:
                raise AssertionError("G2 boundary did not migrate a selected page H2D")
        if group in {"G3", "G3B"}:
            expected_positions = torch.arange(length - query_length, length)
            if not torch.equal(captured["query_positions"], expected_positions):
                raise AssertionError("G3 query positions do not match the suffix")
            if not all(
                0 <= logical < logical_pages and
                valid == min(page_size, length - logical * page_size)
                for logical, valid in captured["metadata"]
            ):
                raise AssertionError("G3 selected logical page or tail length is wrong")
            if group == "G3B" and [logical for logical, _ in captured["metadata"]] != list(fixed):
                raise AssertionError("G3B fixed sparse pages changed")
            if group == "G3" and selection == "dense" and [logical for logical, _ in captured["metadata"]] != list(range(logical_pages)):
                raise AssertionError("G3 dense selection omitted a logical page")
            if selection == "rgkv" and length == 33 and len(captured["metadata"]) >= logical_pages:
                raise AssertionError("G3 RGKV did not exclude a logical page")
            if result.provider_metrics["streamed_page_visits"] != 2 * len(captured["metadata"]):
                raise AssertionError("G3 did not visit every selected page twice")
            if group == "G3B" and not all(
                any(logical * page_size <= position < logical * page_size + valid
                    for logical, valid in captured["metadata"])
                for position in captured["query_positions"].tolist()
            ):
                raise AssertionError("G3B query has no visible selected KV token")
            if profile["h2d_kv_bytes"] <= h2d_before_attention:
                raise AssertionError("G3 did not migrate the selected tail page H2D")
        if group == "G6":
            if not torch.equal(captured["query_positions"],
                               torch.arange(length - query_length, length)):
                raise AssertionError("G6 query positions do not match the suffix")
            if captured["metadata"] != tuple(
                (logical, min(page_size, length - logical * page_size))
                for logical in range(logical_pages)
            ):
                raise AssertionError("G6 page order or tail valid length is wrong")
            if result.provider_metrics["streaming_passes"] != 2 or result.provider_metrics["streamed_page_visits"] != 2 * logical_pages:
                raise AssertionError("G6 did not visit each page twice")
            if profile["h2d_kv_bytes"] <= h2d_before_attention:
                raise AssertionError("G6 did not migrate a selected page H2D")
        if group == "G4":
            expected_positions = torch.arange(length - query_length, length)
            expected_metadata = tuple(
                (logical, min(page_size, length - logical * page_size))
                for logical in range(logical_pages)
            )
            expected_visits = list(range(logical_pages)) * 2
            if not torch.equal(captured["query_positions"], expected_positions):
                raise AssertionError("G4 Chunk query positions do not match suffix")
            if captured["metadata"] != expected_metadata:
                raise AssertionError("G4 page order or valid lengths differ")
            if captured["visit_order"] != expected_visits:
                raise AssertionError("G4 two-pass page visit order differs")
            if result.provider_metrics["streaming_passes"] != 2 or result.provider_metrics["streamed_page_visits"] != 2 * logical_pages:
                raise AssertionError("G4 two-pass metrics differ")
            if profile["h2d_kv_bytes"] <= h2d_before_attention:
                raise AssertionError("G4 selected tail page did not migrate H2D")
        if group == "G5":
            if phase != "full_prefill" or not torch.equal(
                captured["query_positions"], torch.arange(64)
            ):
                raise AssertionError("G5 Full Prefill query positions differ")
            if captured["metadata"] != ((0, 16), (1, 16), (2, 16), (3, 16)):
                raise AssertionError("G5 page order or valid lengths differ")
            if captured["visit_order"] != [0, 1, 2, 3, 0, 1, 2, 3]:
                raise AssertionError("G5 two-pass page visit order differs")
            if result.provider_metrics["streaming_passes"] != 2 or result.provider_metrics["streamed_page_visits"] != 8:
                raise AssertionError("G5 two-pass metrics differ")
            if profile["h2d_kv_bytes"] <= h2d_before_attention:
                raise AssertionError("G5 selected page did not migrate H2D")
        if group == "C0D":
            if captured["metadata"] != ((2, 16), (3, 1)):
                raise AssertionError("C0D selected pages differ from real RGKV capture")
            if not torch.equal(captured["query_positions"], original_tensors["query_positions"]):
                raise AssertionError("C0D query position differs from capture")
            if result.provider_metrics["streaming_passes"] != 2 or result.provider_metrics["streamed_page_visits"] != 4:
                raise AssertionError("C0D Tiered engine did not visit selected pages twice")
            if profile["h2d_kv_bytes"] <= h2d_before_attention:
                raise AssertionError("C0D selected page did not migrate H2D")
        pages = [captured["pages"][index] for index in range(len(captured["metadata"]))]
        for index, (logical, valid) in enumerate(captured["metadata"]):
            start = logical * page_size
            expected_key = key_source[start:start + valid].cpu().transpose(0, 1)
            expected_value = value_source[start:start + valid].cpu().transpose(0, 1)
            if not (torch.equal(pages[index][0][:, :valid], expected_key) and
                    torch.equal(pages[index][1][:, :valid], expected_value)):
                raise AssertionError(f"KV page input mismatch at selected index {index}")
        fp32, fp64, native, mask = _reference(
            captured["query"], pages, captured["metadata"],
            captured["query_positions"], captured["scale"], dtype,
        )
        if group == "C0D" and not (
            torch.equal(mask, original_tensors["visible_mask"]) and
            torch.equal(fp32, original_tensors["reference_fp32"])
        ):
            raise AssertionError("C0D mask or FP32 reference differs from real RGKV capture")
        if group == "G6" and not torch.equal(
            mask,
            torch.arange(length)[None, :] <=
            torch.arange(length - query_length, length)[:, None],
        ):
            raise AssertionError("G6 causal visibility differs from query positions")
        if group == "G4" and not torch.equal(
            mask,
            torch.arange(length)[None, :] <=
            torch.arange(length - query_length, length)[:, None],
        ):
            raise AssertionError("G4 causal visibility differs from Chunk positions")
        if group == "G5":
            expected_mask = torch.tril(torch.ones((64, 64), dtype=torch.bool))
            if not torch.equal(mask, expected_mask):
                raise AssertionError("G5 full causal mask differs")
            visible = mask.sum(dim=1)
            if any(int(visible[index]) != index + 1
                   for index in (0, 15, 16, 31, 32, 47, 48, 63)):
                raise AssertionError("G5 page-boundary causal visibility differs")
        replay_tensors, replay_metrics = _cross_page_replay(
            captured["query"], pages, captured["metadata"],
            captured["query_positions"], captured["scale"],
        ) if group in {"G3", "G3B", "G4", "G5", "G6", "C0D"} else ({}, None)
        actual = result.output.detach().cpu().clone()
        candidate_error = _error(fp32, actual)
        baseline_error = _error(fp32, native)
        fp64_error = _error(fp64, actual)
        gate = _v2_l1_checks(candidate_error, baseline_error, actual, fp32, dtype)
        tensor_path = output / f"{case_id}.safetensors"
        tensors = {
            "attention_entry_q_post_rope_state": captured["query"],
            "query_positions": captured["query_positions"],
            "selected_logical_ids": torch.tensor([a for a, _ in captured["metadata"]], dtype=torch.int32),
            "selected_valid_tokens": torch.tensor([b for _, b in captured["metadata"]], dtype=torch.int32),
            "selected_physical_page_ids": torch.tensor(captured["selected_physical_page_ids"], dtype=torch.int32),
            "actual_output": actual,
            "reference_fp32": fp32,
            "reference_fp64": fp64,
            "native_baseline": native,
            "visible_mask": mask,
            **({
                "original_generic_cuda_output": original_tensors["actual_output"],
                "original_selected_physical_page_ids": original_tensors["selected_physical_page_ids"],
            } if original_tensors is not None else {}),
            **replay_tensors,
        }
        for index, (key_page, value_page) in enumerate(pages):
            tensors[f"attention_entry_k_page_{index}"] = key_page
            tensors[f"attention_entry_v_page_{index}"] = value_page
        save_file({key: value.contiguous() for key, value in tensors.items()},
                  str(tensor_path))
        record = {
            "case_id": case_id, "group": group, "page_size": page_size,
            "sequence_length": length, "query_length": query_length,
            "dtype": dtype_name, "selection": selection, "seed": seed,
            "repeat": repeat, "phase": phase, "head_dim": 128,
            "gqa": 4, "softmax_scale": captured["scale"],
            "selected_logical_ids": [a for a, _ in captured["metadata"]],
            "selected_valid_tokens": [b for _, b in captured["metadata"]],
            "selected_physical_page_ids": captured["selected_physical_page_ids"],
            "actual_engine": result.provider_metrics["provider"],
            "execution_trace": profile["actual_attention_execution_summary"]["last"],
            "selection_exact": result.provider_metrics.get(
                "selection_exact", captured["selected_view"].exact if group == "G3C" else None),
            "selection_contract": (
                "tiered_fixed_sparse_selected_page_diagnostic"
                if group == "G3B" else selection
            ),
            "qualification": "DIAGNOSTIC_ONLY" if group in {"C0D", "G4", "G5"} else "UNCONFIRMED",
            "real_rgkv_source_capture": str(replay_rgkv_capture) if replay_rgkv_capture else None,
            "excluded_logical_ids": sorted(set(range(logical_pages)) -
                                           {a for a, _ in captured["metadata"]}),
            "streaming_passes": result.provider_metrics.get("streaming_passes"),
            "streamed_page_visits": result.provider_metrics.get("streamed_page_visits"),
            "two_pass_page_visit_order": captured["visit_order"] if group in {"G4", "G5"} else None,
            "query_start": length - query_length if group in {"G4", "G5"} else None,
            "causal_visible_counts_at_boundaries": (
                {str(index): int(mask[index].sum())
                 for index in (0, 15, 16, 31, 32, 47, 48, 63)}
                if group == "G5" else None
            ),
            "cross_page_fp32_replay": replay_metrics,
            "forced_eviction_before_attention": forced_eviction,
            "h2d_attention_delta_bytes": profile["h2d_kv_bytes"] - h2d_before_attention,
            "candidate_vs_fp32": candidate_error,
            "candidate_vs_fp64": fp64_error,
            "native_vs_fp32": baseline_error,
            "candidate_ulp_vs_rounded_fp32": _native_ulp(actual, fp32.to(dtype)),
            "native_ulp_vs_rounded_fp32": _native_ulp(native, fp32.to(dtype)),
            "v2_l1_checks": gate, "passed": all(gate.values()),
            "tensor_capture": str(tensor_path),
            "source_capture": str(source_path),
            "gpu_allocated_before_bytes": before,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "runtime_profile_at_attention": {
                key: profile[key] for key in (
                    "gpu_kv_used_pages", "cpu_kv_used_bytes", "h2d_kv_bytes",
                    "d2h_kv_bytes", "total_pin_count", "pending_tier_operations",
                )
            },
        }
        runtime.reset(state)
        after_reset = runtime.profile_stats()
        record["resource_after_reset"] = {
            key: after_reset[key] for key in (
                "kv_pool_allocated_pages", "total_pin_count", "pending_tier_operations",
            )
        }
        if any(record["resource_after_reset"].values()):
            record["passed"] = False
            record["resource_release_failure"] = True
        if group in {"G4", "G5"}:
            (output / f"{case_id}.json").write_text(
                json.dumps(record, indent=2, default=str) + "\n"
            )
        return record
    finally:
        runtime.close()
        gc.collect()
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--replay-capture", type=Path)
    parser.add_argument("--replay-rgkv-capture", type=Path)
    parser.add_argument("--single-case")
    parser.add_argument("--group")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CosineMetricsTest)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.replay_capture is not None:
        return 0 if _replay_capture(args.replay_capture, output)["status"] == "PASS_CPU_REPLAY" else 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    process = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    report = {
        "status": "RUNNING", "qualification": "UNCONFIRMED",
        "scope": args.single_case or args.group or "G1,G2,G3,G4,G5,G6 real Active Tier GPU operator diagnostics",
        "device": torch.cuda.get_device_name(0),
        "device_capability": torch.cuda.get_device_capability(0),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "memory_free_total_bytes": torch.cuda.mem_get_info(0),
        "compute_processes_before": process.stdout.strip(),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "cases": [],
    }
    report_path = output / (f"{args.group.lower()}-summary.json"
                            if args.group in {"G4", "G5"} else
                            "tiered-operator-g1-g2-g3-g6.json")
    if args.group in {"G4", "G5"}:
        report["qualification"] = "DIAGNOSTIC_ONLY"
    if process.stdout.strip():
        report["status"] = "BLOCKED_GPU_NOT_EXCLUSIVE"
        report_path.write_text(json.dumps(report, indent=2, default=str))
        return 2
    if args.replay_rgkv_capture is not None:
        original = load_file(str(args.replay_rgkv_capture), device="cpu")
        dtype = original["attention_entry_q_post_rope_state"].dtype
        repeat = int(args.replay_rgkv_capture.stem.rsplit("-r", 1)[1])
        report["scope"] = "C0D diagnostic replay of real RGKV selected pages"
        report["qualification"] = "DIAGNOSTIC_ONLY"
        try:
            record = _run_case("C0D", 16, 49, 1, dtype, "captured_rgkv",
                               repeat, output, replay_rgkv_capture=args.replay_rgkv_capture)
        except BaseException as error:
            report["status"] = "FAIL_DIAGNOSTIC"
            report["failure"] = {"capture": str(args.replay_rgkv_capture),
                                 "error": repr(error)}
            report_path.write_text(json.dumps(report, indent=2, default=str))
            raise
        report["cases"].append(record)
        report["status"] = "PASS_DIAGNOSTIC_ONLY" if record["passed"] else "FAIL_DIAGNOSTIC"
        report_path.write_text(json.dumps(report, indent=2, default=str))
        return 0 if record["passed"] else 1
    selected_cases = 0
    for group, page_size, length, query_length in GEOMETRIES:
        if args.group is not None and group != args.group:
            continue
        for dtype in (torch.bfloat16, torch.float16):
            for selection in (("fixed_sparse",) if group == "G3B" else
                              ("rgkv",) if group == "G3C" else
                              ("dense",) if group in {"G4", "G5"} else ("dense", "rgkv")):
                for repeat in range(3):
                    case_id = f"{group}-p{page_size}-l{length}-q{query_length}-{'bf16' if dtype == torch.bfloat16 else 'fp16'}-{selection}-r{repeat}"
                    if args.single_case is not None and case_id != args.single_case:
                        continue
                    selected_cases += 1
                    try:
                        record = _run_case(group, page_size, length, query_length,
                                           dtype, selection, repeat, output)
                    except BaseException as error:
                        report["status"] = "FAIL"
                        report["failure"] = {
                            "case": [group, page_size, length, query_length,
                                     str(dtype), selection, repeat],
                            "error": repr(error),
                        }
                        report_path.write_text(json.dumps(report, indent=2, default=str))
                        raise
                    report["cases"].append(record)
                    report_path.write_text(json.dumps(report, indent=2, default=str))
                    if not record["passed"]:
                        report["status"] = "FAIL"
                        report_path.write_text(json.dumps(report, indent=2, default=str))
                        return 1
                    if group in {"G4", "G5"} and repeat == 2:
                        replicas = report["cases"][-3:]
                        for field, names in (
                            ("source_capture", (
                                "query_attention_entry_requested", "key_post_rope_input",
                                "value_attention_input")),
                            ("tensor_capture", (
                                "query_positions", "visible_mask", "reference_fp32",
                                "reference_fp64", "native_baseline", "actual_output")),
                        ):
                            first = load_file(replicas[0][field], device="cpu")
                            for replica in replicas[1:]:
                                current = load_file(replica[field], device="cpu")
                                if any(not torch.equal(first[name], current[name])
                                       for name in names):
                                    report["status"] = "FAIL_REPEAT_MISMATCH"
                                    report["failure"] = {"case": case_id,
                                                         "capture": field}
                                    report_path.write_text(json.dumps(report, indent=2, default=str))
                                    return 1
                        report.setdefault("repeat_groups_checked", []).append(
                            {"length": length, "query_length": query_length,
                             "dtype": str(dtype), "equal": True}
                        )
    report["status"] = (
        "PASS_G4_DIAGNOSTIC_24" if args.group == "G4" and selected_cases == 24
        else "PASS_G5_DIAGNOSTIC_6" if args.group == "G5" and selected_cases == 6
        else "INCOMPLETE_G4" if args.group == "G4"
        else "INCOMPLETE_G5" if args.group == "G5"
        else
        "PASS_SINGLE_CASE_ONLY" if args.single_case is not None and selected_cases == 1
        else "PASS_OPERATOR_BATCH_ONLY" if selected_cases else "NO_MATCHING_CASE"
    )
    report_path.write_text(json.dumps(report, indent=2, default=str))
    return 0 if selected_cases and not report["status"].startswith("INCOMPLETE_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
