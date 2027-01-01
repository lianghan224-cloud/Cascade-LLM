#!/usr/bin/env python3
"""Validate a real Llama-family checkpoint and optionally compare logits."""

import argparse
from argparse import Namespace
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layer_streaming import (  # noqa: E402
    ExecutionPolicy,
    MemoryPlanner,
    WeightFormat,
    adapter_for_config,
    build_static_transformer_placement,
)
from layer_streaming.policy_resolution import (  # noqa: E402
    effective_policy_report,
    resolve_execution_policy,
)
from layer_streaming.config_cli import parse_with_config, resolve_kv_prefill_default  # noqa: E402
from layer_streaming.model_config import load_local_model_config, require_qualified_streaming_model  # noqa: E402
from compare_reference import (  # noqa: E402
    compare,
    parse_byte_size,
    reference_outputs,
    streaming_outputs,
)


ACCEPTANCE_REPORT_SCHEMA_VERSION = 1


def parse_ids(value):
    result = [int(item) for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("token list cannot be empty")
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--input-ids", type=parse_ids)
    parser.add_argument("--decode-ids", type=parse_ids)
    parser.add_argument(
        "--backend",
        choices=(
            "checkpoint",
            "bf16_linear",
            "fp16_linear",
            "int8_dequant_bf16_fallback",
            "int8_dequant_fp16_fallback",
            "int4_dequant_bf16_fallback",
            "int4_dequant_fp16_fallback",
            "fused_w8a16",
            "fused_w4a16",
            "fused_w8a8",
        ),
        default="checkpoint",
    )
    parser.add_argument(
        "--provider", choices=("none", "cutlass"), default="none"
    )
    parser.add_argument("--provider-library")
    parser.add_argument(
        "--granularity",
        choices=("matrix", "matrix_group", "layer"),
        default="matrix_group",
    )
    parser.add_argument(
        "--weight-store", "--host-store",
        choices=("full_pinned", "pinned_staging"),
        default="pinned_staging",
    )
    parser.add_argument(
        "--vocab-mode",
        choices=("resident", "streamed"),
        help="Deprecated shorthand for both vocabulary placements",
    )
    parser.add_argument("--embedding-mode", choices=("auto", "resident", "streamed"), default="auto")
    parser.add_argument("--lm-head-mode", choices=("auto", "resident", "streamed"), default="auto")
    parser.add_argument("--prefetch-depth", type=int, choices=tuple(range(0, 9)))
    parser.add_argument("--weight-format", choices=("auto",) + tuple(item.value for item in WeightFormat), default="auto")
    parser.add_argument("--quant-granularity", choices=("auto", "per_channel", "per_group"), default="auto")
    parser.add_argument("--group-size", type=int, choices=(32, 64, 128))
    parser.add_argument("--scale-dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--embedding-dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--lm-head-dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--norm-dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--vocab-chunk-mib", type=float)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument(
        "--kv-attention-backend",
        choices=(
            "generic_cuda",
            "sm80",
            "sm86",
            "sm89",
            "sm90",
            "reference_paged_exact",
            "legacy_gather_sdpa_reference",
            "page_local_sdpa",
        ),
        default="generic_cuda",
    )
    parser.add_argument(
        "--allow-kv-reference",
        action="store_true",
        help="Explicitly permit a diagnostic reference paged provider.",
    )
    parser.add_argument("--kv-prefill-backend", default="reference_paged_exact")
    parser.add_argument("--diagnostic-reinject-layer0-attention", action="store_true")
    parser.add_argument("--diagnostic-reinject-all-attention", action="store_true")
    parser.add_argument("--atol", type=float, default=5e-2)
    parser.add_argument("--rtol", type=float, default=5e-2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--gpu-resident-weight-budget",
        type=parse_byte_size,
        default=0,
    )
    parser.add_argument(
        "--ignore-memlock-limit",
        action="store_true",
        help=(
            "Treat only RLIMIT_MEMLOCK preflight failures as warnings. "
            "Use this only after verifying that the CUDA pinned allocator works."
        ),
    )
    return resolve_kv_prefill_default(parse_with_config(parser))


def tokenizer_report(tokenizer, geometry):
    special_ids = {
        name: getattr(tokenizer, name, None)
        for name in (
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "unk_token_id",
        )
    }
    invalid = {
        name: value
        for name, value in special_ids.items()
        if value is not None
        and (int(value) < 0 or int(value) >= geometry.vocab_size)
    }
    tokenizer_size = len(tokenizer)
    errors = []
    if tokenizer_size > geometry.vocab_size:
        errors.append(
            "tokenizer size {} exceeds model vocab {}".format(
                tokenizer_size, geometry.vocab_size
            )
        )
    if invalid:
        errors.append(
            "special token ids outside model vocabulary: {}".format(invalid)
        )
    return {
        "ok": not errors,
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_size": tokenizer_size,
        "model_vocab_size": geometry.vocab_size,
        "special_token_ids": special_ids,
        "chat_template_present": bool(
            getattr(tokenizer, "chat_template", None)
        ),
        "errors": errors,
    }


def default_ids(tokenizer, geometry):
    bos = tokenizer.bos_token_id
    if bos is None or not 0 <= int(bos) < geometry.vocab_size:
        bos = 1 if geometry.vocab_size > 1 else 0
    candidates = [
        int(bos),
        min(4, geometry.vocab_size - 1),
        min(7, geometry.vocab_size - 1),
    ]
    decode = [min(9, geometry.vocab_size - 1)]
    return candidates, decode


def _comparison_outputs(args, policy, config, device, prefill, decode, inferred):
    reference = reference_outputs(
        args.checkpoint,
        config,
        device,
        prefill,
        decode,
        inferred,
        capture_all_attention_inputs=args.diagnostic_reinject_all_attention,
    )
    compare_args = Namespace(
        checkpoint=args.checkpoint,
        weight_format=args.weight_format,
        quant_granularity=args.quant_granularity,
        group_size=args.group_size,
        scale_dtype=args.scale_dtype,
        embedding_dtype=args.embedding_dtype,
        lm_head_dtype=args.lm_head_dtype,
        norm_dtype=args.norm_dtype,
        backend=args.backend,
        granularity=args.granularity,
        weight_store=args.weight_store,
        embedding_mode=policy.embedding_mode.value,
        lm_head_mode=policy.lm_head_mode.value,
        slots=args.slots,
        prefetch_depth=policy.prefetch_depth,
        vocab_chunk_bytes=policy.vocab_chunk_bytes,
        gpu_resident_weight_budget=args.gpu_resident_weight_budget,
        block_size=16,
        kv_prefill_backend=args.kv_prefill_backend,
        kv_attention_backend=args.kv_attention_backend,
        allow_kv_reference=args.allow_kv_reference,
        diagnostic_reinject_layer0_attention=args.diagnostic_reinject_layer0_attention,
        diagnostic_reinject_all_attention=args.diagnostic_reinject_all_attention,
        top_k=args.top_k,
        profile=True,
        provider=args.provider,
        provider_library=args.provider_library,
    )
    if args.diagnostic_reinject_layer0_attention or args.diagnostic_reinject_all_attention:
        compare_args.reinjection_reference = reference
    candidate = streaming_outputs(
        compare_args,
        config,
        device,
        prefill,
        decode,
    )
    return reference, candidate


def main():
    args = parse_args()
    from layer_streaming.model_registry import inspect_checkpoint, require_entry, resolve_model
    spec = resolve_model(args.checkpoint)
    compatibility = inspect_checkpoint(args.checkpoint) if args.metadata_only else None
    if args.metadata_only and (spec.family.metadata_only_serve
                               or compatibility["structural"]["status"] != "headers_valid"
                               or compatibility["tokenizer"]["status"] != "metadata_present"):
        # Never instantiate a tokenizer/provider or allocate GPU for an unavailable executor.
        ok = (compatibility["structural"]["status"] == "headers_valid"
              and compatibility["tokenizer"]["status"] == "metadata_present")
        report = {"schema_version": ACCEPTANCE_REPORT_SCHEMA_VERSION, "ok": ok,
                  "metadata_only": True, "checkpoint": str(args.checkpoint.resolve()),
                  "model_compatibility": compatibility}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        if not ok: raise SystemExit(1)
        return
    if not args.metadata_only:
        try:
            require_entry(spec, "reference_compare")
        except ValueError as error:
            raise SystemExit(str(error)) from error
    config = load_local_model_config(args.checkpoint)
    from layer_streaming.model_config import check_entry_discovery
    try:
        check_entry_discovery(args.checkpoint, spec, config)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if args.provider == "cutlass" and not args.metadata_only:
        from layer_streaming.providers.cutlass import (
            load_cutlass_w8a16_provider,
        )

        load_cutlass_w8a16_provider(args.provider_library)
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True
    )
    adapter = adapter_for_config(config)
    geometry = adapter.build_geometry(config)
    inferred = ExecutionPolicy.from_config(config)
    if args.vocab_chunk_mib is not None and args.vocab_chunk_mib <= 0:
        raise SystemExit("--vocab-chunk-mib must be positive")
    policy = resolve_execution_policy(
        config,
        granularity=args.granularity,
        weight_store=args.weight_store,
        vocab_mode=args.vocab_mode,
        embedding_mode=args.embedding_mode,
        lm_head_mode=args.lm_head_mode,
        slots=args.slots,
        prefetch_depth=args.prefetch_depth,
        weight_format=args.weight_format,
        quant_granularity=args.quant_granularity,
        group_size=args.group_size,
        scale_dtype=args.scale_dtype,
        embedding_dtype=args.embedding_dtype,
        lm_head_dtype=args.lm_head_dtype,
        norm_dtype=args.norm_dtype,
        vocab_chunk_bytes=(
            None if args.vocab_chunk_mib is None else int(args.vocab_chunk_mib * 1024 ** 2)
        ),
        linear_backend=(
            None if args.backend == "checkpoint" else args.backend
        ),
    )
    plan = adapter.build_execution_plan(config, policy)
    transformer_placement = build_static_transformer_placement(
        plan, args.gpu_resident_weight_budget
    )
    validation = adapter.validate_checkpoint(
        args.checkpoint, config, policy
    )
    tokenizer_status = tokenizer_report(tokenizer, geometry)
    input_ids, decode_ids = default_ids(tokenizer, geometry)
    input_ids = args.input_ids or input_ids
    decode_ids = args.decode_ids or decode_ids
    for token in input_ids + decode_ids:
        if token < 0 or token >= geometry.vocab_size:
            raise SystemExit(
                "token id {} is outside model vocabulary".format(token)
            )
    total_length = len(input_ids) + len(decode_ids)
    if total_length > geometry.max_position_embeddings:
        raise SystemExit("acceptance sequence exceeds model context limit")
    preflight = MemoryPlanner(
        plan,
        geometry,
        policy=policy,
        max_context=total_length,
        max_prefill_tokens=len(input_ids),
        embedding_staging_rows=len(input_ids),
        return_full_logits=True,
        logits_tokens=len(input_ids),
        top_k=args.top_k,
        transformer_placement=transformer_placement,
    ).preflight(
        None if args.metadata_only else args.device,
        raise_on_error=False,
    )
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
    comparison = None
    ok = validation.ok and tokenizer_status["ok"] and preflight.ok
    if not args.metadata_only and ok:
        loaded_spec = resolve_model(config)
        if loaded_spec.family is not spec.family:
            raise SystemExit("checkpoint model family changed before reference comparison")
        try:
            require_entry(loaded_spec, "reference_compare")
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required unless --metadata-only is set")
        device = torch.device(args.device)
        prefill = torch.tensor(
            [input_ids], dtype=torch.long, device=device
        )
        decode = [
            torch.tensor([[token]], dtype=torch.long, device=device)
            for token in decode_ids
        ]
        reference, candidate = _comparison_outputs(
            args, policy, config, device, prefill, decode, inferred
        )
        comparison_ok, comparisons = compare(
            reference,
            candidate,
            args.atol,
            args.rtol,
            args.top_k,
        )
        comparison = {
            "ok": comparison_ok,
            "atol": args.atol,
            "rtol": args.rtol,
            "outputs": comparisons,
        }
        ok = ok and comparison_ok
    report = {
        "schema_version": ACCEPTANCE_REPORT_SCHEMA_VERSION,
        **({"model_compatibility": compatibility} if compatibility else {}),
        "ok": ok,
        "checkpoint": str(args.checkpoint.resolve()),
        "synthetic": (
            (args.checkpoint / "generation_manifest.json").is_file()
        ),
        "metadata_only": args.metadata_only,
        "effective_policy": effective_policy_report(policy, args._option_sources),
        "geometry": geometry.as_dict(),
        "weight_format": policy.weight_format.value,
        "backend_requested": args.backend,
        "planned_backends": sorted(
            {
                tensor.backend
                for unit in plan.units
                for tensor in unit.tensors
                if tensor.backend
            }
        ),
        "transformer_placement": transformer_placement.as_dict(),
        "checkpoint_validation": validation.as_dict(),
        "tokenizer": tokenizer_status,
        "memory_preflight": preflight.as_dict(),
        "input_ids": input_ids,
        "decode_ids": decode_ids,
        "kv_prefill_backend": args.kv_prefill_backend,
        "kv_attention_backend": args.kv_attention_backend,
        "allow_kv_reference": args.allow_kv_reference,
        "diagnostic_reinject_layer0_attention": args.diagnostic_reinject_layer0_attention,
        "diagnostic_reinject_all_attention": args.diagnostic_reinject_all_attention,
        "comparison": comparison,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "ok": ok,
                "synthetic": report["synthetic"],
                "metadata_only": args.metadata_only,
                "weight_format": report["weight_format"],
                "planned_backends": report["planned_backends"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
