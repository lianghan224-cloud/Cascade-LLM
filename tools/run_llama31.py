#!/usr/bin/env python3
"""Run a local Llama-family checkpoint through the generic streaming runtime."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.byte_sizes import parse_byte_size  # noqa: E402
from layer_streaming import (  # noqa: E402
    BackendSelection,
    CompatibilityRequest,
    CompatibilityResolver,
    ExecutionPolicy,
    GenerationSession,
    HardwareDetector,
    KVPolicy,
    MemoryPlanner,
    SamplingConfig,
    WeightFormat,
    adapter_for_config,
    build_compatibility_report,
    build_inference_report,
    kv_page_pool_bytes,
    build_static_transformer_placement,
    default_provider_registry,
)
from layer_streaming.policy_resolution import (  # noqa: E402
    effective_policy_report,
)
from layer_streaming.attention.paged.native_flash_sdpa import (  # noqa: E402
    NATIVE_FLASH_SDPA_MHA_DECODE,
)
from layer_streaming.config_cli import (  # noqa: E402
    parse_cuda_device, parse_with_config, require_visible_cuda, resolve_kv_prefill_default,
)
from layer_streaming.engine import open_dense_streaming_resources  # noqa: E402
from layer_streaming.model_config import (  # noqa: E402
    load_local_model_config, require_dense_executor,
)
from layer_streaming.timing import GenerationTiming, resource_config  # noqa: E402


BACKEND_CHOICES = (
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
)


def sampled_step_topk(session):
    state = session.model_state
    return {"indices": state.topk_indices.reshape(-1).cpu().tolist(),
            "values": state.topk_values.reshape(-1).float().cpu().tolist()}


ACTIVE_TIER_CLI_SCHEMA_VERSION = 1


def parse_nonnegative_int(value):
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an integer") from error
    if result < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return result


def resolve_gpu_hot_budget_bytes(args, geometry, kv_dtype_name):
    """Resolve the mutually-exclusive page/byte CLI forms to Policy bytes."""

    if args.kv_gpu_hot_pages:
        return kv_page_pool_bytes(
            layer_count=geometry.num_hidden_layers,
            page_count=args.kv_gpu_hot_pages,
            num_key_value_heads=geometry.num_key_value_heads,
            page_size=args.kv_block_size,
            head_dim=geometry.head_dim,
            batch_size=1,
            dtype=kv_dtype_name,
        )
    return int(args.kv_gpu_hot_budget)


def kv_tensor_dtype(policy):
    """Use the resolved KV policy for the allocated cache tensor dtype."""

    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[policy.dtype.value]


def build_active_tier_cli_config(args, gpu_hot_budget_bytes):
    """Return the stable, JSON-safe Active Tier command configuration."""

    return {
        "schema_version": ACTIVE_TIER_CLI_SCHEMA_VERSION,
        "gpu_hot_capacity_pages_requested": int(args.kv_gpu_hot_pages),
        "gpu_hot_capacity_bytes": int(gpu_hot_budget_bytes),
        "cpu_backing_capacity_bytes": int(args.kv_cpu_budget),
        "gpu_migration_slots_bytes": int(args.kv_gpu_migration_slots),
        "cpu_migration_slots_bytes": int(args.kv_cpu_migration_slots),
        "gpu_high_watermark_bytes": int(args.kv_gpu_high_watermark),
        "gpu_low_watermark_bytes": int(args.kv_gpu_low_watermark),
        "cpu_high_watermark_bytes": int(args.kv_cpu_high_watermark),
        "cpu_low_watermark_bytes": int(args.kv_cpu_low_watermark),
        "prefetch_timeout_ms": int(args.kv_prefetch_timeout_ms),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="The meaning of life is")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--stop-on-eos", action="store_true",
        help="Dense CUDA only. Stop after emitting any generation_config.json EOS ID.",
    )
    parser.add_argument(
        "--weight-format",
        choices=("auto",) + tuple(item.value for item in WeightFormat),
        default="auto",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default="checkpoint",
        help="Explicit LinearBackend; unavailable fused providers fail early.",
    )
    parser.add_argument("--prefill-backend", choices=BACKEND_CHOICES)
    parser.add_argument("--decode-backend", choices=BACKEND_CHOICES)
    parser.add_argument(
        "--provider", choices=("none", "cutlass"), default="none"
    )
    parser.add_argument("--provider-library")
    parser.add_argument(
        "--embedding-dtype", choices=("auto", "bf16", "fp16"), default="auto"
    )
    parser.add_argument(
        "--lm-head-dtype", choices=("auto", "bf16", "fp16"), default="auto"
    )
    parser.add_argument(
        "--norm-dtype", choices=("auto", "bf16", "fp16"), default="auto"
    )
    parser.add_argument(
        "--quant-granularity",
        choices=("auto", "per_channel", "per_group"),
        default="auto",
    )
    parser.add_argument("--group-size", type=int, choices=(32, 64, 128))
    parser.add_argument(
        "--scale-dtype", choices=("auto", "bf16", "fp16"), default="auto"
    )
    parser.add_argument(
        "--weight-store", "--host-store",
        choices=("full_pinned", "pinned_staging"),
        default="full_pinned",
    )
    parser.add_argument(
        "--granularity",
        choices=("matrix", "matrix_group", "layer"),
        default="matrix_group",
    )
    parser.add_argument(
        "--vocab-mode",
        choices=("resident", "streamed"),
        help="Deprecated shorthand that sets both vocabulary placements",
    )
    parser.add_argument(
        "--embedding-mode",
        "--embedding-placement",
        dest="embedding_mode",
        choices=("auto", "resident", "streamed"),
        default="auto",
    )
    parser.add_argument(
        "--lm-head-mode",
        "--lm-head-placement",
        dest="lm_head_mode",
        choices=("auto", "resident", "streamed"),
        default="auto",
    )
    parser.add_argument("--slots", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--vocab-chunk-mib", type=float)
    parser.add_argument(
        "--prefetch-depth", type=int, choices=tuple(range(0, 9))
    )
    parser.add_argument(
        "--kv-block-size",
        "--kv-page-size",
        dest="kv_block_size",
        type=int,
        choices=(16, 32),
        default=16,
    )
    parser.add_argument(
        "--kv-accuracy",
        choices=("exact", "quantized", "sparse"),
        default="exact",
    )
    parser.add_argument(
        "--kv-storage",
        choices=("gpu", "gpu-cpu", "gpu-cpu-nvme"),
        default="gpu",
    )
    parser.add_argument(
        "--kv-dtype",
        choices=("auto", "bf16", "fp16", "int8", "fp8", "int4"),
        default="auto",
    )
    parser.add_argument(
        "--kv-index",
        choices=("none", "quest-flat", "hierarchical-quest", "centroid-only"),
        default="none",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--kv-selection",
        choices=("dense", "rgkv"),
        default=None,
        help="Public KV page-selection policy; RGKV is Decode-only sparse selection",
    )
    parser.add_argument(
        "--kv-prefix-cache",
        choices=("off", "session", "memory", "persistent"),
        default="off",
    )
    parser.add_argument(
        "--kv-prefill-backend",
        choices=("reference_paged_exact", "gather_sdpa_prefill"),
        default="reference_paged_exact",
        help="Explicit provider for Full/Chunked Prefill when Decode provider lacks it",
    )
    gpu_hot_group = parser.add_mutually_exclusive_group()
    gpu_hot_group.add_argument(
        "--kv-gpu-hot-pages",
        type=parse_nonnegative_int,
        default=0,
        help=(
            "Bounded GPU KV hot-cache capacity in logical token-page "
            "bundles; converted to bytes from checkpoint geometry"
        ),
    )
    gpu_hot_group.add_argument(
        "--kv-gpu-hot-budget",
        type=parse_byte_size,
        default=0,
        help="Bounded GPU KV hot-cache capacity in bytes",
    )
    parser.add_argument("--kv-cpu-budget", type=parse_byte_size, default=0)
    parser.add_argument("--kv-nvme-budget", type=parse_byte_size, default=0)
    parser.add_argument(
        "--kv-gpu-migration-slots", type=parse_byte_size, default=0
    )
    parser.add_argument(
        "--kv-cpu-migration-slots", type=parse_byte_size, default=0
    )
    parser.add_argument(
        "--kv-gpu-high-watermark", type=parse_byte_size, default=0
    )
    parser.add_argument(
        "--kv-gpu-low-watermark", type=parse_byte_size, default=0
    )
    parser.add_argument(
        "--kv-cpu-high-watermark", type=parse_byte_size, default=0
    )
    parser.add_argument(
        "--kv-cpu-low-watermark", type=parse_byte_size, default=0
    )
    parser.add_argument(
        "--kv-prefetch-timeout-ms",
        type=parse_nonnegative_int,
        default=0,
        help=(
            "Active Tier prefetch timeout in milliseconds; zero uses the "
            "runtime default of 10 seconds"
        ),
    )
    parser.add_argument(
        "--kv-page-budget",
        type=int,
        default=0,
        help="RGKV hard total page budget; zero selects all pages",
    )
    parser.add_argument(
        "--kv-recent-window",
        type=int,
        default=0,
        help="RGKV mandatory recent tokens, included inside total page budget",
    )
    parser.add_argument(
        "--kv-rgkv-scorer",
        "--kv-quest-scorer",
        dest="kv_rgkv_scorer",
        choices=("cpu-reference", "gpu", "torch-tensorized"),
        default="cpu-reference",
        help=(
            "Explicit RGKV scoring provider; GPU is "
            "experimental and does not imply quality qualification"
        ),
    )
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
            "flash2_paged_bf16",
            "native_flash_sdpa_decode",
            "native_flash_sdpa_decode_2k",
            NATIVE_FLASH_SDPA_MHA_DECODE,
        ),
        default="generic_cuda",
        help="Explicit attention backend (native Flash SDPA Decode profiles are experimental)",
    )
    parser.add_argument(
        "--allow-kv-reference",
        action="store_true",
        help="Explicitly permit a diagnostic reference paged provider.",
    )
    parser.add_argument(
        "--experimental-dense-decode", action="store_true",
        help="Opt into unqualified R6.8 caller-stream Dense GPU execution; off by default",
    )
    parser.add_argument("--return-full-logits", action="store_true")
    parser.add_argument("--capture-step-topk", action="store_true",
                        help="Diagnostic per-step sampled logits; disable for performance runs")
    parser.add_argument(
        "--no-profile",
        action="store_false",
        dest="profile",
        default=True,
        help="Disable CUDA stage timing in the JSON report",
    )
    parser.add_argument("--cuda-safety-margin-mib", type=int, default=512)
    parser.add_argument(
        "--ignore-memlock-limit",
        action="store_true",
        help=(
            "Treat only RLIMIT_MEMLOCK preflight failures as warnings. "
            "Use only after confirming CUDA pinned allocation works."
        ),
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--expert-cache-mib", type=int, default=0,
                        help="OLMoE persistent GPU Expert cache; zero keeps one temporary slot")
    parser.add_argument("--pinned-budget-mib", type=int,
                        help="OLMoE host pinned memory limit in MiB")
    parser.add_argument("--host-budget-mib", type=int,
                        help="OLMoE total host weight/load limit in MiB")
    parser.add_argument("--gpu-memory-budget-mib", type=int,
                        help="OLMoE total GPU memory limit in MiB, also capped by free memory")
    parser.add_argument("--device", default="cuda:0",
                        type=lambda value: value if value == "cpu" else parse_cuda_device(value))
    parser.add_argument(
        "--gpu-resident-weight-budget",
        type=parse_byte_size,
        default=0,
    )
    parser.add_argument("--output", type=Path)
    args = resolve_kv_prefill_default(parse_with_config(parser, argv))
    if (args.kv_attention_backend == "flash2_paged_bf16"
            and args._option_sources["kv_prefill_backend"] in {"cli", "config"}):
        parser.error("flash2_paged_bf16 supplies both phases; omit --kv-prefill-backend")
    return args


def _compatibility_weight_format(weight):
    quant = weight.quantization
    if quant is None:
        return "bf16" if weight.storage_dtype == "bfloat16" else "fp16"
    return "int{}_{}_{}".format(
        quant.bits, quant.scheme, quant.granularity
    )


def _build_compatibility_requests(plan, selection, prompt_m):
    requests = []
    for phase, backend, m in (
        ("prefill", selection.prefill, int(prompt_m)),
        ("decode", selection.decode, 1),
    ):
        for weight in plan.weights.values():
            if weight.role not in {
                "attention_q",
                "attention_k",
                "attention_v",
                "attention_o",
                "mlp_gate",
                "mlp_up",
                "mlp_down",
            }:
                continue
            quant = weight.quantization
            n, k = (int(item) for item in weight.logical_shape)
            requests.append(
                (
                    phase,
                    weight.name,
                    CompatibilityRequest(
                        phase=phase,
                        backend_requested=backend,
                        weight_format=_compatibility_weight_format(weight),
                        activation_dtype=(
                            "bf16"
                            if weight.compute_dtype == "bfloat16"
                            else "fp16"
                        ),
                        scale_dtype=(
                            None
                            if quant is None
                            else (
                                "bf16"
                                if quant.scale_dtype == "bfloat16"
                                else "fp16"
                            )
                        ),
                        group_size=None if quant is None else quant.group_size,
                        m=m,
                        n=n,
                        k=k,
                        physical_layout="row_major",
                        workspace_limit_bytes=0,
                    ),
                )
            )
    return tuple(requests)


def checkpoint_eos_ids(checkpoint, vocab_size):
    path = checkpoint / "generation_config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"--stop-on-eos cannot read {path}: {error}") from error
    value = config.get("eos_token_id") if isinstance(config, dict) else None
    ids = value if isinstance(value, list) else [value]
    if not ids or any(type(t) is not int or not 0 <= t < vocab_size for t in ids):
        raise SystemExit(f"--stop-on-eos requires valid eos_token_id in {path}")
    return tuple(dict.fromkeys(ids))


def resolve_host_storage(policy, sources, arena_bytes, limit, *, respect_limit=True, embedding_bytes=0):
    """Select a feasible staging strategy before binding resources.

    The full arena is a lower bound on full_pinned. This decision does not
    admit the candidate: the complete planner checks the selected plan.
    Explicit store and chunk choices remain binding.
    """
    if (not respect_limit or sources.get("weight_store") != "default"
            or policy.cpu_weight_mode != "full_pinned" or limit is None or arena_bytes + embedding_bytes <= limit):
        return policy, None
    # Use the same conservative tile ceiling as single-device serving.
    chunk = policy.vocab_chunk_bytes
    if sources.get("vocab_chunk_mib") == "default":
        chunk = min(chunk, 4 * 1024 ** 2)
    selected = replace(policy, cpu_weight_mode="pinned_staging", vocab_chunk_bytes=chunk)
    return selected, dict(reason="full pinned weights and embedding staging exceed RLIMIT_MEMLOCK",
                          arena_bytes=arena_bytes, embedding_bytes=embedding_bytes, memlock_limit_bytes=limit,
                          requested=policy.cpu_weight_mode, selected=selected.cpu_weight_mode,
                          vocab_chunk_bytes=chunk)


def dense_stop_reason(session):
    # close() clears the current generation turn, including finish_reason.
    if session.finish_reason == "eos_token":
        return "eos"
    if session.finish_reason is None and len(session.generated_tokens) == session.generation_config.max_new_tokens:
        return "length"
    raise RuntimeError("unexpected dense generation termination")


def remaining_decode_steps(session, max_new_tokens):
    """The first token has already been sampled from prefill."""
    for step in range(1, max_new_tokens):
        if session.finish_reason is not None:
            break
        yield step


def main():
    args = parse_args()
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")
    if args.vocab_chunk_mib is not None and args.vocab_chunk_mib <= 0:
        raise SystemExit("--vocab-chunk-mib must be positive")
    config = load_local_model_config(args.checkpoint)
    from layer_streaming.backend_plan import resolve_backend_plan
    decision = resolve_backend_plan(config, "run", device=args.device, prefill=args.kv_prefill_backend,
                            decode=args.kv_attention_backend, width=1,
                            aligned=args.kv_attention_backend == "flash2_paged_bf16")
    try:
        decision.require()
        supplied = {} if args._option_sources["top_k"] == "default" else {"top_k": args.top_k}
        args.top_k = SamplingConfig.resolve_top_k(None, vocab_size=config.vocab_size, **supplied)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    def reject_unconnected(allowed, label):
        ignored = sorted(name for name, source in args._option_sources.items()
                         if source in {"cli", "config"} and name not in allowed)
        if ignored:
            raise SystemExit("{} does not support explicit option(s): {}".format(
                label, ", ".join(ignored)))

    if args.expert_cache_mib != 0 and (args.device == "cpu"
                                       or decision.spec.family.execution_style != "expert_stream"):
        raise SystemExit("--expert-cache-mib applies only to OLMoE CUDA streaming")
    if decision.route == "cpu_reference":
        reject_unconnected({"checkpoint", "prompt", "max_new_tokens", "top_k",
                            "device", "output"}, "CPU reference")
        run_cpu_reference = decision.factory()

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        result = run_cpu_reference(
            args.checkpoint, config, tokenizer, args.prompt,
            max_new_tokens=args.max_new_tokens, top_k=args.top_k,
        )
        rendered = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return
    if decision.spec.family.execution_style == "expert_stream":
        reject_unconnected({"checkpoint", "prompt", "max_new_tokens", "top_k",
                            "device", "output", "granularity", "weight_store",
                            "slots", "prefetch_depth", "vocab_mode",
                            "embedding_mode", "lm_head_mode", "weight_format",
                            "vocab_chunk_mib", "expert_cache_mib",
                            "cuda_safety_margin_mib", "pinned_budget_mib",
                            "host_budget_mib", "gpu_memory_budget_mib",
                            "capture_step_topk", "kv_attention_backend",
                            "kv_prefill_backend"}, "OLMoE streaming")
        from layer_streaming.kv.errors import KVUnsupportedError
        from layer_streaming.moe.olmoe_engine import (
            olmoe_native_attention_plan,
        )

        explicit_kv = {
            name: getattr(args, name)
            for name in ("kv_attention_backend", "kv_prefill_backend")
            if args._option_sources.get(name) in {"cli", "config"}
        }
        if len(explicit_kv) == 1:
            raise SystemExit(
                "OLMoE streaming does not support explicit option(s): {} without the paired selector"
                .format(next(iter(explicit_kv)))
            )
        if not explicit_kv and not torch.cuda.is_available():
            raise SystemExit("OLMoE CUDA streaming requires an available GPU")
        if (args.expert_cache_mib < 0 or any(
                item is not None and item < 1 for item in
                (args.pinned_budget_mib, args.host_budget_mib,
                 args.gpu_memory_budget_mib))):
            raise SystemExit("OLMoE cache or memory budgets are invalid")
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        encoded = tokenizer(args.prompt, return_tensors="pt")
        if encoded.input_ids.numel() < 1:
            raise SystemExit("tokenizer produced an empty prompt")
        context = int(encoded.input_ids.shape[1]) + args.max_new_tokens
        policy = decision.policy(
            config, granularity=args.granularity, weight_store=args.weight_store,
            slots=args.slots, prefetch_depth=args.prefetch_depth,
            vocab_mode=args.vocab_mode, embedding_mode=args.embedding_mode,
            lm_head_mode=args.lm_head_mode, weight_format=args.weight_format,
            vocab_chunk_bytes=int((4 if args.vocab_chunk_mib is None
                                   else args.vocab_chunk_mib) * 1024 ** 2),
        )
        try:
            olmoe_native_attention_plan(
                config, policy, context,
                explicit_kv.get("kv_attention_backend"), explicit_kv.get("kv_prefill_backend"),
            )
        except KVUnsupportedError as error:
            raise SystemExit("KV policy rejected before allocation: {}".format(error)) from error
        if explicit_kv and not torch.cuda.is_available():
            raise SystemExit("OLMoE CUDA streaming requires an available GPU")
        require_visible_cuda((args.device,))
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        free_bytes, _ = torch.cuda.mem_get_info(device)
        timing = GenerationTiming(resource_config(
            args.checkpoint, config, policy, device,
            expert_cache_bytes=args.expert_cache_mib * 1024 ** 2,
            pinned_budget_bytes=(args.pinned_budget_mib or 512) * 1024 ** 2,
            gpu_budget_bytes=(free_bytes if args.gpu_memory_budget_mib is None
                              else min(free_bytes, args.gpu_memory_budget_mib * 1024 ** 2)),
            max_context_tokens=context, topology={"pp": 1, "ep": 1, "tp": 1}),
            synchronize=lambda: torch.cuda.synchronize(device))
        with decision.factory()(
            args.checkpoint, config, policy, device,
            max_batch_tokens=int(encoded.input_ids.numel()),
            max_context_tokens=context, top_k=args.top_k,
            expert_cache_bytes=args.expert_cache_mib * 1024 ** 2,
            gpu_budget_bytes=(free_bytes if args.gpu_memory_budget_mib is None
                              else min(free_bytes, args.gpu_memory_budget_mib * 1024 ** 2)),
            pinned_budget_bytes=(args.pinned_budget_mib or 512) * 1024 ** 2,
            host_budget_bytes=(None if args.host_budget_mib is None else
                               args.host_budget_mib * 1024 ** 2),
            safety_margin_bytes=args.cuda_safety_margin_mib * 1024 ** 2,
            **explicit_kv,
        ) as engine:
            timing.ready()
            request_timing = timing.request()
            session = GenerationSession(
                engine.executor, engine,
                SamplingConfig(top_k=args.top_k, max_new_tokens=args.max_new_tokens),
                eos_token_ids=(), input_device=device,
            )
            generated = []
            step_topk = []
            try:
                session.prefill(encoded.input_ids.to(device))
                for _ in range(args.max_new_tokens):
                    generated.append(session.decode_one())
                    if args.capture_step_topk:
                        step_topk.append(sampled_step_topk(session))
                    if len(generated) == 1:
                        request_timing.first_token()
                    else:
                        request_timing.next_token()
                generated_ids = torch.cat(generated, dim=-1).cpu()[0].tolist()
            finally:
                session.close()
            c6_request = request_timing.end(len(generated_ids))
            result = {
                "backend": "olmoe_cuda_streaming_unqualified",
                "checkpoint": str(args.checkpoint.resolve()),
                "input_ids": encoded.input_ids[0].tolist(),
                "prompt": args.prompt,
                "generated_token_ids": generated_ids,
                "generated_text": tokenizer.decode(generated_ids,
                                                   skip_special_tokens=True),
                "memory_budget": engine.budget.as_dict(),
                "expert_transfer": engine.expert_transfer.profile_stats(),
                "timings": {"c6": {"initialization": timing.initialization(),
                                    "request": c6_request}},
            }
            if explicit_kv:
                result["pipeline"] = {"kv": engine.executor.kv_cache.profile_stats()}
            if args.capture_step_topk:
                result["diagnostic_step_topk"] = step_topk
        rendered = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return
    if args.kv_attention_backend == NATIVE_FLASH_SDPA_MHA_DECODE:
        raise SystemExit("native Flash MHA CLI profile currently applies only to OLMoE")
    if any(getattr(args, name) is not None for name in
           ("pinned_budget_mib", "host_budget_mib", "gpu_memory_budget_mib")):
        raise SystemExit("OLMoE memory budget options apply only to OLMoE CUDA streaming")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    require_visible_cuda((args.device,))
    if args.provider == "cutlass":
        from layer_streaming.providers.cutlass import (
            load_cutlass_w8a16_provider,
        )

        load_cutlass_w8a16_provider(args.provider_library)

    try:
        require_dense_executor(config)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint,
        local_files_only=True,
    )
    eos_ids = (
        checkpoint_eos_ids(args.checkpoint, config.vocab_size)
        if args.stop_on_eos else ()
    )
    inferred = ExecutionPolicy.from_config(config)
    weight_format = (
        inferred.weight_format
        if args.weight_format == "auto"
        else WeightFormat(args.weight_format)
    )
    checkpoint_backend = {
        WeightFormat.BF16: "bf16_linear",
        WeightFormat.FP16: "fp16_linear",
    }.get(weight_format, weight_format.value)
    phase_selection = None
    if args.prefill_backend is not None or args.decode_backend is not None:
        prefill_backend = args.prefill_backend or args.backend
        decode_backend = args.decode_backend or args.backend
        prefill_backend = (
            checkpoint_backend
            if prefill_backend == "checkpoint"
            else prefill_backend
        )
        decode_backend = (
            checkpoint_backend
            if decode_backend == "checkpoint"
            else decode_backend
        )
        phase_selection = BackendSelection(
            prefill=prefill_backend,
            decode=decode_backend,
        )
        plan_backend = next(
            (
                name
                for name in (prefill_backend, decode_backend)
                if "fallback" in name
            ),
            prefill_backend,
        )
    else:
        plan_backend = None if args.backend == "checkpoint" else args.backend
        if plan_backend is not None:
            phase_selection = BackendSelection(
                prefill=plan_backend,
                decode=plan_backend,
            )
    policy = decision.policy(
        config,
        granularity=args.granularity,
        weight_store=args.weight_store,
        slots=args.slots,
        prefetch_depth=args.prefetch_depth,
        vocab_mode=args.vocab_mode,
        embedding_mode=args.embedding_mode,
        lm_head_mode=args.lm_head_mode,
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
        linear_backend=plan_backend,
    )
    adapter = adapter_for_config(config)
    geometry = adapter.build_geometry(config)
    encoded = tokenizer(
        args.prompt,
        return_tensors="pt",
        add_special_tokens=True,
    )
    from layer_streaming.memory import collect_system_capacity, embedding_staging_bytes
    plan = adapter.build_execution_plan(config, policy)
    policy, reason = resolve_host_storage(
        policy, args._option_sources, plan.host_arena_bytes, collect_system_capacity().memlock_limit_bytes,
        respect_limit=not args.ignore_memlock_limit,
        embedding_bytes=embedding_staging_bytes(plan, geometry, max(1, int(encoded.input_ids.numel()))),
    )
    if reason:
        plan = adapter.build_execution_plan(config, policy)
    effective_policy = effective_policy_report(policy, args._option_sources)
    if reason:
        effective_policy["host_storage_decision"] = reason
    print("Effective execution policy: " + json.dumps(effective_policy, sort_keys=True), file=sys.stderr)
    compute_dtype = next(
        spec.compute_dtype
        for spec in plan.weights.values()
        if spec.role == "attention_q"
    )
    kv_dtype_name = (
        ("bf16" if compute_dtype == "bfloat16" else "fp16")
        if args.kv_dtype == "auto"
        else args.kv_dtype
    )
    gpu_hot_budget_bytes = resolve_gpu_hot_budget_bytes(
        args, geometry, kv_dtype_name
    )
    active_tier_cli_config = build_active_tier_cli_config(
        args, gpu_hot_budget_bytes
    )
    kv_reuse = {
        "off": "request_only",
        "session": "session",
        "memory": "prefix_memory",
        "persistent": "prefix_persistent",
    }[args.kv_prefix_cache]
    selection_name = args.kv_selection
    if selection_name is None:
        selection_name = args.kv_index
        if selection_name != "none":
            print(
                "DEPRECATED: --kv-index/quest-flat maps to --kv-selection rgkv",
                file=sys.stderr,
            )
    elif args.kv_index != "none":
        raise SystemExit(
            "KV policy rejected before allocation: do not combine "
            "--kv-selection with deprecated --kv-index"
        )
    scorer_name = args.kv_rgkv_scorer.replace("-", "_")
    if scorer_name == "gpu":
        scorer_name = "torch_tensorized"
    try:
        kv_policy = KVPolicy(
            accuracy=args.kv_accuracy,
            storage=args.kv_storage.replace("-", "_"),
            dtype=kv_dtype_name,
            selection=selection_name.replace("-", "_"),
            reuse=kv_reuse,
            attention_backend=args.kv_attention_backend,
            experimental_dense_decode=args.experimental_dense_decode,
            page_size=args.kv_block_size,
            gpu_hot_budget_bytes=gpu_hot_budget_bytes,
            cpu_budget_bytes=args.kv_cpu_budget,
            nvme_budget_bytes=args.kv_nvme_budget,
            gpu_migration_slots_bytes=args.kv_gpu_migration_slots,
            cpu_migration_slots_bytes=args.kv_cpu_migration_slots,
            gpu_high_watermark_bytes=args.kv_gpu_high_watermark,
            gpu_low_watermark_bytes=args.kv_gpu_low_watermark,
            cpu_high_watermark_bytes=args.kv_cpu_high_watermark,
            cpu_low_watermark_bytes=args.kv_cpu_low_watermark,
            page_budget=args.kv_page_budget,
            recent_window=args.kv_recent_window,
            rgkv_scorer=scorer_name,
        )
        kv_policy.require_executable_supported()
        if (
            (kv_policy.attention_backend in {"reference_paged_exact", "legacy_gather_sdpa_reference"}
             or (kv_policy.attention_backend == "generic_cuda"
                 and args.kv_prefill_backend == "reference_paged_exact"))
            and not args.allow_kv_reference
        ):
            raise ValueError(
                "reference KV backend requires --allow-kv-reference"
            )
    except (ValueError, NotImplementedError) as error:
        raise SystemExit("KV policy rejected before allocation: {}".format(error))
    print(
        "Expanded KV policy: {}".format(
            json.dumps(kv_policy.as_rgkv_dict(), sort_keys=True)
        ),
        file=sys.stderr,
    )
    print(
        "Expanded Active Tier CLI config: {}".format(
            json.dumps(active_tier_cli_config, sort_keys=True)
        ),
        file=sys.stderr,
    )
    transformer_placement = build_static_transformer_placement(
        plan, args.gpu_resident_weight_budget
    )
    planned_backends = {
        tensor.backend
        for unit in plan.units
        for tensor in unit.tensors
        if tensor.backend
    }
    if plan_backend is not None and planned_backends != {plan_backend}:
        raise SystemExit(
            "requested backend {}, execution plan uses {}".format(
                plan_backend, sorted(planned_backends)
            )
        )
    validation = adapter.validate_checkpoint(
        args.checkpoint, config, policy
    ).raise_for_error()
    cache_length = int(encoded.input_ids.shape[1]) + args.max_new_tokens
    if cache_length > geometry.max_position_embeddings:
        raise SystemExit(
            "prompt plus output exceeds model context limit {}".format(
                geometry.max_position_embeddings
            )
        )
    device = torch.device(args.device)
    native_decode_workspace = 0
    if kv_policy.attention_backend in {
        "native_flash_sdpa_decode", "native_flash_sdpa_decode_2k",
    }:
        from layer_streaming.attention.paged.native_flash_sdpa import (
            NATIVE_FLASH_SDPA_PROFILES, validate_native_flash_profile,
        )
        profile = NATIVE_FLASH_SDPA_PROFILES[kv_policy.attention_backend]()
        from layer_streaming.kv.errors import KVUnsupportedError
        try:
            profile.validate_request_length(cache_length)
            if (policy.weight_format != WeightFormat.BF16
                    or policy.embedding_dtype != "bfloat16" or policy.norm_dtype != "bfloat16"):
                raise KVUnsupportedError("native Flash SDPA decode requires BF16 execution")
            validate_native_flash_profile(
                kv_policy, args.kv_prefill_backend, device,
                (geometry.num_attention_heads, geometry.num_key_value_heads, geometry.head_dim),
                args.allow_kv_reference,
            )
        except KVUnsupportedError as error:
            raise SystemExit("KV policy rejected before allocation: {}".format(error))
        native_decode_workspace = profile.workspace_bytes
    torch.cuda.set_device(device)
    compatibility_report = None
    if phase_selection is not None:
        hardware, runtime_features = HardwareDetector().detect(
            device, refresh=True
        )
        compatibility_registry = default_provider_registry()
        compatibility_resolver = CompatibilityResolver(
            compatibility_registry
        )
        compatibility_requests = _build_compatibility_requests(
            plan, phase_selection, int(encoded.input_ids.numel())
        )
        compatibility_decisions = tuple(
            compatibility_resolver.resolve(
                hardware, runtime_features, request
            )
            for _, _, request in compatibility_requests
        )
        compatibility_report = build_compatibility_report(
            hardware,
            runtime_features,
            compatibility_registry,
            decisions=compatibility_decisions,
            selected_backend="prefill={},decode={}".format(
                phase_selection.prefill, phase_selection.decode
            ),
        )
        unsupported = tuple(
            (phase, name, decision)
            for (phase, name, _), decision in zip(
                compatibility_requests, compatibility_decisions
            )
            if not decision.supported
        )
        if unsupported:
            phase, name, decision = unsupported[0]
            raise SystemExit(
                "hardware compatibility rejected {} {}: {}".format(
                    phase, name, "; ".join(decision.reasons)
                )
            )
    if phase_selection is not None:
        decision = decision.with_linear(
            plan, phase_selection, device=device,
            prefill_m_values=(int(encoded.input_ids.numel()),), decode_m_values=(1,),
        )
    backend_phase_plan = (decision.linear_for(plan, device=device)
                          if phase_selection is not None else None)
    aligned = args.kv_attention_backend == "flash2_paged_bf16"
    if aligned:
        from layer_streaming.aligned_bf16 import check_plan
        from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16
        if (not args.allow_kv_reference or args.kv_selection not in {"none", "dense"}
                or args.kv_storage != "gpu" or kv_dtype_name != "bf16"
                or args.experimental_dense_decode or cache_length > 16384):
            raise SystemExit("Flash2 alignment requires explicit reference permission, dense GPU BF16 and at most 16384 tokens")
        check_plan(plan, None, config, page_size=args.kv_block_size,
                   requestwise_linear=True, max_batch_tokens=int(encoded.input_ids.shape[1]))
    from layer_streaming.memory import dense_decode_workspace
    sdpa_bytes = dense_decode_workspace(geometry, kv_policy, args.kv_prefill_backend, cache_length)
    if sdpa_bytes:
        effective_policy["decode_schedule"] = dict(
            operation="requestwise SDPA", workspace_bytes=sdpa_bytes, reason="exact dense BF16")
        print("Decode schedule: " + json.dumps(effective_policy["decode_schedule"]), file=sys.stderr)
    preflight = MemoryPlanner(
        plan,
        geometry,
        policy=policy,
        max_context=cache_length,
        max_prefill_tokens=int(encoded.input_ids.shape[1]),
        kv_block_size=args.kv_block_size,
        embedding_staging_rows=max(1, int(encoded.input_ids.numel())),
        return_full_logits=args.return_full_logits,
        temporary_workspace_bytes=max(native_decode_workspace, sdpa_bytes),
        cuda_safety_margin_bytes=args.cuda_safety_margin_mib * 1024 ** 2,
        transformer_placement=transformer_placement,
        kv_policy=kv_policy,
        kv_prefill_backend=(Flash2PagedBF16.name if aligned else args.kv_prefill_backend),
        kv_prefill_provider=Flash2PagedBF16() if aligned else None,
    ).preflight(device=device, raise_on_error=False)
    if args.ignore_memlock_limit:
        memlock_errors = tuple(
            item for item in preflight.errors if "RLIMIT_MEMLOCK" in item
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
                    "explicitly ignored after user confirmation: " + item
                    for item in memlock_errors
                ),
            )
    preflight.raise_for_error()
    print(preflight.format_text(), file=sys.stderr)

    timing = GenerationTiming(resource_config(
        args.checkpoint, config, policy, device,
        pinned_budget_bytes=getattr(args, "pinned_budget_mib", None),
        gpu_budget_bytes=args.gpu_resident_weight_budget,
        kv_policy=kv_policy.as_rgkv_dict(), kv_block_size=args.kv_block_size,
        topology={"pp": 1, "ep": 1, "tp": 1}),
        synchronize=lambda: torch.cuda.synchronize(device))
    with ExitStack() as resources:
        opened = open_dense_streaming_resources(
            resources, plan, args.checkpoint, device,
            weight_store=policy.cpu_weight_mode, slots=args.slots,
            prefetch_depth=policy.prefetch_depth,
            embedding_staging_rows=max(1, int(encoded.input_ids.numel())),
            transformer_placement=transformer_placement,
            profile=args.profile, backend_phase_plan=backend_phase_plan,
        )
        store, resident, runtime, vocab_runtime = (
            opened.store, opened.resident, opened.runtime, opened.vocab_runtime,
        )
        arena_allocation_seconds = opened.timings_seconds["arena_allocation"]
        load_seconds = opened.timings_seconds["checkpoint_fill"]
        resident_load_seconds = opened.timings_seconds["resident_load"]
        executor_started = time.perf_counter()
        executor_type = decision.factory()
        executor = resources.enter_context(executor_type(
            config,
            resident,
            vocab_runtime=vocab_runtime,
            top_k=args.top_k,
            return_full_logits=args.return_full_logits,
            max_cache_length=cache_length,
            kv_block_size=args.kv_block_size,
            kv_dtype=kv_tensor_dtype(kv_policy),
            kv_policy=kv_policy,
            dense_decode_bytes=sdpa_bytes,
            allow_kv_reference=args.allow_kv_reference,
            kv_prefill_backend=(Flash2PagedBF16.name if aligned else args.kv_prefill_backend),
            requestwise_linear=aligned,
            kv_prefetch_timeout_ms=args.kv_prefetch_timeout_ms,
        ))
        if aligned and args.profile:
            runtime.register_grouped_linear_events(
                executor._matrix_key(u.layer_index, u.operation)
                for u in plan.units if u.operation in ("qkv", "gate_up"))
        input_ids = encoded.input_ids.to(device)
        torch.cuda.synchronize(device)
        runtime_ready_seconds = (
            opened.timings_seconds["runtime_components_ready"]
            + time.perf_counter() - executor_started
        )
        timing.ready()
        generated = []
        step_topk = []
        token_latencies = []
        runtime_profiles = []
        vocab_profiles = []
        finish_profiles = []
        pending_finish_profile = None
        current_phase = "prefill"

        def finish_profiled(state, phase):
            nonlocal pending_finish_profile
            wall_started = time.perf_counter()
            start_event = None
            end_event = None
            if args.profile:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record(torch.cuda.current_stream(device))
            state = executor.finish(state)
            if end_event is not None:
                end_event.record(torch.cuda.current_stream(device))
            pending_finish_profile = {
                "phase": str(phase),
                "finish_host_enqueue_ms": (
                    time.perf_counter() - wall_started
                ) * 1000.0,
                "start_event": start_event,
                "end_event": end_event,
            }
            return state

        def capture_profiles(phase):
            nonlocal pending_finish_profile
            runtime_profile = dict(runtime.last_profile or {})
            runtime_profile["inference_phase"] = str(phase)
            runtime_profiles.append(runtime_profile)
            if vocab_runtime is not None:
                vocab_profile = vocab_runtime.profile_stats()
                vocab_profile["inference_phase"] = str(phase)
                vocab_profiles.append(vocab_profile)
            if pending_finish_profile is not None:
                item = dict(pending_finish_profile)
                start_event = item.pop("start_event")
                end_event = item.pop("end_event")
                if start_event is not None:
                    item["finish_cuda_ms"] = start_event.elapsed_time(end_event)
                finish_profiles.append(item)
                pending_finish_profile = None

        request_timing = timing.request()
        generation_started = request_timing.start_at
        session = GenerationSession(
            executor,
            runtime,
            SamplingConfig(top_k=args.top_k, max_new_tokens=args.max_new_tokens),
            eos_token_ids=eos_ids,
            input_device=device,
            finish_step=lambda state: finish_profiled(state, current_phase),
        )

        def confirm_completed_attention_calls():
            executor.kv_cache.runtime.confirm_attention_execution()

        with torch.inference_mode():
            prefill_started = time.perf_counter()
            session.prefill(input_ids)
            torch.cuda.synchronize(device)
            confirm_completed_attention_calls()
            time_to_first_token_ms = (
                time.perf_counter() - prefill_started
            ) * 1000.0
            capture_profiles("prefill")
            next_token = session.decode_one()
            if args.capture_step_topk:
                step_topk.append(sampled_step_topk(session))
            torch.cuda.synchronize(device)
            confirm_completed_attention_calls()
            request_timing.first_token()
            first_token_seconds = time.perf_counter() - prefill_started
            generated.append(next_token)

            for _ in remaining_decode_steps(session, args.max_new_tokens):
                started = time.perf_counter()
                current_phase = "decode"
                next_token = session.decode_one()
                if args.capture_step_topk:
                    step_topk.append(sampled_step_topk(session))
                torch.cuda.synchronize(device)
                confirm_completed_attention_calls()
                request_timing.next_token()
                token_latencies.append(
                    (time.perf_counter() - started) * 1000.0
                )
                capture_profiles("decode")
                generated.append(next_token)
        c6_request = request_timing.end(len(generated))
        generation_wall_seconds = time.perf_counter() - generation_started

        generated_ids = torch.cat(generated, dim=-1).cpu()
        text_output = tokenizer.decode(
            generated_ids[0], skip_special_tokens=True
        )
        stop_reason = dense_stop_reason(session)
        session.close()
        kv_profile = executor.kv_cache.profile_stats()
        post_close_resources = {
            "scope": "post_session_close_pre_executor_close",
            "kv_pool_allocated_pages": kv_profile["kv_pool_allocated_pages"],
            "active_requests": kv_profile["active_requests"],
            "gpu_kv_used_pages": kv_profile["gpu_kv_used_pages"],
            "cpu_kv_used_bytes": kv_profile["cpu_kv_used_bytes"],
            "pending_tier_operations": kv_profile.get("pending_tier_operations"),
            "total_pin_count": kv_profile["total_pin_count"],
            "active_hot_cache_execution_guards": kv_profile.get(
                "active_hot_cache_execution_guards"
            ),
            "pending_append_fences": kv_profile["pending_append_fences"],
            "pending_attention_fences": kv_profile["pending_attention_fences"],
            "cuda_allocator_reserved_bytes": torch.cuda.memory_reserved(device),
        }
        vocab_pinned_bytes = (
                vocab_runtime.extra_pinned_cpu_bytes
                if vocab_runtime is not None
                else 0
        )
        report = build_inference_report(
            plan=plan,
            geometry=geometry,
            policy=policy,
            checkpoint=args.checkpoint,
            validation=validation,
            preflight=preflight,
            checkpoint_load_seconds=load_seconds,
            startup_breakdown_seconds={
                "arena_allocation": arena_allocation_seconds,
                "checkpoint_fill": load_seconds,
                "resident_load": resident_load_seconds,
                "runtime_ready": runtime_ready_seconds,
                "first_token": first_token_seconds,
            },
            prompt_tokens=int(input_ids.numel()),
            generated_tokens=len(generated),
            generation_wall_seconds=generation_wall_seconds,
            time_to_first_token_ms=time_to_first_token_ms,
            decode_token_latencies_ms=token_latencies,
            runtime_profiles=runtime_profiles,
            vocab_profiles=vocab_profiles,
            gpu_peak_memory_bytes=torch.cuda.max_memory_allocated(device),
            cpu_resident_bytes=plan.host_arena_bytes,
            pinned_bytes=store.pinned_bytes + vocab_pinned_bytes,
            kv_cache_bytes=executor.kv_cache.nbytes,
            kv_profiles=[kv_profile],
            finish_profiles=finish_profiles,
            device=device,
        )
        result = report.as_dict()
        if aligned:
            result["numerics"] = {"mode": "aligned_bf16", "torch": str(torch.__version__),
                                  "operators": "vllm 0.10.1", "status": "experimental"}
        result["pipeline"]["kv"]["post_session_close_resources"] = (
            post_close_resources
        )
        if args.capture_step_topk:
            result["diagnostic_step_topk"] = step_topk
        result["timings"]["c6"] = {
            "initialization": timing.initialization(), "request": c6_request,
            "legacy_time_to_first_token_ms_scope": "prefill_return_only",
        }
        result["runtime_config"]["effective_policy"] = effective_policy
        result["runtime_config"]["kv_active_tier"] = (
            active_tier_cli_config
        )
        if compatibility_report is not None:
            result["hardware"]["compatibility"] = (
                compatibility_report.as_dict()
            )
        result["transformer_placement"] = transformer_placement.as_dict()
        result["generation"] = {
            "prompt": args.prompt,
            "input_ids": encoded.input_ids[0].tolist(),
            "generated_text": text_output,
            "generated_token_ids": generated_ids[0].tolist(),
            "eos_token_ids": list(eos_ids),
            "stop_reason": stop_reason,
            "top_k": args.top_k,
            "return_full_logits": args.return_full_logits,
        }
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
