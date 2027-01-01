"""Single-CUDA, B=1 Qwen3 gateway over the ordinary dense model/runtime path."""

from contextlib import ExitStack
from typing import NamedTuple
import json
import os

import torch
from transformers import AutoTokenizer

from layer_streaming import (
    ContinuousBatchScheduler,
    ExecutionPolicy,
    MemoryPlanner,
    PlacementMode,
    adapter_for_config,
)
from layer_streaming.attention.paged.native_flash_sdpa import (
    GEOMETRY,
    NATIVE_FLASH_SDPA_DECODE,
    NATIVE_FLASH_SDPA_DECODE_2K,
    NATIVE_FLASH_SDPA_PROFILES,
    NativeFlashSDPADecodeBackend,
    validate_native_flash_profile,
)
from layer_streaming.chat import collect_stop_token_ids
from layer_streaming.engine import open_dense_streaming_resources
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.model_config import load_local_model_config
from layer_streaming.service import StreamingBatchService, make_http_server
from layer_streaming.specs import normalize_dtype
from layer_streaming.timing import GenerationTiming, resource_config

MIB = 1024 ** 2
PREFILL = "gather_sdpa_prefill"
CAPACITY = NativeFlashSDPADecodeBackend.max_request_length
MAX_PREFILL = NativeFlashSDPADecodeBackend.max_visible_length
PAGE_SIZE = 16
PAGE_COUNT = (CAPACITY + PAGE_SIZE - 1) // PAGE_SIZE
MAX_QUEUE = 32


class SingleRequestWorkRuntime:
    """Expose the service's admitted work envelope to the existing scheduler."""

    max_work_item_requests = 1
    def __init__(self, runtime, max_work_item_tokens=MAX_PREFILL):
        self.runtime = runtime
        self.device = runtime.device
        self.max_work_item_tokens = max_work_item_tokens

    def run(self, executor, state):
        return self.runtime.run(executor, state)


class GenericServiceLimits(NamedTuple):
    """Single-request bounds derived from the actual pool, never a Native Flash profile."""
    max_request_length: int
    max_visible_length: int
    name: str = "generic_cuda"
    workspace_bytes: int = 0  # requestwise SDPA is budgeted separately

    @property
    def projection_workspace_bytes(self):
        # submit() reserves the whole prompt plus at least one output.
        # The singleton scheduler has no other owner competing for this chunk.
        if self.max_visible_length >= self.max_request_length - 1:
            return 0
        from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
        return WORKSPACE_PER_STREAM


def validate_qwen_service_args(args, parser):
    if args.mode != "single" or args.device != "cuda":
        parser.error("Qwen3 serve requires --mode single --device cuda")
    if args.devices or args.layer_counts or "WORLD_SIZE" in os.environ:
        parser.error("Qwen3 single CUDA serve requires a plain process with no PP device or layer lists")
    if args.host != "127.0.0.1":
        parser.error("Qwen3 single CUDA serve initially requires IPv4 loopback --host 127.0.0.1")
    if (args.aligned_bf16 or args.resident_lm_head or args.requestwise_numerics
            or args.expert_cache_mib != 0 or args.gpu_memory_budget_mib is not None
            or args.chat_template_date is not None):
        parser.error("Llama alignment, chat template date and MoE budget options do not apply to Qwen3 single CUDA serve")
    if any(type(value) is not int or value < 1 for value in (
            args.max_active, args.max_batch_size, args.max_queued,
            args.page_size, args.page_count, args.prefill_chunk_tokens)):
        parser.error("Qwen3 service scheduling limits must be positive integers")
    if (args.max_active, args.max_batch_size) != (1, 1) or not 1 <= args.max_queued <= MAX_QUEUE:
        parser.error("Qwen3 serve requires --max-active 1 --max-batch-size 1 and a queue of 1..32")
    if args.kv_attention_backend == "generic_cuda":
        if args.kv_prefill_backend != PREFILL or args.page_size != PAGE_SIZE:
            parser.error("generic_cuda serve requires gather_sdpa_prefill and 16-token pages")
        capacity = args.page_count * args.page_size
        if not 1 <= args.prefill_chunk_tokens <= capacity:
            parser.error("generic_cuda prefill must fit the configured page pool")
        return GenericServiceLimits(capacity, args.prefill_chunk_tokens)
    profile = NATIVE_FLASH_SDPA_PROFILES.get(args.kv_attention_backend)
    if args.kv_attention_backend not in (NATIVE_FLASH_SDPA_DECODE, NATIVE_FLASH_SDPA_DECODE_2K) or (
        profile is None or args.kv_prefill_backend != PREFILL
    ):
        parser.error("Qwen3 serve requires explicit Native Flash Decode and gather_sdpa_prefill")
    page_count = (profile.max_request_length + PAGE_SIZE - 1) // PAGE_SIZE
    if (args.page_size, args.page_count, args.prefill_chunk_tokens) != (
        PAGE_SIZE, page_count, profile.max_visible_length,
    ):
        parser.error("Qwen3 serve requires --page-size {} --page-count {} "
                     "--prefill-chunk-tokens {} for {}".format(
                         PAGE_SIZE, page_count, profile.max_visible_length, profile.name,
                     ))
    return profile


def serve_qwen3(args, parser, *, safety_margin_mib, on_listening=None):
    profile = validate_qwen_service_args(args, parser)
    generic = isinstance(profile, GenericServiceLimits)
    capacity = profile.max_request_length
    max_prefill = profile.max_visible_length
    page_count = args.page_count
    config = load_local_model_config(args.checkpoint)
    from layer_streaming.backend_plan import resolve_backend_plan
    decision = resolve_backend_plan(config, "serve", prefill=PREFILL, decode=profile.name, width=1).require()
    adapter = decision.spec.adapter()
    try:
        geometry = adapter.build_geometry(config)
        if (decision.route != "qwen3" or normalize_dtype(config.torch_dtype) != "bfloat16"
                or geometry.max_position_embeddings < capacity or args.top_k > geometry.vocab_size):
            raise ValueError("Qwen3 serve requires BF16 and a compatible context and vocabulary")
        if generic:
            from layer_streaming.providers.generic_cuda.paged_attention import GenericCUDAPagedAttentionBackend
            if geometry.head_dim not in GenericCUDAPagedAttentionBackend.supported_head_dims:
                raise ValueError("head width unsupported by generic_cuda")
        elif (geometry.tie_word_embeddings or geometry.hidden_size != 4096
              or (geometry.num_attention_heads, geometry.num_key_value_heads, geometry.head_dim) != GEOMETRY):
            raise ValueError("Qwen3 serve requires the admitted untied BF16 32/8/128 geometry and vocabulary")
        policy = ExecutionPolicy(
            slot_count=args.slots, prefetch_depth=args.prefetch_depth,
            vocab_chunk_bytes=args.vocab_chunk_mib * MIB,
            embedding_mode=PlacementMode.STREAMED, lm_head_mode=PlacementMode.STREAMED,
            linear_backend="bf16_linear", cpu_weight_mode="pinned_staging",
        )
        kv_policy = KVPolicy(attention_backend=profile.name, page_size=PAGE_SIZE)
        plan = adapter.build_execution_plan(config, policy)
        adapter.validate_checkpoint(args.checkpoint, config, policy).raise_for_error()
        from layer_streaming.memory import dense_decode_workspace
        sdpa_bytes = dense_decode_workspace(geometry, kv_policy, PREFILL, capacity, max_query=max_prefill)
        prompt_scratch = profile.projection_workspace_bytes if generic else 0
        planner = MemoryPlanner(
            plan, geometry, policy=policy, max_context=capacity,
            max_prefill_tokens=max_prefill, embedding_staging_rows=max_prefill,
            batch_size=1, return_full_logits=False, top_k=args.top_k,
            kv_block_size=PAGE_SIZE, kv_policy=kv_policy, kv_prefill_backend=PREFILL,
            temporary_workspace_bytes=max(profile.workspace_bytes, sdpa_bytes) + prompt_scratch,
            cuda_safety_margin_bytes=safety_margin_mib * MIB,
        )
        estimate = planner.estimate()
        if estimate.pinned_staging_bytes > args.pinned_budget_mib * MIB:
            raise ValueError("Qwen3 serve exceeds the pinned staging budget")
        if estimate.estimated_cpu_peak_bytes > args.host_budget_mib * MIB:
            raise ValueError("Qwen3 serve exceeds the host memory budget")
        if args.gpu_weight_budget_mib is not None and estimate.gpu_weight_budget_bytes > args.gpu_weight_budget_mib * MIB:
            raise ValueError("Qwen3 serve exceeds the GPU weight budget")
    except (ValueError, RuntimeError, NotImplementedError) as error:
        parser.error(str(error))
    meta = {"model_type": "qwen3", "kv_attention_backend": profile.name,
            "kv_prefill_backend": PREFILL}
    if sdpa_bytes:
        meta.update(decode_schedule="requestwise SDPA", decode_workspace_bytes=sdpa_bytes,
                    continuation_schedule="requestwise SDPA", suffix_bias="varlen_lower_right",
                    suffix_alternative="causal_lower_right or fully visible single row if not eligible",
                    max_prefill_chunk_tokens=max_prefill,
                    max_context_tokens=capacity, prompt_projection_workspace_bytes=prompt_scratch)
    planned_memory = {
        "planned_gpu_peak_bytes": estimate.estimated_gpu_peak_bytes,
        "planned_host_peak_bytes": estimate.estimated_cpu_peak_bytes,
        "planned_cpu_weight_arena_bytes": estimate.cpu_checkpoint_arena_bytes,
        "planned_pinned_bytes": estimate.pinned_staging_bytes,
        "planned_gpu_weight_bytes": estimate.gpu_weight_budget_bytes,
        "planned_gpu_resident_transformer_bytes": estimate.gpu_resident_transformer_bytes,
    }
    if args.plan_only:
        print(json.dumps({**meta, "model_compatibility":getattr(args, "model_compatibility", None), "capability": "cpu_plan_only", "request_reservation": capacity,
                          "visible_cap": max_prefill, "max_queued": args.max_queued,
                          "max_active": 1, "page_count": page_count, **planned_memory},
                         sort_keys=True), flush=True)
        return
    device = torch.device("cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Qwen3 single CUDA serve requires exactly one visible GPU")
    if generic:
        sm = "sm{}{}".format(*torch.cuda.get_device_capability(device))
        if sm not in GenericCUDAPagedAttentionBackend.architectures or not torch.cuda.is_bf16_supported():
            parser.error("generic_cuda serving requires an admitted BF16 device")
    else:
        validate_native_flash_profile(kv_policy, PREFILL, device, GEOMETRY, allow_reference=False)
    torch.cuda.set_device(device)
    system = planner.preflight(device=device).capacity
    timing = GenerationTiming(
        resource_config(args.checkpoint, config, policy, device, kv_page_count=page_count,
                        kv_page_size=PAGE_SIZE, topology={"pp":1,"ep":1,"tp":1}),
        synchronize=lambda: torch.cuda.synchronize(device), scope="service_queue",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    with ExitStack() as resources:
        projection = None
        if prompt_scratch:
            from layer_streaming.grouped_projection import PromptProjection, prompt_projection_support
            reason = prompt_projection_support(device)
            if reason is None:
                projection = PromptProjection(device, capacity)
                resources.callback(projection.close)
            meta.update(prompt_fragment_projection="logical_lt" if projection is not None else "linear",
                        projection_reason=reason)
        opened = open_dense_streaming_resources(
            resources, plan, args.checkpoint, device, weight_store=policy.cpu_weight_mode,
            slots=args.slots, prefetch_depth=args.prefetch_depth,
            embedding_staging_rows=max_prefill, profile=False,
        )
        manager = resources.enter_context(PagedKVRuntime(
            layer_count=geometry.num_hidden_layers, num_query_heads=geometry.num_attention_heads,
            num_kv_heads=geometry.num_key_value_heads, head_dim=geometry.head_dim,
            page_count=page_count, page_size=PAGE_SIZE, dtype=torch.bfloat16,
            device=device, policy=kv_policy, prefill_backend=PREFILL, allow_reference=False,
            dense_decode_bytes=sdpa_bytes,
        ))
        executor = resources.enter_context(decision.factory()(
            config, opened.resident, kv_cache=manager, vocab_runtime=opened.vocab_runtime,
            top_k=args.top_k, return_full_logits=False,
            **({"prompt_projection": projection} if projection is not None else {}),
        ))
        # Shape alone cannot distinguish a one-token prompt tail from Decode.
        schedule = ContinuousBatchScheduler.scheduled if generic else ContinuousBatchScheduler.legacy
        scheduler = schedule(
            manager, executor, SingleRequestWorkRuntime(opened.runtime, max_prefill), max_queued=args.max_queued,
            max_active=1, prefill_chunk_tokens=max_prefill, max_batch_size=1,
            max_context_tokens=capacity,
        )
        service = StreamingBatchService(
            scheduler, tokenizer, timing=timing, pull_delivery=True,
            default_eos_token_ids=collect_stop_token_ids(config, tokenizer, checkpoint=args.checkpoint),
        )
        resources.callback(service.close)
        timing.ready()
        server = make_http_server(service, host=args.host, port=args.port,
                                  readiness=lambda: (service.is_ready(), meta))
        resources.callback(server.server_close)
        print(json.dumps(dict(**meta, event="service_startup", port=server.server_port,
                              device=str(device), request_reservation=capacity,
                              visible_cap=max_prefill, max_active=1, max_queued=args.max_queued,
                              memory={**planned_memory,
                                      "device_total_bytes": system.gpu_total_bytes,
                                      "device_free_bytes_before_load": system.gpu_free_bytes,
                                      "host_available_bytes_before_load": system.cpu_available_bytes,
                                      "cpu_pageable_weight_bytes": opened.store.pageable_bytes,
                                      "cpu_pinned_weight_staging_bytes": opened.store.pinned_bytes,
                                      "gpu_resident_parameter_bytes": opened.resident.nbytes,
                                      "gpu_cuda_allocated_bytes_ready": torch.cuda.memory_allocated(device),
                                      "gpu_cuda_reserved_bytes_ready": torch.cuda.memory_reserved(device)})),
              flush=True)
        if on_listening is not None:
            on_listening(server,service)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    stats=manager.profile_stats()
    if projection is not None:
        meta.update(prompt_fragment_calls=projection.calls, prompt_scratch_peak=projection.peak,
                    prompt_live_reselections=projection.live_reselections)
    print(json.dumps(dict(**meta, event="service_shutdown",
                          kv_allocated_pages=stats["kv_pool_allocated_pages"],
                          active_requests=stats["active_requests"],
                          total_pin_count=stats["total_pin_count"],
                          pending_append_fences=stats["pending_append_fences"],
                          pending_attention_fences=stats["pending_attention_fences"],
                          process_cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          process_cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))),
          flush=True)


def from_service_entry(args, parser, config, margin, *, native_batch, explicit_phased, on_listening):
    if explicit_phased:
        parser.error("legacy single dense service does not implement phased batching")
    return serve_qwen3(args, parser, safety_margin_mib=margin, on_listening=on_listening)
