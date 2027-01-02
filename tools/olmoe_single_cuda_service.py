"""Registered expert service assembly (model math remains in the adapter/engine)."""
import json
import os
from time import perf_counter
import torch
from transformers import AutoTokenizer
from layer_streaming import ContinuousBatchScheduler, ExecutionPolicy
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.service import BatchDemandPolicy, StreamingBatchService, make_http_server
from layer_streaming.chat import collect_stop_token_ids
from layer_streaming.moe.adapters import OlmoeModelAdapter
from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine, phased_olmoe_workspace, plan_olmoe_streaming
from layer_streaming.timing import GenerationTiming, resource_config


def serve_olmoe(args, config, parser, safety_margin_mib, *, native_batch=None, on_listening=None):
    if args.mode != "single" or args.device != "cuda":
        parser.error("OLMoE continuous batching supports single CUDA device only")
    if args.devices or args.layer_counts:
        parser.error("OLMoE single-device service does not use PP device or layer lists")
    if (config.torch_dtype != torch.bfloat16 or config.tie_word_embeddings
            or args.top_k > config.vocab_size):
        parser.error("OLMoE service requires untied BF16 weights and valid top-k")
    if args.expert_cache_mib < 0:
        parser.error("OLMoE expert cache budget must be nonnegative")
    if args.gpu_weight_budget_mib is not None:
        parser.error("OLMoE uses --gpu-memory-budget-mib, not --gpu-weight-budget-mib")
    if args.plan_only and args.gpu_memory_budget_mib is None:
        parser.error("OLMoE --plan-only requires --gpu-memory-budget-mib")
    if not args.plan_only and "WORLD_SIZE" in os.environ:
        parser.error("OLMoE single mode requires a plain Python process")
    device = torch.device("cuda:0")
    cap = None if native_batch is None else native_batch.capability
    if native_batch is not None:
        try:
            native_batch.qualify_model(config, device=device, expected_adapter_type=OlmoeModelAdapter)
            native_batch.check_registered_route()
        except ValueError as error:
            parser.error(str(error))
        if (not cap.permits_limits(args.max_active, args.max_batch_size)
                or args.page_size != cap.page_size or args.page_count < native_batch.min_pages
                or args.prefill_chunk_tokens != cap.full_prefill_tokens or args.host != "127.0.0.1"
                or args.resident_lm_head or args.slots != 2 or args.prefetch_depth != 2 or args.vocab_chunk_mib != 4
                or safety_margin_mib < 1024 or not 1 <= args.idle_lease_seconds <= 120):
            parser.error("explicit phased OLMoE service limits do not match the registered profile")
    free_bytes = None
    if not args.plan_only:
        torch.cuda.set_device(device)
        free_bytes, _ = torch.cuda.mem_get_info(device)
    policy = ExecutionPolicy(
        vocab_chunk_bytes=args.vocab_chunk_mib * 1024 ** 2,
        slot_count=args.slots, prefetch_depth=args.prefetch_depth,
    )
    OlmoeModelAdapter().validate_checkpoint(args.checkpoint, config, policy).raise_for_error()
    gpu_budget_bytes = (args.gpu_memory_budget_mib * 1024 ** 2
                        if args.gpu_memory_budget_mib is not None else free_bytes)
    if free_bytes is not None:
        gpu_budget_bytes = min(gpu_budget_bytes, free_bytes)
    limits = dict(max_context_tokens=min(config.max_position_embeddings,
                                         args.page_count * args.page_size),
                  expert_cache_bytes=args.expert_cache_mib * 1024 ** 2,
                  gpu_budget_bytes=gpu_budget_bytes,
                  pinned_budget_bytes=args.pinned_budget_mib * 1024 ** 2,
                  host_budget_bytes=args.host_budget_mib * 1024 ** 2,
                  safety_margin_bytes=safety_margin_mib * 1024 ** 2,
                  kv_page_count=args.page_count, kv_page_size=args.page_size)
    if native_batch is not None:
        limits.update(max_context_tokens=cap.reservation_tokens,
                      attention_workspace_bytes=phased_olmoe_workspace(native_batch))
    maximum = min((cap.aggregate_prefill_tokens or max(cap.full_prefill_tokens, args.max_batch_size)) if cap and cap.dynamic_width else
                  cap.full_prefill_tokens if cap else args.max_batch_size * args.prefill_chunk_tokens,
                  args.page_count * args.page_size)
    low, high, selected = 1, maximum, None
    while low <= high:
        candidate = (low + high) // 2
        try:
            _, _, budget = plan_olmoe_streaming(
                config, policy, max_batch_tokens=candidate, **limits)
        except ValueError as error:
            if candidate == 1:
                parser.error(str(error))
            high = candidate - 1
        else:
            selected = candidate, budget
            low = candidate + 1
    if selected is None:
        parser.error("OLMoE budget cannot fit one work-item token")
    token_limit, budget = selected
    if cap is not None and token_limit < cap.full_prefill_tokens:
        parser.error("OLMoE memory budget cannot fit the admitted full Prefill")
    if args.plan_only:
        print(json.dumps({
            "model_compatibility":args.model_compatibility,
            "mode": "single", "device": "cuda", "model_type": "olmoe",
            "capability": "cuda_streaming_pending_device_validation",
            **({"phase_routes": dict(cap.phase_routes), "decode_widths": cap.width_report(),
                "qualification": "experimental_pending_GPU"} if cap else {}),
            "weight_mode": "pinned_staging", "topology": {"dp": 1, "pp": 1, "ep": 1, "tp": 1},
            "scheduler": {"max_queued": args.max_queued, "max_active": args.max_active,
                          "max_batch_size": args.max_batch_size,
                          "prefill_chunk_tokens": args.prefill_chunk_tokens,
                          "max_work_item_tokens": token_limit, "top_k": args.top_k},
            "kv": {"page_count": args.page_count, "page_size": args.page_size,
                   "pool_bytes": budget.gpu_kv_bytes},
            "gpu_memory_budget_bytes": gpu_budget_bytes,
            "streaming_budget": budget.as_dict(),
        }, indent=2), flush=True)
        return
    timing = GenerationTiming(resource_config(
        args.checkpoint, config, policy, device,
        gpu_budget_bytes=gpu_budget_bytes,
        pinned_budget_bytes=limits["pinned_budget_bytes"],
        expert_cache_bytes=limits["expert_cache_bytes"],
        kv_page_count=args.page_count, kv_page_size=args.page_size,
        topology={"pp": 1, "ep": 1, "tp": 1}),
        synchronize=lambda: torch.cuda.synchronize(device), scope="service_queue")
    started = timing.init_start
    with PagedKVRuntime(
        layer_count=config.num_hidden_layers,
        num_query_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        page_count=args.page_count, page_size=args.page_size,
        dtype=torch.bfloat16, device=device,
        **({"policy": KVPolicy(attention_backend=native_batch.decode, page_size=cap.page_size),
            "provider_registry": native_batch.registry, "prefill_backend": native_batch.prefill,
            "allow_reference": False} if cap else {}),
    ) as manager:
        with OlmoeStreamingEngine(
            args.checkpoint, config, policy, device,
            max_batch_tokens=token_limit,
            max_context_tokens=limits["max_context_tokens"], top_k=args.top_k,
            expert_cache_bytes=limits["expert_cache_bytes"],
            gpu_budget_bytes=gpu_budget_bytes,
            pinned_budget_bytes=limits["pinned_budget_bytes"],
            host_budget_bytes=limits["host_budget_bytes"],
            safety_margin_bytes=limits["safety_margin_bytes"],
            kv_runtime=manager,
            **({"phased_service": native_batch} if cap else {}),
        ) as engine:
            scheduler = ContinuousBatchScheduler.legacy(
                manager, engine.executor, engine, max_queued=args.max_queued,
                max_active=args.max_active,
                prefill_chunk_tokens=args.prefill_chunk_tokens,
                max_batch_size=args.max_batch_size,
                **({"schedule_binding": engine.schedule_binding, "max_context_tokens": cap.reservation_tokens}
                   if cap else {}),
            )
            from layer_streaming.service import BatchDemandPolicy
            service = StreamingBatchService(
                scheduler, timing=timing,
                **({"pull_delivery": True, "batch_demand_policy": BatchDemandPolicy(args.idle_lease_seconds)}
                   if cap else {}),
                timing_sink=lambda request_id, record: print(json.dumps({
                    "event": "request_timing", "request_id": request_id,
                    "timing": record}), flush=True))
            server = None
            try:
                service.tokenizer = AutoTokenizer.from_pretrained(
                    args.checkpoint, local_files_only=True)
                if cap:
                    service.default_eos_token_ids = collect_stop_token_ids(config, service.tokenizer, checkpoint=args.checkpoint)
                server = make_http_server(service, host=args.host, port=args.port)
                timing.ready()
                print(json.dumps({"event": "service_startup", "model_type": "olmoe",
                                  "runtime_ready_seconds": perf_counter() - started,
                                  "c6_initialization": timing.initialization(),
                                  "max_work_item_tokens": token_limit}), flush=True)
                print("cuda single OLMoE SSE listening on {}:{}".format(
                    args.host, server.server_port), flush=True)
                if on_listening is not None:
                    on_listening(server, service)
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                if server is not None:
                    server.server_close()
                service.close()
        print(json.dumps({"event": "service_shutdown", "model_type": "olmoe",
                          "kv_allocated_pages": manager.page_pool.allocated_pages}), flush=True)
    torch.cuda.empty_cache()

def from_service_entry(args, parser, config, margin, *, native_batch, explicit_phased, on_listening):
    kwargs = {"native_batch": native_batch, "on_listening": on_listening} if explicit_phased else {}
    return serve_olmoe(args, config, parser, margin, **kwargs)
