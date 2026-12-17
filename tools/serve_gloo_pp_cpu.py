#!/usr/bin/env python3
"""Run Llama batch SSE on CPU/Gloo or CUDA/NCCL; OLMoE on single CUDA."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from threading import Event, Thread

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from transformers import AutoTokenizer, LlamaConfig  # noqa: E402

from layer_streaming import (  # noqa: E402
    ContinuousBatchScheduler, ExecutionPolicy, Llama31DecodeExecutor,
    LlamaModelAdapter,
    PlacementMode,
)
from layer_streaming.engine import (  # noqa: E402
    DenseRankStreamingEngine, plan_dense_rank_budget,
)
from layer_streaming.cross_node import (  # noqa: E402
    CrossNodeEdge, GlooActivationTransport, NCCLActivationTransport,
)
from layer_streaming.checkpoint import CheckpointManifest  # noqa: E402
from layer_streaming.config_cli import parse_cuda_device, require_visible_cuda  # noqa: E402
from layer_streaming.kv import PagedKVRuntime  # noqa: E402
from layer_streaming.kv_policy import KVPolicy  # noqa: E402
from layer_streaming.parallel_topology import (  # noqa: E402
    load_rank_host_arena, plan_pipeline_ranks,
)
from layer_streaming.pipeline_batch_runtime import (  # noqa: E402
    GlooPPBatchRuntime, serve_gloo_pp_batch_rank,
)
from layer_streaming.pipeline_n_runtime import (  # noqa: E402
    PipelineBatchRuntime, pipeline_edges, serve_pipeline_batch_rank,
)
from layer_streaming.service import StreamingBatchService, make_http_server  # noqa: E402
from layer_streaming.chat import collect_stop_token_ids  # noqa: E402
from layer_streaming.model_config import load_local_model_config  # noqa: E402
from layer_streaming.moe.adapters import OlmoeModelAdapter  # noqa: E402
from layer_streaming.moe.olmoe_engine import (  # noqa: E402
    OlmoeStreamingEngine, plan_olmoe_streaming,
)
from layer_streaming.timing import GenerationTiming, resource_config  # noqa: E402


class Resident(dict):
    def __init__(self, tensors, device):
        super().__init__(tensors)
        self.device = device


class LocalBatchRuntime:
    """Use the same scheduler work item contract as the PP coordinator."""

    def __init__(self, plan, weights):
        self.plan = plan
        self.weights = weights
        self.device = weights.device

    def run(self, executor, state):
        for unit in self.plan.units:
            state = executor(unit, self.weights, state)
        return state


def serve_olmoe(args, config, parser, safety_margin_mib):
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
    maximum = min(args.max_batch_size * args.prefill_chunk_tokens,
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
    if args.plan_only:
        print(json.dumps({
            "mode": "single", "device": "cuda", "model_type": "olmoe",
            "capability": "cuda_streaming_pending_device_validation",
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
        ) as engine:
            scheduler = ContinuousBatchScheduler(
                manager, engine.executor, engine, max_queued=args.max_queued,
                max_active=args.max_active,
                prefill_chunk_tokens=args.prefill_chunk_tokens,
                max_batch_size=args.max_batch_size,
            )
            service = StreamingBatchService(
                scheduler, timing=timing,
                timing_sink=lambda request_id, record: print(json.dumps({
                    "event": "request_timing", "request_id": request_id,
                    "timing": record}), flush=True))
            server = None
            try:
                service.tokenizer = AutoTokenizer.from_pretrained(
                    args.checkpoint, local_files_only=True)
                server = make_http_server(service, host=args.host, port=args.port)
                timing.ready()
                print(json.dumps({"event": "service_startup", "model_type": "olmoe",
                                  "runtime_ready_seconds": perf_counter() - started,
                                  "c6_initialization": timing.initialization(),
                                  "max_work_item_tokens": token_limit}), flush=True)
                print("cuda single OLMoE SSE listening on {}:{}".format(
                    args.host, server.server_port), flush=True)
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


def main(argv=None, *, on_listening=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--page-count", type=int, default=32)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mode", choices=("single", "pp2", "pp"), default="pp2")
    parser.add_argument("--pp", type=int, help="rank count; must match single or pp2 if specified")
    parser.add_argument("--devices", help="Comma-separated physical devices in rank order")
    parser.add_argument("--layer-counts", help="Comma-separated layer counts in rank order")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--host-arena", choices=("pageable", "pinned"), default="pageable",
                        help="legacy option; pinned is unsupported in serve, use pinned staging budgets")
    parser.add_argument("--safety-margin-mib", type=int)
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-queued", type=int, default=32)
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument("--prefill-chunk-tokens", type=int, default=128)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--vocab-chunk-mib", type=int, default=4)
    parser.add_argument("--gpu-weight-budget-mib", type=int)
    parser.add_argument("--gpu-memory-budget-mib", type=int,
                        help="OLMoE total GPU memory budget; defaults to free CUDA memory at startup")
    parser.add_argument("--expert-cache-mib", type=int, default=0)
    parser.add_argument("--pinned-budget-mib", type=int, default=512)
    parser.add_argument("--host-budget-mib", type=int, default=1048576)
    parser.add_argument("--work-timeout-seconds", type=int, default=10)
    parser.add_argument("--idle-lease-seconds", type=int, default=30)
    parser.add_argument("--requestwise-numerics", action="store_true",
                        help="single CUDA Llama with gathered SDPA and per-request GEMM shapes")
    parser.add_argument("--aligned-bf16", action="store_true",
                        help="Llama 3.1 8B, SM86, streamed BF16 and request-wise FlashAttention2")
    parser.add_argument("--resident-lm-head", action="store_true",
                        help="Budget the entire BF16 output layer for a fixed projection shape")
    parser.add_argument("--chat-template-date",
                        help="Pass this date_string to the checkpoint chat template for reproducibility")
    parser.add_argument(
        "--kv-attention-backend",
        choices=("native_flash_sdpa_decode", "native_flash_sdpa_decode_2k"),
        help="explicit bounded Qwen3 single-CUDA Decode provider",
    )
    parser.add_argument(
        "--kv-prefill-backend", choices=("gather_sdpa_prefill",),
        help="explicit full-request Qwen3 single-CUDA Prefill provider",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.page_count, args.page_size, args.top_k, args.max_queued,
            args.max_active, args.prefill_chunk_tokens, args.max_batch_size,
            args.work_timeout_seconds, args.idle_lease_seconds,
            args.slots, args.vocab_chunk_mib,
            args.pinned_budget_mib, args.host_budget_mib) < 1
            or (args.gpu_weight_budget_mib is not None and args.gpu_weight_budget_mib < 1)
            or (args.gpu_memory_budget_mib is not None and args.gpu_memory_budget_mib < 1)
            or args.prefetch_depth < 0
            or (args.safety_margin_mib is not None and args.safety_margin_mib < 0)
            or not 0 <= args.port <= 65535):
        parser.error("page sizes, top-k and port are invalid")
    if args.host_arena == "pinned":
        parser.error("--host-arena pinned is unsupported in serve; use --pinned-budget-mib for staging")
    if args.device == "cpu" and args.safety_margin_mib is not None:
        parser.error("safety margin applies only to CUDA")
    safety_margin_mib = 1024 if args.safety_margin_mib is None else args.safety_margin_mib
    if args.device == "cuda" and args.mode != "single" and safety_margin_mib < 1024:
        parser.error("NCCL PP requires at least 1024 MiB free-memory safety margin")
    if (args.dp, args.ep, args.tp) != (1, 1, 1):
        parser.error("service supports DP=EP=TP=1 only; other topology is not connected")
    world_size = 1 if args.mode == "single" else 2
    if args.mode == "pp" and args.pp is not None:
        world_size = args.pp
    if args.pp is not None and args.pp != world_size:
        parser.error("explicit PP count conflicts with --mode {}".format(args.mode))
    if world_size < 1 or (args.mode == "pp" and world_size < 2):
        parser.error("PP requires at least two ranks")
    if not args.plan_only and int(os.environ.get("WORLD_SIZE", "1")) != world_size:
        parser.error("{} requires {} process(es)".format(args.mode, world_size))
    devices = None
    if args.devices is not None:
        devices = tuple(args.devices.split(","))
        if (len(devices) != world_size or len(set(devices)) != world_size
                or any(not item.startswith(args.device + ":") for item in devices)):
            parser.error("--devices must list one unique device per PP rank")
        if args.device == "cuda":
            try:
                for item in devices:
                    parse_cuda_device(item)
            except argparse.ArgumentTypeError as error:
                parser.error("--devices: {}".format(error))
            if not args.plan_only:
                require_visible_cuda(devices)
    elif args.device == "cuda":
        # The inferred list is contiguous, so the last ordinal validates the
        # assignment without building a potentially huge rank tuple.
        try:
            last_device = parse_cuda_device("cuda:{}".format(world_size - 1))
        except argparse.ArgumentTypeError as error:
            parser.error("implicit CUDA devices: {}".format(error))
        if not args.plan_only:
            require_visible_cuda((last_device,))
    metadata = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    if metadata.get("model_type") == "qwen3":
        from tools.qwen_single_cuda_service import serve_qwen3
        return serve_qwen3(args, parser, safety_margin_mib=safety_margin_mib, on_listening=on_listening)
    if args.kv_attention_backend is not None or args.kv_prefill_backend is not None:
        parser.error("explicit KV backend flags currently apply only to Qwen3 single CUDA serve")
    if args.resident_lm_head and not args.aligned_bf16:
        parser.error("--resident-lm-head requires --aligned-bf16")
    if args.aligned_bf16:
        if args.requestwise_numerics or args.device != "cuda" or args.mode != "single":
            parser.error("--aligned-bf16 requires single CUDA and selects its own attention provider")
        if (metadata.get("model_type") != "llama" or args.page_size != 16
                or args.max_batch_size > 16 or args.prefill_chunk_tokens != 512
                or args.vocab_chunk_mib != 4):
            parser.error("aligned BF16 requires Llama, 16-token pages, 512-token chunks, "
                         "4 MiB vocabulary chunks and at most 16 requests per step")
    numerics = "aligned_bf16" if args.aligned_bf16 else "native"
    if args.requestwise_numerics and (
        args.mode != "single" or args.device != "cuda" or metadata.get("model_type") != "llama"
    ):
        parser.error("--requestwise-numerics requires single CUDA Llama")
    if metadata.get("model_type") == "olmoe":
        return serve_olmoe(args, load_local_model_config(args.checkpoint),
                           parser, safety_margin_mib)
    if args.expert_cache_mib != 0 or args.gpu_memory_budget_mib is not None:
        parser.error("MoE memory options require an OLMoE checkpoint")
    if metadata.get("model_type") != "llama":
        parser.error("CPU Gloo PP requires a Llama checkpoint")
    if args.gpu_weight_budget_mib is None:
        args.gpu_weight_budget_mib = 1024
    config = LlamaConfig.from_pretrained(args.checkpoint, local_files_only=True)
    if (config.num_hidden_layers < world_size or config.torch_dtype != torch.bfloat16
            or config.tie_word_embeddings or args.top_k > config.vocab_size):
        parser.error("service requires untied BF16 Llama with at least one layer per rank")
    policy = ExecutionPolicy(
            vocab_chunk_bytes=(args.vocab_chunk_mib * 1024 ** 2
                               if args.device == "cuda" else 4096),
            embedding_mode=(PlacementMode.STREAMED if args.device == "cuda"
                            else PlacementMode.RESIDENT),
            lm_head_mode=(PlacementMode.STREAMED if args.device == "cuda" and not args.resident_lm_head
                          else PlacementMode.RESIDENT),
            slot_count=args.slots,
        )
    plan = LlamaModelAdapter().build_execution_plan(config, policy)
    CheckpointManifest.from_path(args.checkpoint, aliases=plan.aliases).validate(
        plan.weights.values(), allow_extra=True,
    ).raise_for_error()
    if devices is None:
        devices = tuple("{}:{}".format(args.device, i) for i in range(world_size))
    try:
        layer_counts = (tuple(int(item) for item in args.layer_counts.split(","))
                        if args.layer_counts else None)
        ranks = plan_pipeline_ranks(plan, devices, layer_counts)
    except ValueError as error:
        parser.error(str(error))
    kv_bytes = [
        (rank.layer_stop - rank.layer_start) * args.page_count * args.page_size
        * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        * torch.tensor([], dtype=torch.bfloat16).element_size() * 2
        for rank in ranks
    ]
    if args.device == "cpu" and any(rank.host_weight_bytes + kv > 128 * 1024 * 1024
                                    for rank, kv in zip(ranks, kv_bytes)):
        parser.error("CPU service weight and KV capacity exceeds 128 MiB per rank")
    rank_budgets = []
    if args.device == "cuda":
        for rank in ranks:
            _, budget = plan_dense_rank_budget(
                plan, rank, config, slots=args.slots,
                page_count=args.page_count, page_size=args.page_size,
                max_batch_tokens=args.max_batch_size * args.prefill_chunk_tokens,
                gpu_weight_budget_bytes=args.gpu_weight_budget_mib * 1024 ** 2,
                pinned_budget_bytes=args.pinned_budget_mib * 1024 ** 2,
                host_budget_bytes=args.host_budget_mib * 1024 ** 2,
                safety_margin_bytes=safety_margin_mib * 1024 ** 2,
                requestwise_linear=args.requestwise_numerics or args.aligned_bf16,
                numerics=numerics,
            )
            rank_budgets.append(budget)
    if args.plan_only:
        print(json.dumps({
            "mode": args.mode, "device": args.device,
            "numerics": numerics,
            "lm_head": policy.lm_head_mode.value,
            "capability": ("cpu_reference" if args.device == "cpu"
                           else "cuda_nccl_pending_device_validation"),
            "checkpoint": str(args.checkpoint.resolve()),
            "host_arena": args.host_arena,
            "weight_mode": "pinned_staging" if args.device == "cuda" else "cpu_resident_reference",
            "slots": args.slots, "prefetch_depth": args.prefetch_depth,
            "safety_margin_mib": safety_margin_mib if args.device == "cuda" else None,
            "topology": {"dp": args.dp, "pp": world_size, "ep": args.ep, "tp": args.tp},
            "scheduler": {"max_queued": args.max_queued, "max_active": args.max_active,
                          "prefill_chunk_tokens": args.prefill_chunk_tokens,
                          "max_batch_size": args.max_batch_size,
                          "top_k": args.top_k},
            "kv": {"page_count": args.page_count, "page_size": args.page_size,
                   "capacity_tokens_per_request": min(args.page_count * args.page_size,
                                                      16384 if args.aligned_bf16 else config.max_position_embeddings)},
            "ranks": [{"rank": rank.rank, "layers": [rank.layer_start, rank.layer_stop],
                       "host_weight_bytes": rank.host_weight_bytes,
                       "resident_weight_bytes": rank.resident_weight_bytes,
                       "kv_capacity_bytes": kv,
                       "total_planned_bytes": rank.host_weight_bytes + kv,
                       "kv_layers": list(rank.kv_layer_ids),
                       "streaming_budget": (rank_budgets[rank.rank].as_dict()
                                            if args.device == "cuda" else None)}
                      for rank, kv in zip(ranks, kv_bytes)],
        }, indent=2), flush=True)
        return
    if args.mode == "single" and "WORLD_SIZE" in os.environ:
        parser.error("single mode requires a plain Python process")
    if args.mode != "single" and os.environ.get("LOCAL_RANK") not in tuple(map(str, range(world_size))):
        parser.error("PP requires torchrun with one local process per rank")
    if args.mode != "single" and os.environ.get("RANK") != os.environ["LOCAL_RANK"]:
        parser.error("PP service requires all ranks on one node")
    rank_id = int(os.environ["LOCAL_RANK"]) if args.mode != "single" else 0
    rank = ranks[rank_id]
    device = torch.device(rank.device) if args.device == "cuda" else torch.device("cpu")
    timing = GenerationTiming(resource_config(
        args.checkpoint, config, policy, device,
        gpu_weight_budget_bytes=args.gpu_weight_budget_mib * 1024 ** 2,
        pinned_budget_bytes=args.pinned_budget_mib * 1024 ** 2,
        kv_page_count=args.page_count, kv_page_size=args.page_size,
        topology={"pp": world_size, "ep": 1, "tp": 1,
                  "devices": devices, "layer_counts": layer_counts}),
        synchronize=(lambda: torch.cuda.synchronize(device)
                     if args.device == "cuda" else None), scope="service_queue")
    started = timing.init_start
    if args.device == "cuda":
        torch.cuda.set_device(device)
        free_bytes, _ = torch.cuda.mem_get_info(device)
        required = rank_budgets[rank_id].gpu_total_bytes
        if free_bytes < required:
            raise RuntimeError("rank {} CUDA free bytes {} below planned minimum {}".format(
                rank_id, free_bytes, required,
            ))
    try:
        heartbeat_stop = None
        heartbeat_thread = None
        control_store = None
        if args.mode != "single":
            dist.init_process_group("nccl" if args.device == "cuda" else "gloo",
                                    init_method="env://",
                                    timeout=timedelta(seconds=args.work_timeout_seconds))
            control_store = dist.distributed_c10d._get_default_store()
            if rank_id == 0:
                heartbeat_stop = Event()

                def send_heartbeat():
                    while not heartbeat_stop.is_set():
                        try:
                            control_store.add("cascade:heartbeat", 1)
                        except RuntimeError:
                            return
                        heartbeat_stop.wait(1)

                heartbeat_thread = Thread(target=send_heartbeat, daemon=True)
                heartbeat_thread.start()
        controls, acks, forwards, backward = (pipeline_edges(world_size)
                                              if world_size > 1 else ((), (), (), None))
        transport = None
        if args.mode != "single":
            edges = controls + acks + forwards + (backward,)
            transport = (NCCLActivationTransport(edges, device) if args.device == "cuda"
                         else GlooActivationTransport(edges))
        def report_startup():
            timing.ready()
            print(json.dumps({"event": "service_startup", "rank": rank_id,
                              "device": args.device, "timings_seconds": {
                                  "arena_allocation": arena_seconds,
                                  "checkpoint_fill": fill_seconds,
                                  "resident_load": resident_seconds,
                                  "runtime_ready": perf_counter() - started,
                              }, "c6_initialization": timing.initialization()}), flush=True)

        aligned_backend = "flash2_paged_bf16"
        attention_name = aligned_backend if args.aligned_bf16 else "legacy_gather_sdpa_reference"
        with PagedKVRuntime(
            layer_count=rank.layer_stop - rank.layer_start,
            num_query_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            page_count=args.page_count, page_size=args.page_size,
            dtype=torch.bfloat16, device=device, allow_reference=not args.aligned_bf16,
            policy=(KVPolicy(attention_backend=attention_name, page_size=args.page_size)
                    if args.requestwise_numerics or args.aligned_bf16 else None),
            prefill_backend=(aligned_backend if args.aligned_bf16 else
                             "gather_sdpa_prefill" if args.requestwise_numerics
                             else "reference_paged_exact"),
        ) as manager:
            engine = None
            if args.device == "cuda":
                engine = DenseRankStreamingEngine(
                    config, args.checkpoint, plan, rank, device, manager,
                    slots=args.slots, prefetch_depth=args.prefetch_depth,
                    top_k=args.top_k,
                    max_batch_tokens=args.max_batch_size * args.prefill_chunk_tokens,
                    page_count=args.page_count, page_size=args.page_size,
                    gpu_weight_budget_bytes=args.gpu_weight_budget_mib * 1024 ** 2,
                    pinned_budget_bytes=args.pinned_budget_mib * 1024 ** 2,
                    host_budget_bytes=args.host_budget_mib * 1024 ** 2,
                    gpu_free_bytes=free_bytes,
                    safety_margin_bytes=safety_margin_mib * 1024 ** 2,
                    requestwise_linear=args.requestwise_numerics or args.aligned_bf16,
                    numerics=numerics,
                )
                resident = engine.resident
                executor = engine.executor
                execution_plan = engine.local_plan
                streaming_runtime = engine.runtime
                arena_seconds = engine.timings_seconds["arena_allocation"]
                fill_seconds = engine.timings_seconds["checkpoint_fill"]
                resident_seconds = engine.timings_seconds["resident_load"]
            else:
                arena, host, arena_seconds, fill_seconds = load_rank_host_arena(
                    args.checkpoint, plan, rank, pinned=False,
                )
                resident_started = perf_counter()
                resident = Resident(host, device)
                resident_seconds = perf_counter() - resident_started
                executor = Llama31DecodeExecutor(
                    config, resident,
                    kv_cache=SimpleNamespace(sequence_length=lambda: 0),
                    top_k=args.top_k,
                )
                execution_plan = plan
                streaming_runtime = None
            try:
                with torch.inference_mode():
                    if rank_id > 0:
                        report_startup()
                        failures = serve_pipeline_batch_rank(
                            transport, controls, acks, forwards, backward,
                            rank, execution_plan, executor, resident, manager,
                            control_store=control_store,
                            idle_lease_seconds=args.idle_lease_seconds,
                            streaming_runtime=streaming_runtime,
                        )
                        if failures:
                            print(json.dumps({"event": "pp_worker_failures",
                                              "rank": rank_id,
                                              "failures": failures}), flush=True)
                    else:
                        runtime = (PipelineBatchRuntime(
                            transport, controls, acks, forwards, backward,
                            rank, execution_plan, executor, resident, manager,
                            control_store=control_store,
                            streaming_runtime=streaming_runtime,
                        ) if args.mode != "single" else
                            streaming_runtime if streaming_runtime is not None
                            else LocalBatchRuntime(plan, resident))
                        scheduler = ContinuousBatchScheduler(
                            manager, executor, runtime, max_queued=args.max_queued,
                            max_active=args.max_active,
                            prefill_chunk_tokens=args.prefill_chunk_tokens,
                            max_batch_size=args.max_batch_size,
                        )
                        server = None
                        service = StreamingBatchService(
                            scheduler, timing=timing,
                            chat_template_date=args.chat_template_date,
                            timing_sink=lambda request_id, record: print(json.dumps({
                                "event": "request_timing", "request_id": request_id,
                                "timing": record}), flush=True))
                        try:
                            tokenizer = AutoTokenizer.from_pretrained(
                                args.checkpoint, local_files_only=True,
                            )
                            service.tokenizer = tokenizer
                            service.default_eos_token_ids = collect_stop_token_ids(config, tokenizer)
                            server = make_http_server(
                                service,
                                host=args.host, port=args.port,
                            )
                            report_startup()
                            print("{} {} SSE listening on {}:{}".format(
                                args.device, args.mode, args.host, server.server_port,
                            ), flush=True)
                            if on_listening is not None:
                                on_listening(server, service)
                            server.serve_forever()
                        except KeyboardInterrupt:
                            pass
                        finally:
                            if server is not None:
                                server.server_close()
                            service.close()
            finally:
                if engine is not None:
                    engine.close()
                else:
                    executor.close()
                print(json.dumps({"event": "service_shutdown", "rank": rank_id,
                                  "kv_allocated_pages": manager.page_pool.allocated_pages}),
                      flush=True)
    finally:
        if heartbeat_stop is not None:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=2)
        if args.device == "cpu" and "resident" in locals():
            resident.clear()
        if "arena" in locals():
            del arena
        if "host" in locals():
            host.clear()
        if args.mode != "single" and dist.is_initialized():
            dist.destroy_process_group()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
