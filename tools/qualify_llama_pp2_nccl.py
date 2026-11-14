#!/usr/bin/env python3
"""Short single-GPU or two-rank NCCL Llama PP logits qualification."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import LlamaConfig  # noqa: E402

from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter  # noqa: E402
from layer_streaming.checkpoint import CheckpointManifest  # noqa: E402
from layer_streaming.kv import PagedKVRuntime, RequestKVCacheV1  # noqa: E402
from layer_streaming.llama31 import DecodeState  # noqa: E402
from layer_streaming.parallel_topology import (  # noqa: E402
    LocalLayerKVCache, plan_pipeline_ranks,
    run_rank_cpu_stage,
)


class Resident(dict):
    def __init__(self, tensors, device):
        super().__init__(tensors)
        self.device = device


def parse_ids(value):
    try:
        ids = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("input IDs must be comma-separated integers") from error
    if not ids or any(item < 0 for item in ids):
        raise argparse.ArgumentTypeError("input IDs must be nonnegative")
    return ids


def plan_case(checkpoint, mode):
    metadata = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if metadata.get("model_type") != "llama" or metadata.get("tie_word_embeddings"):
        raise ValueError("PP qualification requires an untied Llama checkpoint")
    config = LlamaConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.torch_dtype != torch.bfloat16:
        raise ValueError("PP qualification currently requires BF16 weights")
    plan = LlamaModelAdapter().build_execution_plan(
        config, ExecutionPolicy(vocab_chunk_bytes=4096),
    )
    CheckpointManifest.from_path(checkpoint).validate(
        plan.weights.values(), allow_extra=True,
    ).raise_for_error()
    count = 1 if mode == "single" else 2
    ranks = plan_pipeline_ranks(plan, tuple("cuda:{}".format(i) for i in range(count)))
    return config, plan, ranks


def rank_plan_record(rank):
    return {
        "rank": rank.rank,
        "layers": [rank.layer_start, rank.layer_stop],
        "weight_names": list(rank.weight_names),
        "host_weight_bytes": rank.host_weight_bytes,
        "resident_weight_bytes": rank.resident_weight_bytes,
        "kv_layer_ids": list(rank.kv_layer_ids),
    }


def load_rank_host_arena(checkpoint, plan, rank, *, pinned=False):
    """Fill only this rank's validated physical tensors into one CPU arena."""
    started = time.perf_counter()
    arena = torch.empty(rank.host_weight_bytes, dtype=torch.uint8,
                        pin_memory=pinned)
    allocation_seconds = time.perf_counter() - started
    started = time.perf_counter()
    manifest = CheckpointManifest.from_path(checkpoint)
    names = [name for name in rank.weight_names
             if plan.weights[name].alias_of is None]
    by_file = {}
    for name in names:
        by_file.setdefault(manifest.tensors[name].file, []).append(name)
    views = {}
    offset = 0
    for filename, file_names in by_file.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name in file_names:
                tensor = source.get_tensor(name)
                size = tensor.numel() * tensor.element_size()
                view = arena[offset:offset + size].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor)
                views[name] = view
                offset += size
    if offset != arena.numel():
        raise ValueError("rank host arena fill does not match planned bytes")
    return arena, views, allocation_seconds, time.perf_counter() - started


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("single", "pp2"), required=True)
    parser.add_argument("--input-ids", type=parse_ids, default=(1, 2, 3))
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--safety-margin-mib", type=int, default=1024)
    parser.add_argument("--host-arena", choices=("pageable", "pinned"),
                        default="pageable")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if (args.max_new_tokens < 1 or args.page_size < 1
            or args.safety_margin_mib < 0):
        parser.error("generation length, page size and safety margin are invalid")
    if not args.plan_only and args.output is None:
        parser.error("--output is required for a device run")
    if not args.plan_only and args.mode == "pp2" and args.safety_margin_mib < 1024:
        parser.error("NCCL PP requires at least 1024 MiB free-memory safety margin")
    config, plan, ranks = plan_case(args.checkpoint, args.mode)
    if any(token >= config.vocab_size for token in args.input_ids):
        parser.error("input ID exceeds vocabulary")
    payload = {
        "schema_version": 1, "mode": args.mode,
        "checkpoint": str(args.checkpoint.resolve()),
        "input_ids": list(args.input_ids),
        "max_new_tokens": args.max_new_tokens,
        "ranks": [rank_plan_record(rank) for rank in ranks],
    }
    if args.plan_only:
        rendered = json.dumps(payload, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        else:
            print(rendered, end="")
        return payload
    expected_world = len(ranks)
    if expected_world == 2 and (int(os.environ.get("WORLD_SIZE", "0")) != 2
                                or int(os.environ.get("LOCAL_RANK", "-1")) not in (0, 1)):
        parser.error("PP=2 requires torchrun --nproc_per_node=2")
    if expected_world == 1 and "WORLD_SIZE" in os.environ:
        parser.error("single mode runs with plain python")
    rank_id = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda:{}".format(rank_id))
    torch.cuda.set_device(device)
    rank = ranks[rank_id]
    capacity = len(args.input_ids) + args.max_new_tokens
    pages = math.ceil(capacity / args.page_size) + 1
    kv_bytes = (rank.layer_stop - rank.layer_start) * pages * args.page_size * (
        2 * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads) * 2
    )
    free_bytes, _ = torch.cuda.mem_get_info(device)
    required = rank.host_weight_bytes + kv_bytes + args.safety_margin_mib * 1024**2
    if free_bytes < required:
        raise RuntimeError("rank {} needs {} bytes free, has {}".format(
            rank_id, required, free_bytes,
        ))
    torch.cuda.reset_peak_memory_stats(device)
    arena, host, arena_seconds, fill_seconds = load_rank_host_arena(
        args.checkpoint, plan, rank, pinned=args.host_arena == "pinned",
    )
    timings = {"host_arena_allocation": arena_seconds,
               "checkpoint_fill": fill_seconds}
    started = time.perf_counter()
    resident = Resident({name: tensor.to(device) for name, tensor in host.items()}, device)
    del host, arena
    torch.cuda.synchronize(device)
    timings["resident_load"] = time.perf_counter() - started
    started = time.perf_counter()
    try:
        with PagedKVRuntime(
            layer_count=rank.layer_stop - rank.layer_start,
            num_query_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            page_count=pages, page_size=args.page_size,
            dtype=torch.bfloat16, device=device, allow_reference=True,
        ) as manager:
            request = manager.create_request(capacity, request_id=1)
            cache = LocalLayerKVCache(RequestKVCacheV1(manager, request), rank)
            executor = Llama31DecodeExecutor(config, resident, kv_cache=cache, top_k=1)
            if expected_world == 2:
                dist.init_process_group("nccl", init_method="env://",
                                        timeout=timedelta(seconds=120))
            torch.cuda.synchronize(device)
            timings["runtime_ready"] = time.perf_counter() - started
            steps = []
            try:
                with torch.inference_mode():
                    token_ids = list(args.input_ids)
                    for step in range(args.max_new_tokens):
                        started = time.perf_counter()
                        if rank_id == 0:
                            state = run_rank_cpu_stage(
                                rank, plan, executor, resident,
                                input_ids=torch.tensor([token_ids], device=device),
                            )
                            if expected_world == 2:
                                length = torch.tensor([state.hidden_states.shape[1]],
                                                      dtype=torch.long, device=device)
                                dist.send(length, dst=1)
                                dist.send(state.hidden_states.contiguous(), dst=1)
                                dist.send(state.position_ids.contiguous(), dst=1)
                                logits = torch.empty((1, 1, config.vocab_size),
                                                     dtype=torch.float32, device=device)
                                dist.recv(logits, src=1)
                            else:
                                logits = state.logits
                            torch.cuda.synchronize(device)
                            token = int(logits[0, -1].argmax().item())
                            steps.append({
                                "step": step, "input_ids": list(token_ids),
                                "logits": logits[0, -1].float().cpu().tolist(),
                                "greedy_token": token,
                                "elapsed_seconds": time.perf_counter() - started,
                            })
                            token_ids = [token]
                            if step == 0:
                                timings["first_token"] = steps[-1]["elapsed_seconds"]
                        else:
                            length = torch.empty(1, dtype=torch.long, device=device)
                            dist.recv(length, src=0)
                            sequence = int(length.item())
                            hidden = torch.empty((1, sequence, config.hidden_size),
                                                 dtype=torch.bfloat16, device=device)
                            positions = torch.empty((1, sequence), dtype=torch.long,
                                                    device=device)
                            dist.recv(hidden, src=0)
                            dist.recv(positions, src=0)
                            state = run_rank_cpu_stage(
                                rank, plan, executor, resident,
                                state=DecodeState(hidden, positions),
                            )
                            dist.send(state.logits.float().contiguous(), dst=0)
                torch.cuda.synchronize(device)
                local = {
                    "rank": rank_id, "timings_seconds": timings,
                    "host_arena_mode": args.host_arena,
                    "host_arena_bytes": rank.host_weight_bytes,
                    "kv_peak_pages": manager.page_pool.peak_allocated_pages,
                    "kv_allocated_pages_before_release": manager.page_pool.allocated_pages,
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    "cuda_free_before_load_bytes": free_bytes,
                }
            finally:
                executor.close()
                manager.release(request)
            local["kv_allocated_pages_after_release"] = manager.page_pool.allocated_pages
        if expected_world == 2:
            rank_runtime = [None, None]
            dist.all_gather_object(rank_runtime, local)
        else:
            rank_runtime = [local]
    finally:
        if expected_world == 2 and dist.is_initialized():
            if "resident" in locals():
                resident.clear()
            torch.cuda.empty_cache()
            dist.destroy_process_group()
    payload["steps"] = steps if rank_id == 0 else []
    payload["rank_runtime"] = rank_runtime
    if rank_id == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("wrote {}".format(args.output), flush=True)
    return payload


if __name__ == "__main__":
    main()
