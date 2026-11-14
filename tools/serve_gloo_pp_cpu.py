#!/usr/bin/env python3
"""Run the two-rank CPU Gloo PP SSE service for tiny local BF16 Llama checkpoints."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from transformers import AutoTokenizer, LlamaConfig  # noqa: E402

from layer_streaming import (  # noqa: E402
    ContinuousBatchScheduler, ExecutionPolicy, Llama31DecodeExecutor,
    LlamaModelAdapter,
)
from layer_streaming.cross_node import CrossNodeEdge, GlooActivationTransport  # noqa: E402
from layer_streaming.checkpoint import CheckpointManifest  # noqa: E402
from layer_streaming.kv import PagedKVRuntime  # noqa: E402
from layer_streaming.parallel_topology import (  # noqa: E402
    load_rank_weight_tensors, plan_pipeline_ranks,
)
from layer_streaming.pipeline_batch_runtime import (  # noqa: E402
    GlooPPBatchRuntime, serve_gloo_pp_batch_rank,
)
from layer_streaming.service import StreamingBatchService, make_http_server  # noqa: E402


class Resident(dict):
    device = torch.device("cpu")


class LocalBatchRuntime:
    """Use the same scheduler work item contract as the PP coordinator."""

    device = torch.device("cpu")

    def __init__(self, plan, weights):
        self.plan = plan
        self.weights = weights

    def run(self, executor, state):
        for unit in self.plan.units:
            state = executor(unit, self.weights, state)
        return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--page-count", type=int, default=32)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--mode", choices=("single", "pp2"), default="pp2")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-queued", type=int, default=32)
    parser.add_argument("--max-active", type=int, default=8)
    parser.add_argument("--prefill-chunk-tokens", type=int, default=128)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.page_count, args.page_size, args.top_k, args.max_queued,
            args.max_active, args.prefill_chunk_tokens, args.max_batch_size) < 1
            or not 0 <= args.port <= 65535):
        parser.error("page sizes, top-k and port are invalid")
    if (args.dp, args.ep, args.tp) != (1, 1, 1):
        parser.error("service supports DP=EP=TP=1 only; other topology is not connected")
    world_size = 1 if args.mode == "single" else 2
    if not args.plan_only and int(os.environ.get("WORLD_SIZE", "1")) != world_size:
        parser.error("{} requires {} process(es)".format(args.mode, world_size))
    metadata = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    if metadata.get("model_type") != "llama":
        parser.error("CPU Gloo PP requires a Llama checkpoint")
    config = LlamaConfig.from_pretrained(args.checkpoint, local_files_only=True)
    if (config.num_hidden_layers < 2 or config.torch_dtype != torch.bfloat16
            or config.tie_word_embeddings or args.top_k > config.vocab_size):
        parser.error("CPU Gloo PP requires untied BF16 Llama with at least two layers")
    plan = LlamaModelAdapter().build_execution_plan(
        config, ExecutionPolicy(vocab_chunk_bytes=4096),
    )
    CheckpointManifest.from_path(args.checkpoint, aliases=plan.aliases).validate(
        plan.weights.values(), allow_extra=True,
    ).raise_for_error()
    ranks = plan_pipeline_ranks(plan, tuple("cpu:{}".format(i) for i in range(world_size)))
    kv_bytes = [
        (rank.layer_stop - rank.layer_start) * args.page_count * args.page_size
        * config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        * torch.tensor([], dtype=torch.bfloat16).element_size() * 2
        for rank in ranks
    ]
    if any(rank.host_weight_bytes + kv > 128 * 1024 * 1024
           for rank, kv in zip(ranks, kv_bytes)):
        parser.error("CPU service weight and KV capacity exceeds 128 MiB per rank")
    if args.plan_only:
        print(json.dumps({
            "mode": args.mode, "device": args.device,
            "capability": "cpu_reference",
            "checkpoint": str(args.checkpoint.resolve()),
            "topology": {"dp": args.dp, "pp": world_size, "ep": args.ep, "tp": args.tp},
            "scheduler": {"max_queued": args.max_queued, "max_active": args.max_active,
                          "prefill_chunk_tokens": args.prefill_chunk_tokens,
                          "max_batch_size": args.max_batch_size},
            "kv": {"page_count": args.page_count, "page_size": args.page_size,
                   "capacity_tokens_per_request": args.page_count * args.page_size},
            "ranks": [{"rank": rank.rank, "layers": [rank.layer_start, rank.layer_stop],
                       "host_weight_bytes": rank.host_weight_bytes,
                       "resident_weight_bytes": rank.resident_weight_bytes,
                       "kv_capacity_bytes": kv,
                       "total_planned_bytes": rank.host_weight_bytes + kv,
                       "kv_layers": list(rank.kv_layer_ids)}
                      for rank, kv in zip(ranks, kv_bytes)],
        }, indent=2), flush=True)
        return
    if args.mode == "single" and "WORLD_SIZE" in os.environ:
        parser.error("single mode requires a plain Python process")
    if args.mode == "pp2" and os.environ.get("LOCAL_RANK") not in ("0", "1"):
        parser.error("pp2 requires torchrun --nproc_per_node=2")
    if args.mode == "pp2":
        dist.init_process_group("gloo", init_method="env://",
                                timeout=timedelta(seconds=10))
    rank_id = dist.get_rank() if args.mode == "pp2" else 0
    rank = ranks[rank_id]
    control = CrossNodeEdge("pp_control", 0, 1, "local", "local")
    forward = CrossNodeEdge("pp", 0, 1, "local", "local")
    backward = CrossNodeEdge("pp_result", 1, 0, "local", "local")
    transport = GlooActivationTransport((control, forward, backward)) if args.mode == "pp2" else None
    try:
        resident = Resident(load_rank_weight_tensors(args.checkpoint, plan, rank))
        with PagedKVRuntime(
            layer_count=rank.layer_stop - rank.layer_start,
            num_query_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            page_count=args.page_count, page_size=args.page_size,
            dtype=torch.bfloat16, device="cpu", allow_reference=True,
        ) as manager:
            executor = Llama31DecodeExecutor(
                config, resident, kv_cache=SimpleNamespace(sequence_length=lambda: 0),
                top_k=args.top_k,
            )
            try:
                with torch.inference_mode():
                    if rank_id == 1:
                        serve_gloo_pp_batch_rank(
                            transport, control, forward, backward,
                            rank, plan, executor, resident, manager,
                        )
                    else:
                        runtime = (GlooPPBatchRuntime(
                            transport, control, forward, backward,
                            rank, plan, executor, resident, manager,
                        ) if args.mode == "pp2" else LocalBatchRuntime(plan, resident))
                        scheduler = ContinuousBatchScheduler(
                            manager, executor, runtime, max_queued=args.max_queued,
                            max_active=args.max_active,
                            prefill_chunk_tokens=args.prefill_chunk_tokens,
                            max_batch_size=args.max_batch_size,
                        )
                        server = None
                        try:
                            tokenizer = AutoTokenizer.from_pretrained(
                                args.checkpoint, local_files_only=True,
                            )
                            server = make_http_server(
                                StreamingBatchService(scheduler, tokenizer),
                                host=args.host, port=args.port,
                            )
                            print("CPU {} SSE listening on {}:{}".format(
                                args.mode, args.host, server.server_port,
                            ), flush=True)
                            server.serve_forever()
                        except KeyboardInterrupt:
                            pass
                        finally:
                            if server is not None:
                                server.server_close()
                            scheduler.close()
            finally:
                executor.close()
    finally:
        if args.mode == "pp2":
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
