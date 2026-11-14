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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--page-count", type=int, default=32)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        parser.error("launch with torchrun --standalone --nproc_per_node=2")
    if min(args.page_count, args.page_size, args.top_k) < 1 or not 0 <= args.port <= 65535:
        parser.error("page sizes, top-k and port are invalid")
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
    ranks = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))
    if any(rank.host_weight_bytes > 128 * 1024 * 1024 for rank in ranks):
        parser.error("CPU Gloo PP fixture is limited to 128 MiB per rank")
    dist.init_process_group("gloo", init_method="env://",
                            timeout=timedelta(seconds=30))
    rank_id = dist.get_rank()
    rank = ranks[rank_id]
    control = CrossNodeEdge("pp_control", 0, 1, "local", "local")
    forward = CrossNodeEdge("pp", 0, 1, "local", "local")
    backward = CrossNodeEdge("pp_result", 1, 0, "local", "local")
    transport = GlooActivationTransport((control, forward, backward))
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
                        runtime = GlooPPBatchRuntime(
                            transport, control, forward, backward,
                            rank, plan, executor, resident, manager,
                        )
                        scheduler = ContinuousBatchScheduler(manager, executor, runtime)
                        server = None
                        try:
                            tokenizer = AutoTokenizer.from_pretrained(
                                args.checkpoint, local_files_only=True,
                            )
                            server = make_http_server(
                                StreamingBatchService(scheduler, tokenizer),
                                host=args.host, port=args.port,
                            )
                            print("CPU Gloo PP SSE listening on {}:{}".format(
                                args.host, server.server_port,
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
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
