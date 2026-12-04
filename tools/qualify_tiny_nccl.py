#!/usr/bin/env python3
"""Check rank-local NCCL PP frames and bounded group shutdown with tiny tensors."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from layer_streaming.cross_node import ActivationMessage, CrossNodeEdge, NCCLActivationTransport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inject-timeout", action="store_true",
                        help="Delay the first sender past the 30-second process-group timeout")
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world not in {2, 3, 4, 8} or local_rank >= torch.cuda.device_count():
        raise ValueError("requires 2, 3, 4 or 8 local GPUs")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    initialized = False
    result = {"rank": rank, "world_size": world, "device": local_rank,
              "backend": "nccl", "status": "failed", "steps": []}
    try:
        dist.init_process_group("nccl", timeout=timedelta(seconds=30))
        initialized = True
        edges = tuple(CrossNodeEdge("pp", i, i + 1, str(i), str(i + 1))
                      for i in range(world - 1))
        transport = NCCLActivationTransport(edges, device)
        if args.inject_timeout and rank == 0:
            time.sleep(45)
        for step in range(2):
            expected = torch.full((1, 2, 4), step + rank, dtype=torch.bfloat16,
                                  device=device)
            if rank:
                message = transport.receive(edges[rank - 1], step=step, microbatch=0)
                if (message.request_ids != (17,) or message.sequence != step
                        or not torch.equal(message.payload, expected)):
                    raise AssertionError("activation frame differs at rank {} step {}".format(rank, step))
            if rank < world - 1:
                payload = torch.full((1, 2, 4), step + rank + 1,
                                     dtype=torch.bfloat16, device=device)
                transport.send(edges[rank], ActivationMessage(
                    step, 0, step, (17,), payload))
            result["steps"].append({"step": step, "payload_elements": 8,
                                    "payload_bytes": 16})
        dist.barrier()
        result["status"] = "passed"
    finally:
        if initialized:
            dist.destroy_process_group()
        result["closed"] = not dist.is_initialized()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "rank-{}.json".format(rank)).write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
