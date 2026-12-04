#!/usr/bin/env python3
"""Replay frozen token IDs through the existing /v1/generate SSE scheduler."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener


def replay_one(url, sample, request_id, *, seed, max_new_tokens, eos_ids,
               timeout, cancel_after_first):
    body = json.dumps({"request_id": request_id,
                       "prompt_tokens": sample["input_ids"],
                       "sampling": {"top_k": 1, "max_new_tokens": max_new_tokens},
                       "eos_token_ids": eos_ids, "seed": seed}).encode("utf-8")
    if len(body) > 65536:
        return {"sample_id": sample["id"], "status": "blocked_request_body_limit",
                "request_bytes": len(body)}
    started = time.perf_counter()
    request = Request(url, body, {"Content-Type": "application/json"}, method="POST")
    tokens, first_at, last_at, status = [], None, None, "missing_terminal_event"
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            event = None
            for raw in response:
                line = raw.decode("utf-8").strip()
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "token":
                        now = time.perf_counter()
                        first_at = first_at or now
                        last_at = now
                        tokens.append(int(data["token_id"]))
                        if cancel_after_first:
                            status = "client_disconnect_after_first_token"
                            break
                    elif event == "done":
                        status = data["status"]
                    elif event == "error":
                        status = "server_error: " + data["error"]
    except Exception as error:
        status = "transport_error: " + str(error)
    ended = time.perf_counter()
    return {"sample_id": sample["id"], "request_id": request_id,
            "status": status, "token_ids": tokens, "actual_new_tokens": len(tokens),
            "client_ttft_seconds": None if first_at is None else first_at - started,
            "client_generation_seconds": ended - started,
            "client_tpot_seconds": (None if len(tokens) < 2 or last_at <= first_at
                                    else (last_at - first_at) / (len(tokens) - 1)),
            "scope": "client_http_sse_delivery"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/generate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-requests", type=int, default=0,
                        help="0 replays every admitted sample")
    parser.add_argument("--eos-ids", default="")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--arrival-gap-ms", type=int, default=100)
    parser.add_argument("--cancel-every", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)
    if (args.max_new_tokens < 1 or args.arrival_gap_ms < 0 or args.cancel_every < 0
            or args.max_requests < 0):
        parser.error("generation length and arrival controls are invalid")
    samples = [json.loads(line) for line in args.samples.read_text(encoding="utf-8").split("\n")
               if line.strip()]
    ready = [item for item in samples if item.get("admission") == "ready"]
    if args.max_requests:
        ready = ready[:args.max_requests]
    eos_ids = [int(part) for part in args.eos_ids.split(",") if part]
    results = []
    with ThreadPoolExecutor(max_workers=min(32, max(1, len(ready)))) as pool:
        futures = []
        for index, sample in enumerate(ready, 1):
            futures.append(pool.submit(replay_one, args.url, sample, index,
                                       seed=args.seed, max_new_tokens=args.max_new_tokens,
                                       eos_ids=eos_ids, timeout=args.timeout,
                                       cancel_after_first=(args.cancel_every > 0
                                                           and index % args.cancel_every == 0)))
            time.sleep(args.arrival_gap_ms / 1000)
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item.get("request_id", 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n"
                                   for item in results), encoding="utf-8")
    summary = {"submitted": len(ready), "over_budget": len(samples) - len(ready),
               "completed": sum(item["status"] == "finished" for item in results),
               "cancelled_by_client": sum(item["status"] == "client_disconnect_after_first_token"
                                          for item in results),
               "errors": sum(item["status"].startswith(("server_error", "transport_error",
                                                          "blocked", "missing")) for item in results),
               "actual_new_tokens": sum(item.get("actual_new_tokens", 0) for item in results),
               "scope": "client_http_sse_delivery"}
    print(json.dumps(summary))
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
