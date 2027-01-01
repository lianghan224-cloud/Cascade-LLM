"""Run the frozen C8 service's CPU-only plan on all 18 sealed SM89 entries.

The suite and checkpoint headers must have been staged already. This check
rebinds the suite, not the checkpoint contents. No service or CUDA allocation.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from .l40s_suite import MODELS, OLD, REQUIRED, verify
from .practical_bench import C8, checkout, read, require, save, sha

MIB = 1 << 20
CONTROLS = {"page_count", "page_size", "max_active", "max_batch_size", "max_queued",
            "prefill_chunk_tokens", "gpu_weight_budget_mib", "pinned_budget_mib",
            "host_budget_mib", "safety_margin_mib", "slots", "prefetch_depth", "vocab_chunk_mib"}
# C8's compile_options("sm89") as passed to writer_identity, without loading NVRTC.
WRITER_OPTIONS = sha256(b"--gpu-architecture=compute_89\0--std=c++14\0--device-as-default-execution-space").hexdigest()


def arguments(entry, limits):
    # C8 predates service_arguments and uses its own name for --gather-sdpa.
    c, n = entry["limits"], entry["native"]
    require(entry["profile"] == OLD and entry["schema"] == "cascade.entry.v1"
            and entry["intent"] == "explicit_profile" and c.keys() == CONTROLS
            and all(type(v) is int and v >= int(k != "prefetch_depth") for k, v in c.items())
            and set(n) == {"sm", "max_context", "workspace_mib", "prefill_batch_tokens"}
            and n["sm"] == "sm89" and type(n["workspace_mib"]) is int and n["workspace_mib"] > 0
            and n["max_context"] == limits["max_context_tokens"]
            and n["prefill_batch_tokens"] == limits["max_batch_tokens"]
            and c["max_batch_size"] == limits["max_batch_requests"]
            and all(c[k] == limits[k] for k in ("page_count", "page_size", "prefill_chunk_tokens", "max_active")),
            "wrong C8 profile, SM or workload controls")
    args = [sys.executable, "-B", "-m", "tools.serve_native_varlen_research",
            "--research-sm", n["sm"], "--research-max-context", str(n["max_context"]),
            "--research-max-requests", str(c["max_batch_size"]),
            "--research-workspace-mib", str(n["workspace_mib"]), "--gather-sdpa",
            "--research-prefill-batch-tokens", str(n["prefill_batch_tokens"]), "--",
            "--checkpoint", entry["checkpoint"], "--host", "127.0.0.1", "--port", "0", "--top-k", "1"]
    for key, value in sorted(c.items()):
        args.extend(("--"+key.replace("_", "-"), str(value)))
    return [*args, "--plan-only"]


def check(report, entry, family, layers):
    c, n = entry["limits"], entry["native"]
    route, ranks = report["native_phased_decode"], report["ranks"]
    width = c["max_batch_size"]
    require(report["mode"] == "single" and report["device"] == "cuda" and report["numerics"] == "native"
            and report["weight_mode"] == "pinned_staging" and report["checkpoint"] == entry["checkpoint"]
            and report["topology"] == dict(dp=1, pp=1, ep=1, tp=1)
            and len(ranks) == 1 and ranks[0]["rank"] == 0 and ranks[0]["layers"] == [0, layers]
            and route["model_type"] == family and route["phase_separated"] is True
            and route["decode"] == OLD and route["prefill"] == "gather_sdpa_prefill"
            and route["status"] == "experimental_not_device_qualified" and route["fallback"] is False
            and route["planned_writer"]["name"] == "native_cuda_kv"
            and route["planned_writer"]["options_sha256"] == WRITER_OPTIONS
            and route["lm_head"] == report["lm_head"] == ("resident" if
                ranks[0]["streaming_budget"]["gpu_resident_bytes"] >=
                ranks[0]["streaming_budget"]["host_load_temp_bytes"] else "streamed")
            and route["requested_max_batch_size"] == width and route["max_context"] == n["max_context"]
            and route["decode_widths"] == dict(min=1, max=width, policy="contiguous_research")
            and route["workspace_reserve_bytes"] == n["workspace_mib"]*MIB, "wrong C8 rank or Native route")
    require(all(report[k] == c[k] for k in ("slots", "prefetch_depth", "safety_margin_mib"))
            and all(report["scheduler"][k] == c[k] for k in
                    ("max_queued", "max_active", "prefill_chunk_tokens", "max_batch_size"))
            and all(report["kv"][k] == c[k] for k in ("page_count", "page_size")),
            "C8 scheduler or KV controls changed")
    b = ranks[0]["streaming_budget"]
    require(all(type(v) is int and v >= 0 for v in b.values())
            and b["host_total_bytes"] == b["host_pageable_bytes"] + b["host_pinned_bytes"] + b["host_load_temp_bytes"]
            and 0 < b["host_total_bytes"] <= c["host_budget_mib"]*MIB
            and 0 < b["host_pinned_bytes"] <= c["pinned_budget_mib"]*MIB
            and b["gpu_weight_bytes"] == b["gpu_resident_bytes"] + b["gpu_transfer_slots_bytes"] + b["gpu_workspace_bytes"]
            and 0 < b["gpu_weight_bytes"] <= c["gpu_weight_budget_mib"]*MIB
            and b["gpu_kv_bytes"] == ranks[0]["kv_capacity_bytes"] > 0
            and b["gpu_total_bytes"] > b["gpu_weight_bytes"] + b["gpu_kv_bytes"] + b["gpu_activation_bytes"]
                + (n["workspace_mib"] + c["safety_margin_mib"])*MIB, "C8 budget mismatch")


def run(inputs, digest, c8):
    require(Path.cwd().resolve() == Path(__file__).resolve().parents[1] != c8, "start from candidate checkout")
    version = checkout(c8)
    require(version[0] == C8, "wrong C8 revision")
    verify(inputs, digest)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("PYTHONPATH", "PYTHONSAFEPATH"):
        env.pop(key, None)
    panels = {}
    for model, family in MODELS.items():
        for scene in sorted(REQUIRED):
            name = model+"/"+scene
            root = inputs/name
            entry = read(root/"c8-entry.json")
            argv = arguments(entry, read(root/"case.json")["limits"])
            checkpoint = Path(entry["checkpoint"])
            require(checkpoint.is_absolute() and checkpoint == checkpoint.resolve(strict=True), "wrong checkpoint root")
            config = read(checkpoint/"config.json")
            require(config["model_type"] == family, "wrong C8 model family")
            process = subprocess.run(argv, cwd=c8, env=env, capture_output=True, timeout=120)
            if process.returncode:
                raise RuntimeError(f"C8 {name} exited {process.returncode}: "+process.stderr.decode(errors="replace")[-2048:])
            report = json.loads(process.stdout)
            check(report, entry, family, config["num_hidden_layers"])
            panels[name] = dict(argv=argv, entry_sha256=sha(root/"c8-entry.json"),
                                checkpoint_sha256=entry["checkpoint_sha256"], service=report)
    verify(inputs, digest)
    require(len(panels) == 18 and checkout(c8) == version, "incomplete matrix or changed C8")
    return dict(schema="cascade.l40s.c8.v1", status="PASS", scope="PLAN_ONLY", qualification=False,
                sm="sm89", c8_version=version, cwd=str(c8), suite_sha256=digest, panels=panels)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("inputs", "c8", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    c8 = args.c8.resolve(strict=True)
    require(not args.out.exists() and not args.out.is_symlink()
            and not any(args.out.resolve().is_relative_to(p) for p in (c8, args.inputs.resolve())),
            "new JSON destination outside C8 and suite required")
    save(args.out, run(args.inputs, args.sha256, c8))


if __name__ == "__main__":
    main()
