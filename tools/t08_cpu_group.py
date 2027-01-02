"""Isolated CPU worker CLI. A multi-rank supervisor never imports the model stack."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
import uuid


def _unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON key")
    return result


def _json(path, data):
    with path.open("x", encoding="utf8") as handle:
        json.dump(data, handle, allow_nan=False, ensure_ascii=False, indent=2)


def _seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("expected a positive finite work lease")
    return value


def _layout(spec):
    unknown = set(spec) - {
        "checkpoint", "device", "devices", "layer_counts", "session", "output", "init_method",
        "requests", "cohort_sizes", "actions", "http", "rank_options", "options", "diagnostic", "capture_logits",
        "capture_activations", "observe", "local", "timing", "cpu_hold", "timeout_seconds",
        "startup_seconds", "idle_timeout_seconds", "wall_timeout_seconds", "page_count", "page_size",
        "max_active", "max_batch_size", "max_work_item_tokens", "prefill_chunk_tokens", "top_k",
        "max_context_tokens", "max_inflight", "max_queued",
    }
    if unknown:
        raise ValueError("unknown PP workload fields: " + ", ".join(sorted(unknown)))
    from tools.t08_protocol import logical_devices
    if type(spec["layer_counts"]) not in (list, tuple):
        raise ValueError("expected ordered pipeline layer counts")
    counts = tuple(spec["layer_counts"])
    if not counts or any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("expected nonempty ordered pipeline spans")
    device = spec.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("expected CPU or authorized CUDA")
    labels = logical_devices(spec)
    if any(type(spec.get(key, False)) is not bool for key in (
            "local", "diagnostic", "observe", "capture_logits", "capture_activations", "timing", "cpu_hold")):
        raise ValueError("PP mode switches require booleans")
    return tuple(zip(labels, counts))


def _reap(children):
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if spec.get("device", "cpu") != "cpu":
        parser.error("the CLI grants CPU execution only")
    topology = _layout(spec)
    out = Path(spec["output"])
    out.mkdir(exist_ok=True, parents=True)
    if args.rank is not None:
        from tools.t08_worker import run_rank
        return run_rank(spec, args.rank, device="cpu")
    spec.setdefault("session", uuid.uuid4().hex)
    if len(topology) == 1 or spec.get("local", False):
        from tools.t08_worker import run_rank
        return run_rank(spec, 0, device="cpu")
    rendezvous = out.resolve() / ("rendezvous-" + uuid.uuid4().hex)
    spec.setdefault("init_method", rendezvous.as_uri())
    resolved = out / "worker-spec.json"
    _json(resolved, spec)
    children = []
    started = monotonic()
    lease = _seconds(spec.get("wall_timeout_seconds", _seconds(spec.get("startup_seconds", 120)) +
                              _seconds(spec.get("http", {}).get("timeout_seconds", 60)) +
                              _seconds(spec.get("timeout_seconds", 30))))
    try:
        for rank in range(len(topology)):
            children.append(subprocess.Popen([sys.executable, "-B", "-I", str(Path(__file__).resolve().with_name("t08_worker.py")),
                             "--spec", str(resolved), "--rank", str(rank)]))
        while True:
            codes = [child.poll() for child in children]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError("pipeline worker exited prematurely")
            if all(code is not None for code in codes):
                return
            if monotonic() >= started + lease:
                raise TimeoutError("PP worker group exceeded wall budget")
            sleep(0.025)
    finally:
        _reap(children)
        _json(out / "group.json", dict(session=spec["session"], elapsed=monotonic() - started,
                                       workers=[dict(rank=i, pid=c.pid, exit=c.returncode)
                                                for i, c in enumerate(children)]))


if __name__ == "__main__":
    main()
