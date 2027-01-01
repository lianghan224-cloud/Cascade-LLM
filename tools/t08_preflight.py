"""Admit a pending campaign before launching its first actor.

No probing or activation of a device here. Each bound launch must still
pass the live host, idle-device, post-bind memory and exit checks.
"""
from pathlib import Path
import shutil

from . import l40s_rental
from .practical_device import limits, require
from .practical_launch import load
from .t08_lease import EXIT_RESERVE, bind_topology
from .t08_plan import MIB, GIB, admit
from .t08_protocol import MODELS, PERFORMANCE
from .t08_study import timing_scene


def _zip_space(size, overhead):
    # Allow expansion of incompressible streams, ZIP64 directory and headers.
    return size + (size + 7) // 8 + overhead + MIB


def _export_inputs(root, files):
    raw = overhead = 0
    for name in files:
        raw += (root / name).stat().st_size
        overhead += 512 + 2 * len(name.encode("utf8"))
    return raw, overhead


def check_export(root, files, path):
    """Recheck the actual uncompressed members on the destination filesystem."""
    size, overhead = _export_inputs(root, files)
    require(shutil.disk_usage(path.parent).free > _zip_space(size, overhead),
            "insufficient export space on destination")


def _existing(root):
    # A resumed export includes the sealed prefix, never partial attempts.
    files = {p.name for p in root.glob("*.json") if p.is_file()}
    for cert in root.glob("*.certificate.json"):
        files.update(load(cert)["files"])
    return _export_inputs(root, files)


def _storage(job, config, timed):
    """Budget raw tensor storage and a separate trace/metadata allowance."""
    work = job["work"]
    users = work["requests"]
    tokens = sum(len(r["prompt"]) + r["max_new_tokens"] - 1 for r in users)
    outputs = sum(r["max_new_tokens"] for r in users)
    layers = config["num_hidden_layers"]
    stages = len(job["ranks"])
    vocab = config["vocab_size"]
    # Both ends of each BF16 stage boundary and FP32 logits on projected rows.
    # HF saves both full teacher and free trajectories, including prefill.
    candidate_logits = 0
    if timed:
        trials = PERFORMANCE["warmups"] + PERFORMANCE["repetitions"]
        tensors = 0
        metadata = trials * outputs * stages * 65536
    elif job["actor"] == "hf":
        tensors = 2 * tokens * vocab * 4
        metadata = 2 * outputs * layers * 512
    else:
        projected = tokens if work["diagnostic"] else outputs
        candidate_logits = 4 * projected * vocab
        tensors = candidate_logits + 4 * tokens * config["hidden_size"] * (stages - 1)
        # One per-owner, per-layer trace allowance per scheduled slice. Include
        # rank logs, serialized tensor headers and service receipts separately.
        visits = sum(job["expected"]["widths"])
        metadata = visits * (layers * 32768 + stages * 65536)
    # Allow per-process control files, monitor samples and repeated plan data.
    processes = len(job["topology"]["ranks"])
    metadata += (processes + 1) * (MIB + job["seconds"] * 4096)
    return tensors, metadata, candidate_logits


def check_group(args, profile, panel, grant):
    """Peak RAM and per-device demand are sequential maxima, storage accumulates."""
    return _group(args, profile, panel, grant, l40s_rental.host_resources(), {})


def _group(args, profile, panel, grant, observed, retained_disk):
    scene = timing_scene(profile)
    budget = limits(grant["limits"])
    require(budget["min_start_free_mib"] >= 43008, "insufficient start reserve")
    card = (budget["min_start_free_mib"] - budget["min_free_mib"]) * MIB
    host = grant["authorization"]["host_memory_mib"] * MIB
    out = args.out
    volume = out.stat().st_dev
    free = shutil.disk_usage(out).free - retained_disk.get(volume, 0)
    existing, overhead = _existing(out)
    raw = peak = disk_at_start = 0
    actors = []
    require(panel and all(jobs and jobs[0]["actor"] == "hf" for jobs in panel),
            "pending panel lacks independent reference")
    for jobs in panel:
        config = jobs[0]["reference_manifest"]["config"]
        timed = None
        if scene is not None and scene == jobs[0]["scene"]:
            # Review launches the last ordinary serving actor with observation
            # disabled. It reuses that exact budget but adds timing receipts.
            timed = next((j for j in reversed(jobs) if j["actor"] in ("single", "pp")
                          and j["role"] == "free-ordinary"), None)
            require(timed is not None, "missing timed actor")
        retained = logits = 0
        queue = [(job, False) for job in jobs]
        if timed is not None:
            queue.append((timed, True))
        for job, service in queue:
            ranks = job["topology"]["ranks"]
            require(ranks in (grant["ranks"], grant["ranks"][:1]), "actor exceeds assigned ranks")
            topology = bind_topology(dict(grant, ranks=ranks), job)
            need = job["resources"]
            disk_at_start = max(disk_at_start, raw + need["disk_exclusive"] + 1)
            actor = "service" if service else job["actor"]
            held = logits if service else 0
            peak = max(peak, need["available"] + held)
            if service:
                # Retain the whole-scene live-set check independently of the
                # absolute free-memory floor checked at every launch.
                live = (need["private_bytes"] + need["shared_bytes"] + need["control_bytes"]
                        + (4 * len(job["ranks"]) + 4) * GIB + retained)
                peak = max(peak, live)
                require(min(observed["available"], observed["capacity"], host) >= live,
                        "insufficient host memory for service with numerical evidence")
            try:
                # Dropping captures before service does not guarantee the
                # allocator has returned their storage to the OS. Project the
                # same free-byte check as check_host without charging it twice
                # against the later, independently observed live snapshot.
                projected = dict(observed, available=observed["available"] - held)
                admit(need, projected, free - raw, [card] * len(topology["ranks"]), host)
            except ValueError as exc:
                raise ValueError(f'{job["scene"]}/{actor}/{job["role"]}: {exc}') from exc
            tensors, metadata, candidate_logits = _storage(job, config, service)
            logits += candidate_logits
            retained += tensors + metadata
            raw += tensors + metadata
            actors.append(dict(scene=job["scene"], actor=actor, role=job["role"],
                               devices=dict(zip(ranks, need["device_bytes"], strict=True)),
                               seconds=job["seconds"], available=need["available"],
                               capacity=need["capacity"], memlock=need["memlock"], cpu=need["cpu"],
                               unreclaimed_logits_bytes=held,
                               raw_bytes=tensors + metadata))
        # Numerical review retains a complete scene across all reference and
        # candidate roles. Loading and comparing rows may coexist with copies.
        require(min(observed["available"], observed["capacity"], host) >= 2 * retained + 4 * GIB,
                "insufficient host memory for whole-scene numerical replay")
        peak = max(peak, 2 * retained + 4 * GIB)
    # Pending metadata already includes per-record allowances. Charge it again
    # inside the uncompressed ZIP allowance along with the sealed prefix.
    archive = _zip_space(existing + raw, overhead + GIB)
    path = getattr(args, "destination", None) or out.with_suffix(".evidence.zip")
    destination = Path(path).parent
    dest_volume = destination.stat().st_dev
    same_volume = dest_volume == volume
    require(free > raw + (archive if same_volume else 0)
            and shutil.disk_usage(destination).free - retained_disk.get(dest_volume, 0) > archive,
            "insufficient group evidence or export space")
    return dict(actors=actors, run_start_bytes=disk_at_start, planned_raw_bytes=raw, export_bytes=archive,
                raw_volume=volume, export_volume=dest_volume, peak_available_bytes=peak,
                same_volume=same_volume, qualification=False)


def check_sequence(groups, *, cleanup_seconds, now, deadline):
    """First short diagnostic reservation. No worker or GPU access in this calculation."""
    require(type(cleanup_seconds) is int and cleanup_seconds > 0 and type(deadline) is int
            and 1 <= len(groups) <= 2, "expected a bounded one- or two-family reservation")
    observed = l40s_rental.host_resources()
    retained_disk, stages, seen = {}, [], set()
    held = elapsed = peak = 0
    for args, profile, panel, grant in groups:
        name = profile["model"]
        require(name in MODELS and name not in seen, "duplicate or unknown family")
        seen.add(name)
        first = groups[0][3]
        require(all(grant[k] == first[k] for k in ("node", "devices", "ranks"))
                and len(grant["devices"]) == len(grant["ranks"]) == 1 and grant["mode"] == "pipeline",
                "one physical rental and one ordered rank for the whole reservation")
        auth = grant["authorization"]
        require(type(grant["seconds"]) is int and grant["seconds"] > EXIT_RESERVE
                and auth["starts_at"] <= now < auth["expires_at"], "invalid task window")
        # A replay can retain two whole copies in the controller allocator.
        # Charge previous evidence against live bytes, not the physical RAM floor.
        available = min(observed["available"], observed["capacity"], auth["host_memory_mib"] * MIB)
        row = _group(args, profile, panel, grant, dict(observed, available=available-held), retained_disk)
        duration = sum(a["seconds"] for a in row["actors"]) + cleanup_seconds
        elapsed += duration
        require(now + elapsed + EXIT_RESERVE < min(deadline, auth["expires_at"]),
                "reservation does not cover all stages, cleanup and exit")
        for volume, size in ((row["raw_volume"], row["planned_raw_bytes"]),
                             (row["export_volume"], row["export_bytes"])):
            retained_disk[volume] = retained_disk.get(volume, 0) + size
        peak = max(peak, held + row["peak_available_bytes"])
        stages.append(dict(row, model=name, prior_retained_host_bytes=held,
                           cumulative_disk_bytes=dict(retained_disk), stage_seconds=duration,
                           elapsed_seconds=elapsed))
        held += 2 * row["planned_raw_bytes"]
    return dict(stages=stages, cumulative_disk_bytes=retained_disk, peak_available_bytes=peak,
                cleanup_seconds_per_family=cleanup_seconds, exit_reserve_seconds=EXIT_RESERVE,
                total_seconds=elapsed + EXIT_RESERVE, qualification=False)
