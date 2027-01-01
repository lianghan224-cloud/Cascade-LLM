"""Join the foreground launcher's lifetime and physical device samples to each actor."""
import json
import math

from .practical_bench import read, require, sha
from .practical_device import COMPUTE_MODES, HEARTBEAT_SECONDS


def check_window(start, end, timestamps):
    """Include both endpoints. One middle sample cannot cover a long-running process."""
    require(timestamps and all(type(t) in (int, float) and math.isfinite(t)
                               for t in (start, end, *timestamps))
            and start < end and start <= timestamps[0] and timestamps[-1] <= end
            and all(a < b for a,b in zip(timestamps,timestamps[1:]))
            and all(b-a < HEARTBEAT_SECONDS for a,b in zip([start,*timestamps],[*timestamps,end])),
            "incomplete or out-of-order monitor window")


def supervised(folder, label, binding, physical, *, actors=None):
    """Direct HF/Native processes or sequential D3 children of the recorded group leader."""
    record = read(folder/(label+"-launch.json"))
    parent, start, end = record["pid"], record["start"], record["end"]
    expires = binding["authorization"].get("expires_at")
    require(record["label"] == label and record["completed"] is True and type(parent) is int and parent > 0 and record["exit_code"] == 0
            and record["session_id"] == binding["session_id"] and read(folder/"binding.json") == binding
            and binding["issued_at"] <= start < end and (expires is None or end < expires)
            and record["log_sha256"] == sha(folder/(label+".log")), "foreign, expired or failed launch")
    if actors is None:
        actors = [record]
    allowed = {}
    prior = start
    for row in actors:
        pid = row["pid"]
        require(type(pid) is int and pid > 0 and pid not in allowed
                and prior <= row["start"] < row["end"] <= end, "reused or overlapping process")
        prior = row["end"]
        allowed[pid] = dict(pid=pid, start=row["start"], end=prior, active_samples=0)
    require(allowed, "no monitored actors")
    times = []
    with (folder/"live.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            sample = json.loads(line)
            if sample.get("root") != parent:
                continue
            when = sample["at"]
            since = sample["sample_start"]
            reading = sample["reading"]
            pids = reading["pids"]
            require(type(pids) is list and all(type(pid) is int and pid > 0 for pid in pids)
                    and len(set(pids)) == len(pids) and reading.get("compute_mode") in COMPUTE_MODES,
                    "invalid process list or compute mode")
            require(sample["uuid"] == binding["uuid"] and sample["minor"] == binding["minor"]
                    and start <= since <= when <= end and when-since < HEARTBEAT_SECONDS
                    and reading["sm"] == binding["sm"] and 0 <= reading["util"] <= 100
                    and binding["limits"]["min_free_mib"] <= reading["free"] <= reading["total"]
                    and reading["total"] == physical["nvidia_smi_mib"],
                    "device, pressure or monitor time changed")
            times.append(when)
            for pid in pids:
                actor = allowed.get(pid)
                require(actor and actor["start"] <= when and since <= actor["end"],
                        "foreign process or window conflict")
                actor.setdefault("first",when)
                actor["last"] = when
                actor["active_samples"] += 1
    check_window(start,end,times)
    require(all(row["active_samples"] for row in allowed.values()), "missing compute process")
    return record, list(allowed.values())
