"""Read-only Slurm ownership and exclusion checks for a local GPU inventory."""

import os
from pathlib import Path
import re
import stat
import subprocess

from .release_d2_evidence import demand
from .practical_device import uuid_ok


_NUMBER = r"(?:0|[1-9][0-9]*)"
_NAME = r"[A-Za-z0-9_.-]+"


def _query(*args):
    return subprocess.check_output(list(args), text=True, timeout=6, stderr=subprocess.STDOUT)


def _field(text, name, *, optional=False):
    matches = re.findall(r"(?<!\S)" + re.escape(name) + r"=(\S*)", text)
    if optional and not matches:
        return None
    demand(len(matches) == 1, "missing or ambiguous Slurm " + name)
    return matches[0]


def allocation(env):
    job = env.get("SLURM_JOB_ID", "")
    step = env.get("SLURM_STEP_GPUS", env.get("SLURM_JOB_GPUS", ""))
    visible = env.get("CUDA_VISIBLE_DEVICES", "")
    demand(re.fullmatch(r"[1-9][0-9]*", job) and re.fullmatch(_NUMBER, step)
           and env.get("SLURM_JOB_GPUS", step) == step and (visible in ("0", step) or uuid_ok(visible))
           and env.get("NVIDIA_VISIBLE_DEVICES") not in ("void", "none", ""),
           "need single scheduled GPU and its original visible ordinal")
    return job, step


def _numbers(expression):
    """Expand a bounded list of explicit indices or ascending ranges."""
    result = []
    for part in expression.split(","):
        pair = part.split("-")
        demand(len(pair) in (1, 2) and all(re.fullmatch(_NUMBER, s) for s in pair),
               "invalid GRES index")
        lo, hi = int(pair[0]), int(pair[-1])
        demand(lo <= hi and len(result) + hi-lo+1 <= 65536, "invalid GRES range")
        result.extend(range(lo, hi+1))
    demand(len(result) == len(set(result)), "duplicate GRES index")
    return result


def _includes_host(nodes, host):
    if nodes.upper() == "ALL":
        return True
    demand(nodes.upper() not in ("NONE", "UNKNOWN", "DEFAULT"), "unclear Slurm nodes")
    if re.fullmatch(_NAME, nodes):
        names = [nodes]
    else:
        demand(re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_.,\[\]-]*", nodes), "unclear Slurm nodes")
        names = _query("scontrol", "show", "hostnames", nodes).splitlines()
        demand(names and all(re.fullmatch(_NAME, name) for name in names), "unclear Slurm host list")
    # Do not silently skip a reservation or config record using a different
    # spelling of our own hostname.
    demand(all(n == host or n.split(".")[0].lower() != host.split(".")[0].lower() for n in names),
           "ambiguous Slurm host alias")
    return host in names


def _file_order(text, host, kind):
    minors = []
    for raw in text.splitlines():
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        fields = {}
        for part in line.split():
            key, _, value = part.partition("=")
            key = key.lower()
            demand(key and value and key not in fields, "ambiguous gres.conf entry")
            fields[key] = value
        if "nodename" in fields and not _includes_host(fields["nodename"], host):
            continue
        if fields.get("name", "").lower() != "gpu":
            # An AutoDetect-only configuration cannot establish IDX order.
            demand("name" in fields or "autodetect" in fields, "unsupported gres.conf directive")
            continue
        demand(fields.get("type", kind) == kind and "multiplefiles" not in fields,
               "mixed or unsupported GPU types, configure gres_minors explicitly")
        match = re.fullmatch(r"/dev/nvidia(?:([0-9]+)|\[([0-9,-]+)\])", fields.get("file", ""))
        demand(match, "unknown GPU file pattern, provide ordered gres_minors")
        numbers = _numbers(match[1] or match[2])
        demand(fields.get("count", str(len(numbers))) == str(len(numbers)), "GPU file count mismatch")
        minors.extend(map(str, numbers))
    return minors


def _order(env, site, host):
    demand(isinstance(host, str) and re.fullmatch(_NAME, host)
           and site.get("node", host) == host, "wrong Slurm node")
    kind = site.get("gres_type")
    demand(isinstance(kind, str) and re.fullmatch(_NAME, kind), "configure Slurm gres_type")
    order = site.get("gres_minors")
    path = site.get("gres_conf")
    if order is not None:
        demand(path is None and type(order) in (tuple, list), "provide only one GRES ordering")
        order = [str(v) for v in order]
    else:
        if path is None and env.get("SLURM_CONF"):
            path = Path(env["SLURM_CONF"]).with_name("gres.conf")
        demand(path, "cannot determine Slurm GRES order; provide gres_conf or ordered gres_minors")
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError("cannot read gres.conf; provide gres_conf or ordered gres_minors") from exc
        order = _file_order(text, host, kind)
    demand(order and len(set(order)) == len(order) and all(re.fullmatch(_NUMBER, m) for m in order),
           "unknown or duplicate GRES order; provide gres_conf or ordered gres_minors")
    return order


def _device(inventory, minor):
    demand(minor in inventory and inventory[minor]["minor"] == minor, "missing assigned GPU minor")
    node = Path("/dev/nvidia"+minor).stat()
    demand(stat.S_ISCHR(node.st_mode) and os.minor(node.st_rdev) == int(minor),
           "wrong GPU device file")
    return inventory[minor]


def _job(job, host, kind):
    info = _query("scontrol", "show", "job", "-d", job)
    demand(_field(info,"JobId") == job and _field(info,"JobState") == "RUNNING"
           and _field(info,"NodeList") == host and _field(info,"NumNodes") == "1",
           "wrong Slurm job, state or node")
    lines = [line for line in info.splitlines() if line.lstrip().startswith("Nodes=")]
    demand(len(lines)==1 and _field(info,"Nodes")==host, "ambiguous Slurm allocation")
    gres = _field(lines[0], "GRES")
    demand(_field(info,"GRES")==gres, "ambiguous GPU assignment")
    if gres == "(null)":
        return info, gres, []
    match = re.fullmatch(r"gpu:(?:" + re.escape(kind) + r":)?([1-9][0-9]*)\(IDX:([0-9,-]+)\)", gres)
    demand(match, "unclear GPU assignment")
    indices = _numbers(match[2])
    demand(len(indices)==int(match[1]), "GPU assignment count mismatch")
    return info, gres, indices


def assigned(env, site, inventory, host, readings=None, observations=None):
    """Bind the scheduler's sole IDX to the device file and physical identity."""
    job, step = allocation(env)
    order = _order(env, site, host)
    partition = site.get("partition")
    demand(partition and env.get("SLURM_JOB_PARTITION")==partition, "wrong Slurm partition")
    info, gres, indices = _job(job, host, site["gres_type"])
    demand(_field(info,"Partition")==partition and
           re.fullmatch(r"[^()\s]+\("+str(os.getuid())+r"\)", _field(info,"UserId")),
           "wrong Slurm partition or owner")
    account = _field(info, "Account", optional=True)
    demand(site.get("account", account)==account and env.get("SLURM_JOB_ACCOUNT", account)==account,
           "wrong Slurm account")
    demand(indices == [int(step)] and int(step) < len(order), "not a dedicated single GRES assignment")
    minor = order[int(step)]
    card = _device(inventory,minor)
    visible = env["CUDA_VISIBLE_DEVICES"]
    demand(visible.isdecimal() or visible == card["uuid"], "Slurm visible UUID differs from GRES")
    check_placements(readings,order,host,site["gres_type"],observations)
    return dict(card, job=job, partition=partition, account=account,
                node=host, step_gpu=step, gres=gres, minor=minor)


def _reserved(host):
    text = _query("scontrol", "show", "reservation", "-o").strip()
    if text == "No reservations in the system":
        return False
    demand(text, "missing reservation data")
    for line in text.splitlines():
        demand(_field(line,"ReservationName"), "missing reservation name")
        if _includes_host(_field(line,"Nodes"), host):
            return True
    return False


def _allocated_count(host):
    text = _query("scontrol", "show", "node", host, "-o")
    demand(_field(text, "NodeName") == host and _field(text, "State") in ("IDLE", "MIXED", "ALLOCATED"),
           "wrong or unavailable Slurm node")
    tres = _field(text, "AllocTRES")
    if not tres:
        return 0
    counts = {}
    for item in tres.split(","):
        key, _, value = item.partition("=")
        demand(key and value and key not in counts, "unclear allocated resources")
        counts[key] = value
    total = counts.get("gres/gpu", "0")
    demand(re.fullmatch(_NUMBER,total), "unknown allocated GPU count")
    typed = [v for k,v in counts.items() if k.startswith("gres/gpu:")]
    demand(not typed or (all(re.fullmatch(_NUMBER,v) for v in typed) and sum(map(int,typed))==int(total)),
           "ambiguous typed GPU total")
    return int(total)


def check_placements(readings, order, host, kind, observations, grants=None):
    """Never infer a new IDX ordering from workloads. Reject contradictory live evidence."""
    if not readings or not any(r["pids"] for r in readings.values()):
        return
    lines = _query("scontrol","listpids").splitlines()
    demand(lines and lines[0].split()[:2]==["PID","JOBID"], "unknown local Slurm process listing")
    jobs = {}
    for line in lines[1:]:
        parts = line.split()
        demand(len(parts)>=2 and parts[0].isdecimal() and parts[1].isdecimal()
               and int(parts[0]) not in jobs, "ambiguous local Slurm process identity")
        jobs[int(parts[0])] = parts[1]
    actual = {}
    for minor, row in readings.items():
        for pid in row["pids"]:
            if pid in jobs:
                actual.setdefault(jobs[pid],set()).add(minor)
    for job, seen in actual.items():
        if grants is None:
            _,_,indices = _job(job,host,kind)
            demand(all(i<len(order) for i in indices),"unexpected GRES index")
            expected = {order[i] for i in indices}
        else:
            demand(job in grants, "Slurm process missing from allocation snapshot")
            expected = grants[job]
        if observations is not None:
            observations.append(dict(job=job,assigned_minors=sorted(expected),observed_minors=sorted(seen),
                                     consistent=seen <= expected))
        demand(seen <= expected, "Slurm process placement disagrees with GRES order")


def blocked_minors(site, inventory, host, readings=None, observations=None):
    """Exclude every allocation across partitions, even jobs owned by this user."""
    order = _order(os.environ, site, host)
    all_minors = set(inventory)
    try:
        for minor in order:
            _device(inventory,minor)
        if _reserved(host):
            return all_minors
        jobs = _query("squeue", "--local", "--all", "--array", "--noheader",
                      "--nodelist="+host, "--states=all", "--format=%i|%T")
        held = set()
        grants = {}
        for row in jobs.splitlines():
            job, state = row.strip().split("|")
            if state == "PENDING":
                continue
            demand(state=="RUNNING" and re.fullmatch(r"[1-9][0-9]*",job), "unclear active job")
            _, _, indices = _job(job, host, site["gres_type"])
            grants[job] = set()
            for index in indices:
                demand(index < len(order) and order[index] not in held, "ambiguous GPU ownership")
                held.add(order[index])
                grants[job].add(order[index])
        # Private/hidden jobs or a changing queue must not make a GPU look free.
        if _allocated_count(host) != len(held):
            return all_minors
        check_placements(readings,order,host,site["gres_type"],observations,grants)
        return (all_minors - set(order)) | held
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        if observations is not None:
            observations.append(dict(blocked=True,reason=str(error)))
        return all_minors


def reservation_evidence(env, binding):
    """Optional accounting for legacy reports, never used to assign a GPU."""
    if not env.get("SLURM_JOB_ID") or (binding and binding.get("mode") != "slurm"):
        return {"scheduler":None}, False
    slurm = {
        "job_id": env.get("SLURM_JOB_ID"),
        "step_id": env.get("SLURM_STEP_ID"),
        "job_gpus": env.get("SLURM_JOB_GPUS"),
        "step_gpus": env.get("SLURM_STEP_GPUS"),
        "tres_per_node": env.get("SLURM_TRES_PER_NODE"),
        "job_gres": env.get("SLURM_JOB_GRES"),
        "account": env.get("SLURM_JOB_ACCOUNT"),
        "partition": env.get("SLURM_JOB_PARTITION"),
        "node_list": env.get("SLURM_JOB_NODELIST"),
    }
    gpu_allocation = any(
        slurm.get(name)
        for name in ("job_gpus", "step_gpus", "tres_per_node", "job_gres")
    )
    return {"scheduler": "slurm", **slurm}, gpu_allocation
