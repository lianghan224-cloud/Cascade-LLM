"""Invoke the same worker for each control. No executable is taken from a study file."""
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import current_thread, main_thread
import time
from uuid import uuid4

from .practical_device import require
from .practical_launch import digest, save
from .t08_protocol import load
from .t07_selection import digest as pin
from .t08_plan import check_host


def folder(root,job):
    return root/job["actor"]/job["role"]


def raw_dir(root,job):
    path=folder(root,job)
    return (path if job["mode"]=="cpu" else path/"session")/"run"


def service_template(base):
    from .t08_protocol import PERFORMANCE as perf
    role="free-ordinary"
    job=next(j for j in reversed(base) if j["role"]==role and j["actor"] in ("single","pp"))
    requests=job["case"]["requests"]
    work=job["work"]
    clients=[]
    require(len(requests) in perf["widths"],"invalid long protocol width")
    for r in requests:
        ids=r["prompt_ids"]
        n=len(r["forced_ids"])+1
        require(len(ids)==perf["prompt_tokens"] and n==perf["output_tokens"] and
                not r.get("admit_tick") and "cancel_tick" not in r,"wrong long protocol input/output")
        clients.append(dict(prompt=ids,max_new_tokens=n))
    spec=dict(work,http=dict(port=0,timeout_seconds=900,
              paired_prompts=[c["prompt"] for c in clients]),requests=[],actions=[],timing=True,cpu_hold=False,
              capture_activations=False,observe=False,capture_logits=False,diagnostic=False)
    return job["actor"],dict(job,scene="loopback",work=spec,clients=clients,actor="service")


def claim_session(path, job, seen):
    """The only sessionless actor is an isolated CPU reference."""
    cpu = job["mode"] == "cpu"
    if cpu and job["actor"] == "hf":
        require("session" not in job and "session" not in job["work"] and not any(
                (path / name).exists() for name in ("job.json", "session", "run")),
                "unexpected CPU reference session")
        return None
    source = path if cpu else path / "session"
    uid = load(source / "job.json")["session"]
    require(type(uid) is str and uid.strip() and uid not in seen, "duplicate or absent session")
    seen.add(uid)
    return uid


def reference(folder):
    import torch
    from .t08_reference import capture
    job=load(folder/"actor.json")
    raw,source=capture(Path(job["work"]["checkpoint"]),job["reference_case"],
                       manifest=job["reference_manifest"],sha256=job["reference_sha256"])
    save(folder/"hf.provenance.json",source)
    with (folder/"hf.pt").open("xb") as f:
        torch.save(raw,f)


def lease(args, profile, panel):
    if profile["device"]=="cpu":
        require(not args.permit,"CPU evidence never consumes a device grant")
        return dict(scope="CPU_ONLY",profile=pin(profile))
    from .t08_lease import authorize
    require(args.permit and args.kit and args.root,"missing authorized installation")
    grant=load(args.permit)
    topology=panel[0][-1]["topology"]
    require(grant["mode"]=="pipeline" and grant["ranks"]==topology["ranks"]
            and grant["devices"]==topology["devices"],"unauthorized group")
    authorize(grant,args.permit.parent,os.environ,time.time(),pin(panel))
    return grant


def _stop_cpu_group(child):
    """Keep the leader unreaped while stopping its entire private session."""
    if child.returncode is not None:
        return
    try:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        # The leader can exit before a rank which ignores TERM. Waiting
        # with WNOWAIT pins its process group ID through the last signal.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                state = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                return
            if state is not None:
                break
            time.sleep(.025)
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    finally:
        child.wait()


@contextmanager
def _cpu_session(command, log):
    """Own the child's new session even when the CPU controller is terminated.

    A signal raised inside Popen can lose the only child handle. Record it
    during creation and deliver it immediately after we have that handle.
    Only the main-thread CLI can own process-wide signal handlers.
    """
    handlers = {}
    child = None
    stopping = pending = False

    def interrupt(signum, frame):
        nonlocal pending
        if stopping or pending:
            return
        pending = True
        if child is not None:
            raise InterruptedError("CPU actor controller interrupted")

    try:
        if current_thread() is main_thread():
            for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
                handlers[sig] = signal.signal(sig, interrupt)
        if pending:
            raise InterruptedError("CPU controller interrupted before launch")
        child = subprocess.Popen(command, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        if pending:
            raise InterruptedError("CPU controller interrupted during launch")
        yield child
    finally:
        stopping = True
        try:
            if child is not None:
                _stop_cpu_group(child)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


@contextmanager
def narrowed_file(parent, value):
    """Own an exclusive, private file only for the lifetime of a scoped job."""
    import json
    path = parent / (".narrow-" + uuid4().hex + ".json")
    with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        try:
            info = os.fstat(stream.fileno())
            require(info.st_uid == os.geteuid() and info.st_mode & 0o777 == 0o600,
                    "temporary scope must be private to the current account")
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            yield path
        finally:
            path.unlink()
            require(not os.path.lexists(path), "narrowed file cleanup failed")


def launch(args, job, folder, grant):
    folder.mkdir(parents=True)
    save(folder/"actor.json",job)
    if job["mode"]=="pipeline":
        from .t08_lease import supervise
        require(pin(load(args.permit))==pin(grant) and type(grant["seconds"]) is type(job["seconds"]) is int
                and grant["seconds"]==job["seconds"] and
                grant["devices"]==job["topology"]["devices"] and
                job["topology"]["ranks"] in (grant["ranks"],grant["ranks"][:1]),"grant changed or broadened")
        restricted=dict(grant,ranks=job["topology"]["ranks"],plan_sha256=pin(job))
        with narrowed_file(args.permit.parent, restricted) as path:
            supervise(path,job,folder/"session",lambda auth:check_host(job,auth,folder),
                      campaign=(args.permit,grant))
        return
    require(job["mode"]=="cpu" and job["work"]["device"]=="cpu","unapproved device")
    cmd=[sys.executable,"-IB" if sys.flags.isolated else "-B","-m"]
    if job["actor"]=="hf":
        cmd+=["tools.t08_actors",str(folder)]
    else:
        save(folder/"job.json",dict(job["work"],output=str(folder/"run"),session=uuid4().hex))
        cmd+=["tools.t08_cpu_group","--spec",str(folder/"job.json")]
    with (folder/"run.log").open("xb") as log:
        with _cpu_session(cmd, log) as child:
            if "clients" in job:
                from .t08_client import collect
                root=folder/"run"
                expiry=time.monotonic()+job["work"]["timeout_seconds"]
                while not (root/"ready.json").is_file():
                    require(time.monotonic()<expiry and child.poll() is None,"service startup failed")
                    time.sleep(.05)
                collect(root,job["clients"],root/"client",expected=job["expected_tokens"])
            require(child.wait(timeout=job["seconds"])==0,"CPU actor failed, see "+str(folder/"run.log"))


def read(folder, job, *, authorized=None, manifest=None):
    from .t08_physical import verify
    from .t08_replay import inspect
    from .t08_score import extract
    import torch
    require(pin(load(folder/"actor.json"))==pin(job) and job.get("qualification") is False,"actor job changed")
    cpu=job["mode"]=="cpu"
    require((cpu and job["work"]["device"]=="cpu") or
            (job["mode"]=="pipeline" and job["work"]["device"]=="cuda" and authorized is not None),
            "missing protected actor authorization")
    base=folder if cpu else folder/"session"
    body=job["work"]
    case=job["case"]
    role=job["role"]
    layers=body["layer_counts"]
    actor=job["actor"]
    report=None if cpu else inspect(folder,job,authorized=authorized,manifest=manifest)
    if actor=="hf":
        from .t08_reference import verify as verify_source
        raw=torch.load(base/"hf.pt",weights_only=True,map_location="cpu")
        source=load(base/"hf.provenance.json")
        if not cpu:
            require(load(base/"hf.json")["provenance_sha256"]==digest(base/"hf.provenance.json"),
                    "missing trusted provenance")
        extra={}
        if job.get("offload"):
            from .t08_offload import verify as verify_source
            extra["gpu_budget_bytes"]=job["resources"]["device_bytes"][0]
        verify_source(raw,source,case,job["reference_manifest"],job["reference_sha256"],
                      device="cpu" if cpu else "cuda:0",**extra)
        return raw,source
    spec=load(base/"job.json")
    root=base/"run"
    if cpu:
        require(pin(spec)==pin(dict(body,output=spec["output"],session=spec["session"])) and
                type(spec["session"]) is str and spec["session"] and
                Path(spec["output"]).parts[-(3 if "clients" in job else 4):]==
                root.parts[-(3 if "clients" in job else 4):] and
                spec["session"]==load(root/"result.json")["session"],"unbound CPU actor")
        if "clients" in job:
            from .t08_client import validate
            from .t08_timing_trace import bind_service
            bind_service(job, manifest)
            report=validate(root,spec,expected=job["expected_tokens"],requests=job["clients"],manifest=manifest)
        else:
            wide=job["scene"] in ("wide5","wide7","reorder7") and not job["joint"] and not role.startswith("serial")
            report=verify(root,spec,require_joint=body["cpu_hold"],
                          required_width=len(case["requests"]) if wide else None)
        if not body["local"] and len(layers)>1:
            from .t08_event_fields import validate_group
            pids = validate_group(load(root/"group.json"), spec["session"], len(layers))
            require("clients" in job or [r["pid"] for r in report["ranks"]] == pids,
                    "missing Gloo exit receipt")
    if "clients" in job:
        require(report["workload"]==pin(job["clients"]),"different client inputs")
        return None,report
    vocab=load(Path(body["checkpoint"])/"config.json")["vocab_size"]
    captures=extract(root,case,role,layers,vocab,transport=not body["local"],joint=job["joint"])
    return captures,report


if __name__=="__main__":
    reference(Path(sys.argv[1]))
