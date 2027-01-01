"""T08 single-host lease. Parent owns every lock before a worker can be started."""
from contextlib import ExitStack, contextmanager
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from . import practical_launch as launch
from .practical_device import (COMPUTE_MODES, RUNTIME_ENV, active, limits, node_name,
                               pci_address, require, visible_identity, verify_driver)
from .t07_selection import digest as fingerprint
from .t08_topology import allocation, normalize, ownership, physical_bytes

# Distinct rental contracts, not limits on pipeline topology.
SHAPES = {"single": (1, 1), "dual-single": (2, 1), "dual-pp": (2, 2)}
EXIT_RESERVE = 600
TARGET = "NVIDIA L40S"
SM = "sm89"


def validate_scope(lease, env):
    # The permit inspector also calls this directly, before loading any plan.
    require(type(lease) is dict and {"schema", "mode", "devices", "ranks"} <= lease.keys()
            and type(lease["mode"]) is str, "incomplete T08 allocation scope")
    require(lease["schema"] == "cascade.t08.rental.v1" and
            (lease["mode"] in SHAPES or lease["mode"]=="pipeline"),
            "explicit T08 allocation required")
    physical,ranks = allocation(lease["devices"],lease["ranks"])
    ids = [d["uuid"] for d in physical]
    if lease["mode"] in SHAPES:
        rented,used = SHAPES[lease["mode"]]
        require(len(ids)==rented and len(ranks)==used and (used!=rented or ranks==ids),
                "legacy permit cannot change its width or order")
    for k in ("NVIDIA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        mask = env.get(k)
        if mask is None or (k == "NVIDIA_VISIBLE_DEVICES" and mask == "all"):
            continue
        require(mask.split(",") == ids, "require an unambiguous ordered UUID mask")
    require(env.get("CUDA_LAUNCH_BLOCKING", "0") == "0" and not env.get("CASCADE_DEVICE_BINDING"),
            "nested launch or global blocking")
    return ids


def bind_topology(lease, plan):
    """Bind ordered process IDs to all logical stages before any device operation."""
    from .t08_plan import ordinary_controls
    work = plan["work"]
    ordinary_controls(work)
    counts,local = work["layer_counts"],work.get("local",False)
    require(plan["mode"]==lease["mode"] and plan["seconds"]==lease["seconds"]
            and type(counts) is list and counts and all(type(n) is int and n>0 for n in counts)
            and type(local) is bool and work.get("device","cuda")=="cuda", "allocation not bound to work")
    pins,ids = allocation(lease["devices"],lease["ranks"])
    topology=dict(devices=pins,ranks=ids,layer_counts=counts,local=local)
    if lease["mode"]!="pipeline":
        require(lease["mode"] in SHAPES and not local and len(counts)==len(ids)
                and "topology" not in plan, "legacy lease cannot admit a general pipeline")
    else:
        layers=launch.load(Path(work["checkpoint"])/"config.json")["num_hidden_layers"]
        require(normalize(plan.get("topology"),layers)==topology and len(plan["ranks"])==len(counts),
                "lease and plan disagree about device order, rank ownership or cuts")
        cursor=0
        for i,(n,stage) in enumerate(zip(counts,plan["ranks"],strict=True)):
            actual=(stage["rank"],stage["begin"],stage["end"])
            require(all(type(k) is int for k in actual) and actual==(i,cursor,cursor+n),
                    "stage ownership differs from declared cuts")
            cursor+=n
        needs=physical_bytes(topology,[r["budget"]["gpu_total_bytes"] for r in plan["ranks"]])
        amounts=plan["resources"]["device_bytes"]
        require(len(amounts)==len(needs) and all(type(n) is int and n>=floor
            for n,floor in zip(amounts,needs)), "insufficient aggregate physical GPU envelope")
    require(type(plan.get("offload",False)) is bool and (not plan.get("offload") or "reference_case" in plan),
            "offload requires an independent HF reference")
    if "reference_case" in plan:
        require(len(ids)==1 and len(counts)==1 and "reference_manifest" in plan and
                "reference_sha256" in plan,"HF requires an independent single-device actor")
        if plan.get("offload"):
            from .t08_offload import validate_plan
            validate_plan(plan)
    if "clients" in plan:
        expected=plan.get("expected_tokens")
        require(type(expected) is list and len(expected)==len(plan["clients"]) and expected and
                all(type(row) is list and row and len(row)==client["max_new_tokens"]
                    and all(type(t) is int and t>=0 for t in row)
                    for row,client in zip(expected,plan["clients"])), "missing exact loopback output expectations")
    return topology


def rank_options(plan, topology, rank, available):
    """Apply verified free memory without spending a shared device budget twice."""
    require(type(rank) is int and 0<=rank<len(topology["ranks"]) and type(available) is int and
            available>=plan["resources"]["device_bytes"][rank], "insufficient memory after binding")
    count=len(topology["layer_counts"])
    overrides = plan["work"].get("rank_options",[{} for _ in range(count)])
    require(type(overrides) is list and len(overrides)==count and all(type(o) is dict for o in overrides),
            "expected one local resource policy per logical stage")
    result=[dict(o) for o in overrides]
    assigned=ownership(topology)[rank]
    needs={i:plan["ranks"][i]["budget"]["gpu_total_bytes"] for i in assigned}
    slack=available-sum(needs.values())
    require(slack>=0,"co-located stages exceed remaining device memory")
    share,remainder=divmod(slack,len(assigned))
    for index,i in enumerate(assigned):
        cap=needs[i]+share+int(index<remainder)
        declared=result[i].get("gpu_free_bytes",cap)
        require(type(declared) is int and declared>=needs[i],"stage cannot fit its device reservation")
        result[i]["gpu_free_bytes"]=min(cap,declared)
    return result


def authorize(lease, directory, env, now, plan_hash):
    required = {"schema", "mode", "devices", "ranks", "seconds", "plan_sha256", "node", "limits", "authorization"}
    auth_keys = {"basis", "target", "uuids", "host_memory_mib", "starts_at", "expires_at",
                 "allow_direct", "unmanaged_host", "evidence", "evidence_sha256"}
    require(type(lease) is dict and required <= lease.keys() and type(lease["authorization"]) is dict
            and auth_keys <= lease["authorization"].keys(), "incomplete T08 lease or authorization")
    ids = validate_scope(lease, env)
    require(type(plan_hash) is str and lease["plan_sha256"] == plan_hash and len(plan_hash) == 64
            and all(ch in "0123456789abcdef" for ch in plan_hash)
            and type(lease["seconds"]) is int and lease["seconds"] > EXIT_RESERVE,
            "wrong plan or insufficient time")
    grant = lease["authorization"]
    require(grant.get("target") == "l40s" and grant.get("uuids") == ids,
            "permission must cover the exact ordered rental inventory")
    result = {}
    for uid in ids:
        # Retain all original rental checks for each narrowed process.
        auth = dict(grant, uuids=[uid])
        cfg = dict(schema="cascade.native.site.v1", mode="rental", node=lease["node"],
                   scheduler={"kind":"none"}, sm=SM, gpu_name=TARGET,
                   limits=lease["limits"], authorization=auth)
        scoped = dict(env, CUDA_VISIBLE_DEVICES=uid, NVIDIA_VISIBLE_DEVICES=uid)
        result[uid] = launch.policy(cfg, directory, scoped, now)
    return result


def check_sample(lease, devices, readings, *, initial=None, processes=None, owns=None):
    by_id = {d["uuid"]: d for d in devices.values()}
    require(len(devices) == len(by_id) == len(lease["devices"]) and devices.keys() == readings.keys()
            and all(dev["minor"]==minor for minor,dev in devices.items())
            and set(by_id) == {d["uuid"] for d in lease["devices"]}, "incomplete or extra physical inventory")
    if processes is not None:
        require(set(processes)==set(lease["ranks"]) and len(set(processes.values()))==len(processes)
                and all(type(pid) is int and pid>1 for pid in processes.values()), "missing or shared rank PID")
    budget = limits(lease["limits"])
    require(budget["min_start_free_mib"] >= 43008, "insufficient start reserve")
    seen=set()
    for pin in lease["devices"]:
        u = pin["uuid"]
        dev = by_id[u]
        r = readings[dev["minor"]]
        require(all(type(p) is int and p>1 for p in r["pids"]) and len(set(r["pids"]))==len(r["pids"]) and
                not seen.intersection(r["pids"]), "one process occupies multiple devices")
        seen.update(r["pids"])
        require(dev["pci"] == pci_address(pin["pci"]) and dev["name"] == TARGET
                and (initial is None or initial[u] == dev)
                and r["sm"] == SM and r["compute_mode"] in COMPUTE_MODES
                and 45056 <= r["total"] <= 49152 and 0 <= r["util"] <= 100
                and budget["min_free_mib"] <= r["free"] <= r["total"], "device changed or pressure")
        if processes is None or u not in processes:
            require(launch.idle(dict(sm=SM, gpu_name=TARGET, mode="rental"), budget, dev, r),
                    "unassigned or idle device busy")
        else:
            require(callable(owns) and all((pid not in processes.values() or pid==processes[u])
                    and owns(pid,processes[u]) for pid in r["pids"]), "wrong rank process on card")
    return by_id


@contextmanager
def termination():
    received=False
    def interrupt(signum, frame):
        nonlocal received
        if received:
            return
        received=True
        raise InterruptedError("rental supervisor interrupted")
    old = {s:signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)


def supervise(permit, plan, output, check_resources, *, campaign=None):
    """Only entry to the T08 CUDA worker. No dynamic user command or external rendezvous."""
    permit = permit.resolve(strict=True)
    lease_hash = launch.digest(permit)
    lease = launch.load(permit)
    now = time.time()
    plan_hash = fingerprint(plan)
    auth = authorize(lease, permit.parent, os.environ, now, plan_hash)
    if campaign is not None:
        original,grant=campaign
        campaign_hash=launch.digest(original)
        require(lease["mode"]=="pipeline" and fingerprint(launch.load(original))==fingerprint(grant)
                and len(grant["plan_sha256"])==64 and
                lease["ranks"]==[uid for uid in grant["ranks"] if uid in lease["ranks"]]
                and fingerprint(lease)==fingerprint(dict(grant,ranks=lease["ranks"],plan_sha256=plan_hash)),
                "task permit is not a restriction of the authorized campaign")
    roots = {}
    topology = bind_topology(lease,plan)
    deadline = min(now+lease["seconds"],lease["authorization"]["expires_at"])-EXIT_RESERVE
    require(deadline > now, "no time before cleanup reserve")
    hard_stop=time.monotonic()+(deadline-now)
    check_resources(lease)
    session = uuid.uuid4().hex
    output = output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = dict(plan["work"], device="cuda", session=session, output=str(output/"run"),
                init_method=(output/"rendezvous").as_uri())
    launch.save(output/"job.json", work)
    launch.save(output/"plan.json",plan)
    job_hash = launch.digest(output/"job.json")
    plan_file_hash = launch.digest(output/"plan.json")
    budget = limits(lease["limits"])
    initial = None

    def recheck():
        require(time.time() < deadline and time.monotonic()<hard_stop and launch.digest(permit) == lease_hash
                and (campaign is None or launch.digest(original)==campaign_hash)
                and launch.digest(output/"job.json")==job_hash
                and launch.digest(output/"plan.json")==plan_file_hash and
                authorize(lease, permit.parent, os.environ, time.time(), plan_hash) == auth,
                "lease expired or changed")

    def sample(processes=None):
        devices, readings = launch.sample()
        launch.log(output/"monitor.jsonl", dict(devices=devices, readings=readings, roots=processes))
        return check_sample(lease,devices,readings,initial=initial,processes=processes,owns=launch.owns_process)

    with ExitStack() as stack:
        for uid in sorted(auth):
            stack.enter_context(launch.exclusive_launch(uid))
        stack.enter_context(termination())
        for i in range(budget["idle_samples"]):
            if i:
                time.sleep(budget["sample_interval_s"])
            recheck()
            initial = sample()
        children = []
        pulses = []
        try:
            for rank, uid in enumerate(lease["ranks"]):
                recheck()
                path = output/f"rank-{rank}.binding"
                binding = dict(initial[uid], visible=uid, authorization=auth[uid], limits=budget,
                               mode="rental", node=node_name(), sm=SM, schema="cascade.native.device.v1",
                               session_id=session, uid=os.getuid(), issued_at=time.time(), policy_sha256=lease_hash,
                               group=dict(rank=rank, ranks=lease["ranks"], physical=initial,topology=topology,
                                          mode=lease["mode"], parent=os.getpid(), deadline=deadline,
                                          work_sha256=job_hash,plan_sha256=plan_hash))
                launch.save(path,binding)
                path.chmod(0o600)
                pulse = path.with_suffix(".live")
                pulse.touch(exist_ok=False)
                pulses.append(pulse)
                env = dict(os.environ, **RUNTIME_ENV, CASCADE_DEVICE_BINDING=str(path),
                           CASCADE_DEVICE_SHA256=launch.digest(path), CASCADE_GPU_AUTHORIZED="yes",
                           ALLOCATED_GPU_UUID=uid, CUDA_VISIBLE_DEVICES=uid, NVIDIA_VISIBLE_DEVICES=uid)
                log = stack.enter_context((output/f"rank-{rank}.log").open("xb"))
                child = subprocess.Popen([sys.executable,"-IB","-m","tools.t08_lease",str(rank)],
                                         start_new_session=True,env=env,stdout=log,stderr=subprocess.STDOUT)
                children.append(child)
                roots[uid]=child.pid
            require(len(set(roots.values()))==len(roots),"shared worker PID")
            launch.save(output/"started.tmp",roots)
            (output/"started.tmp").rename(output/"started.json")
            collected=False
            while True:
                recheck()
                require(launch.load(output/"started.json")==roots,"worker owner mapping changed")
                sample(roots)
                for p in pulses:
                    p.touch(exist_ok=True)
                if "clients" in plan and not collected and (output/"run"/"ready.json").is_file():
                    # Masked loopback consumer is supervised separately from the rank PIDs.
                    launch.save(output/"clients.json",plan["clients"])
                    launch.save(output/"expected.json",plan["expected_tokens"])
                    log=stack.enter_context((output/"client.log").open("xb"))
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",NVIDIA_VISIBLE_DEVICES="void")
                    consumer=subprocess.Popen([sys.executable,"-IB","-m","tools.t08_client",
                        "--server",str(output/"run"),"--requests",str(output/"clients.json"),
                        "--expected-tokens",str(output/"expected.json")],
                        env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    children.append(consumer)
                    collected=True
                codes = [p.poll() for p in children]
                require(all(c in (None,0) for c in codes),"one rank failed")
                if None not in codes:
                    break
                time.sleep(1)
            require(collected==("clients" in plan),"missing loopback client")
            for rank,p in enumerate(children[:len(roots)]):
                receipt = launch.load(output/f"rank-{rank}.complete.json")
                require(receipt == dict(pid=p.pid,rank=rank,uuid=lease["ranks"][rank],
                                        session=session,plan=plan_hash),"missing rank completion")
        except BaseException as e:
            launch.save(output/"failure.json",dict(error=str(e),session=session,started=roots))
            raise
        finally:
            faults = []
            for p in pulses:
                try:
                    p.unlink(missing_ok=True)
                except BaseException as error:
                    faults.append(str(error))
            for child in children:
                try:
                    if launch.close_group(child):
                        faults.append(str(child.pid))
                except BaseException as error:
                    faults.append(str(error))
            for _ in range(10):
                try:
                    sample()
                    break
                except ValueError:
                    time.sleep(1)
                except BaseException as error:
                    faults.append("unconfirmed device drain: "+str(error))
                    break
            else:
                faults.append("device drain unknown")
            launch.save(output/"drain.json",dict(session=session, faults=faults))
            require(not faults, "incomplete group drain")
    recheck()
    launch.save(output/"completed.json",dict(session=session,plan_sha256=plan_hash,
                mode=lease["mode"], ranks=lease["ranks"],devices=initial,qualification=False))


def watch_parent(parent):
    """Fence a Linux worker even while it is blocked in a driver call."""
    import ctypes
    require(sys.platform.startswith("linux") and type(parent) is int and parent>1 and os.getppid()==parent,
            "missing supervising parent")
    libc=ctypes.CDLL(None,use_errno=True)
    pr_set_pdeathsig=1
    require(libc.prctl(pr_set_pdeathsig,int(signal.SIGKILL),0,0,0)==0 and os.getppid()==parent,
            "supervisor changed before parent-death guard")


def child(rank):
    b = active(os.environ)
    g = b["group"]
    watch_parent(g["parent"])
    root = Path(os.environ["CASCADE_DEVICE_BINDING"]).parent
    job = root/"job.json"
    def check():
        require(active(os.environ)==b and os.getppid()==g["parent"] and type(rank) is int
                and 0<=rank<len(g["ranks"]) and rank==g["rank"]
                and g["ranks"][rank]==b["uuid"] and time.time()<g["deadline"]
                and os.environ["NVIDIA_VISIBLE_DEVICES"]==b["uuid"]
                and os.environ["CUDA_VISIBLE_DEVICES"]==b["uuid"],"worker lease changed")
    check()
    plan=launch.load(root/"plan.json")
    require(launch.digest(job)==g["work_sha256"] and fingerprint(plan)==g["plan_sha256"],
            "plan changed before worker startup")
    work = launch.load(job)
    topology=g["topology"]
    require(topology["ranks"]==g["ranks"] and topology["layer_counts"]==work["layer_counts"]
            and topology["local"]==work.get("local",False) and work==dict(plan["work"],
            device="cuda",session=b["session_id"],output=str(root/"run"),
            init_method=(root/"rendezvous").as_uri()), "invalid session or process partition")
    while not (root/"started.json").is_file():
        check()
        time.sleep(.05)
    require(launch.load(root/"started.json")[b["uuid"]]==os.getpid(),"wrong worker PID")
    visible_identity(b)
    import torch
    from .research_old_model_replay import research_hw
    from layer_streaming.attention_target import AttentionTarget
    from .t08_worker import run_rank
    require(torch.cuda.device_count()==1 and str(torch.__version__)=="2.4.1+cu121"
            and torch.version.cuda=="12.1" and torch.cuda.is_bf16_supported(),"unsupported worker")
    torch.cuda.set_device(0)
    card = research_hw(torch, AttentionTarget(SM))
    props = torch.cuda.get_device_properties(0)
    verify_driver(b,card,f"sm{props.major}{props.minor}",props.name)
    check()
    free,total=torch.cuda.mem_get_info(0)
    reserve=b["limits"]["min_free_mib"]*(1<<20)
    require(free-reserve>=plan["resources"]["device_bytes"][rank],"insufficient rank memory after binding")
    launch.save(root/f"rank-{rank}.memory.json",dict(free=free,total=total,reserve=reserve,rank=rank,
                logical_stages=ownership(topology)[rank],planned=plan["resources"]["device_bytes"][rank]))
    from layer_streaming.execution_precision import observe,validate_policy
    initial_precision=observe()
    validate_policy(initial_precision,card)
    launch.save(root/f"rank-{rank}.precision.json",dict(policy=initial_precision,card=card))
    if "reference_case" in plan:
        if plan.get("offload"):
            from .t08_offload import capture
            options=dict(gpu_budget_bytes=plan["resources"]["device_bytes"][rank])
        else:
            from .t08_reference import capture
            options={}
        require(len(g["ranks"])==1 and rank==0,"HF cannot share a pipeline process")
        precision=observe()
        check()
        raw,source=capture(Path(work["checkpoint"]),plan["reference_case"],device="cuda:0",
                           manifest=plan["reference_manifest"],sha256=plan["reference_sha256"],
                           check_authorization=check,**options)
        check()
        launch.save(root/"hf.provenance.json",source)
        with (root/"hf.pt").open("xb") as f:
            torch.save(raw,f)
        launch.save(root/"hf.json",dict(actor=os.getpid(),precision=precision,
            provenance_sha256=launch.digest(root/"hf.provenance.json"),
            sha256=launch.digest(root/"hf.pt"),session=b["session_id"],card=card))
    else:
        work["rank_options"]=rank_options(plan,topology,rank,free-reserve)
        run_rank(work,rank,device=torch.device("cuda:0"),check_authorization=check)
    check()
    require(observe()==initial_precision,"changed numerical policy")
    launch.save(root/f"rank-{rank}.peak.json",dict(allocated=torch.cuda.max_memory_allocated(),
                 reserved=torch.cuda.max_memory_reserved(),rank=rank))
    launch.save(root/f"rank-{rank}.complete.json", dict(pid=os.getpid(),rank=rank,
                 uuid=b["uuid"],session=b["session_id"],plan=g["plan_sha256"]))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rank",type=int)
    child(ap.parse_args().rank)
