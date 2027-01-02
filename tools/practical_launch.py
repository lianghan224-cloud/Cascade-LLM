"""Environment launcher for one monitored Native device. No implicit direct-use permission."""
import argparse
import csv
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

from .practical_device import COMPUTE_MODES, RUNTIME_ENV, active, inventory, limits, node_name, require, uuid_ok


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20),b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x") as f:
        json.dump(value,f,indent=2,allow_nan=False)


def log(path, value):
    with path.open("a") as f:
        f.write(json.dumps(dict(at=time.time(),**value),allow_nan=False)+"\n")


def paths_for(config, folder):
    # Resolving an interpreter symlink would escape its virtual environment.
    return {k:Path(os.path.abspath(folder/Path(v).expanduser())) for k,v in config["paths"].items()}


def policy(config, folder, env, now):
    """Check positive authorization before any discovery by a live launcher."""
    require(config["schema"]=="cascade.native.site.v1" and config["mode"] in ("slurm","direct","rental"),
            "invalid execution mode")
    if config.get("matrix") in ("g2","g4","g5") or config.get("authorization",{}).get("target")=="l40s":
        require(config["mode"]=="rental" and config["sm"]=="sm89" and config["gpu_name"]=="NVIDIA L40S",
                "dedicated rental configuration required")
    if "g5" in config or config.get("matrix")=="g5":
        from .t07_campaign_plan import request
        request(config, live=True)
    mode, site, auth = config["mode"], config["scheduler"], config["authorization"].copy()
    require(config["node"]==node_name() and re.fullmatch(r"sm[0-9]{2,3}",config["sm"]),
            "site host or target mismatch")
    require(site["kind"] in ("none","slurm") and isinstance(auth.get("basis"),str)
            and auth["basis"].strip(), "explicit authorization basis required")
    limits(config.get("limits",{}))
    if mode == "slurm":
        require(site["kind"]=="slurm" and env.get("SLURM_JOB_ID","").isdecimal(), "live Slurm job required")
        if "uuids" in auth:
            scope = auth["uuids"]
            require(isinstance(scope,list) and scope and all(map(uuid_ok,scope)), "invalid scheduled device scope")
    else:
        require(not any(env.get(k) for k in ("SLURM_JOB_ID","SLURM_JOBID","SLURM_STEP_GPUS","SLURM_JOB_GPUS")),
                "scheduled visibility may not be repurposed for direct execution")
        require(auth.get("allow_direct") is True and auth.get("evidence") and auth.get("evidence_sha256"),
                "explicit direct-use permission and its evidence required")
        path = (folder/Path(auth.pop("evidence")).expanduser()).resolve()
        require(path.is_file() and path.stat().st_size > 0 and digest(path)==auth["evidence_sha256"],
                "authorization evidence missing or changed")
        scope = auth.get("uuids")
        require(scope=="unallocated" or (isinstance(scope,list) and scope and all(map(uuid_ok,scope))),
                "explicit device scope required")
        require(mode!="rental" or auth.get("expires_at") is not None,"rental end time required")
        if site["kind"]=="none":
            require(auth.get("unmanaged_host") is True, "confirm host is outside scheduling control")
            if shutil.which("scontrol"):
                node = subprocess.run(["scontrol","show","node",node_name(),"-o"],
                                      capture_output=True,text=True,timeout=6)
                require(node.returncode!=0 and "invalid node name" in (node.stderr+node.stdout).lower(),
                        "scheduler detected or unclear: configure site checks")
    for key in ("starts_at","expires_at"):
        if key in auth:
            require(type(auth[key]) is int and auth[key] > 0, "authorization times must be UTC epoch seconds")
    require(auth.get("starts_at",0) <= now and (auth.get("expires_at") is None or now < auth["expires_at"]),
            "authorization outside its validity window")
    require(env.get("NVIDIA_VISIBLE_DEVICES") not in ("void","","none","-1")
            and env.get("CUDA_VISIBLE_DEVICES") not in ("","-1"), "device access is masked")
    if mode=="rental":
        from .practical_device import rental_masks
        require(type(scope) is list and len(scope)==1,"rental scope must contain one UUID")
        rental_masks(env,scope[0])
        if config["sm"]=="sm89" or config.get("gpu_name")=="NVIDIA L40S" or auth.get("target")=="l40s":
            require(config["sm"]=="sm89" and config.get("gpu_name")=="NVIDIA L40S"
                    and site["kind"]=="none" and auth.get("unmanaged_host") is True
                    and type(auth.get("starts_at")) is int and type(auth.get("host_memory_mib")) is int
                    and auth["host_memory_mib"]>=49152
                    and limits(config.get("limits",{}))["min_start_free_mib"]>=43008,
                    "expected a timed dedicated L40S rental, 48 GiB host grant and 42 GiB free VRAM")
    return auth


def direct_visible(env, uid, scope):
    """Narrow an allowed UUID list. Never replace a numeric selection with a guessed index."""
    for key in ("NVIDIA_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES"):
        value = env.get(key)
        if value is None or (key=="NVIDIA_VISIBLE_DEVICES" and value=="all"):
            continue
        ids = value.split(",")
        if all(map(uuid_ok,ids)):
            if uid not in ids:
                return None
        elif value.isdecimal():
            # No assumption that an ordinal equals a minor or display index.
            if scope != [uid]:
                return None
        else:
            return None
    visible = env.get("CUDA_VISIBLE_DEVICES","")
    return visible if visible.isdecimal() else uid


def permitted(config, auth, env, devices, readings=None, observations=None):
    """Map only eligible physical UUIDs. Keep scheduler and container restrictions intact."""
    site = config["scheduler"]
    if config["mode"]=="slurm":
        from .practical_slurm import assigned
        allocation = assigned(env,site,devices,node_name(),readings,observations)
        uid = devices[allocation["minor"]]["uuid"]
        require("uuids" not in auth or uid in auth["uuids"], "assigned device outside authorization")
        mask = env.get("NVIDIA_VISIBLE_DEVICES","all")
        if mask != "all" and not all(part.isdecimal() for part in mask.split(",")):
            require(uid in mask.split(","), "scheduler and container disagree")
        return {allocation["minor"]:(env["CUDA_VISIBLE_DEVICES"],allocation)}
    blocked = set()
    if site["kind"]=="slurm":
        from .practical_slurm import blocked_minors
        blocked = blocked_minors(site,devices,node_name(),readings,observations)
    result = {}
    for minor, device in devices.items():
        uid = device["uuid"]
        if minor in blocked or (auth["uuids"]!="unallocated" and uid not in auth["uuids"]):
            continue
        selector = direct_visible(env,uid,auth["uuids"])
        if selector is not None:
            result[minor] = (selector,None)
    return result


def sample(uid=None):
    """Passive nvidia-smi sampling. No CUDA context or framework discovery."""
    def query(kind, fields):
        cmd = ["nvidia-smi"] + (["-i",uid] if uid else [])
        text = subprocess.check_output([*cmd,"--query-"+kind+"="+fields,"--format=csv,noheader,nounits"],
                                       timeout=6,text=True)
        return csv.reader(text.splitlines(),skipinitialspace=True)
    processes = {}
    devices = inventory(uid, processes=processes)
    by_uuid = {d["uuid"]:minor for minor,d in devices.items()}
    readings = {}
    for uuid_,cap,free,total,util,mode in query("gpu","uuid,compute_cap,memory.free,memory.total,utilization.gpu,compute_mode"):
        minor = by_uuid[uuid_]
        require(minor not in readings,"duplicate GPU sample")
        readings[minor] = dict(free=int(free),total=int(total),util=int(util),sm="sm"+cap.replace(".",""),
                               compute_mode=mode,pids=sorted(processes[minor]))
    require(devices.keys() == readings.keys(), "incomplete device sample")
    for uuid_,pid in query("compute-apps","gpu_uuid,pid"):
        pids = readings[by_uuid[uuid_]]["pids"]
        if int(pid) not in pids:
            pids.append(int(pid))
    return devices,readings


def idle(config, budget, device, reading):
    return (device["name"]==config.get("gpu_name",device["name"]) and config["sm"]==reading["sm"]
            and reading["compute_mode"] in COMPUTE_MODES
            and (config.get("mode")!="rental" or config["sm"]!="sm89"
                 or 45056 <= reading["total"] <= 49152)
            and not reading["pids"] and reading["util"] == 0
            and budget["min_start_free_mib"] <= reading["free"] <= reading["total"]
            and reading["total"]-reading["free"] <= budget["max_idle_used_mib"])


def select(config, folder, env, path, *, required_uuid=None):
    budget = limits(config.get("limits",{}))
    eligible = None
    for i in range(budget["idle_samples"]):
        auth = policy(config,folder,env,time.time())
        devices, readings = sample()
        if config["mode"]=="rental":
            require(len(devices)==1, "rental must expose only one physical device")
        observations = []
        allowed = permitted(config,auth,env,devices,readings,observations)
        ready = {m:devices[m] for m in allowed if idle(config,budget,devices[m],readings[m])}
        log(path,dict(devices=devices,readings=readings,allowed=list(allowed),idle=list(ready),placement=observations))
        if required_uuid is not None:
            # A replay can only narrow the site's continuously eligible set.
            ready = {k:v for k,v in ready.items() if v["uuid"] == required_uuid}
        if eligible is not None:
            ready = {k:v for k,v in ready.items() if eligible.get(k)==v and initial[k]==allowed[k]}
        else:
            initial = allowed
        eligible = ready
        if i+1<budget["idle_samples"]:
            time.sleep(budget["sample_interval_s"])
    require(eligible,"no continuously idle, unreserved authorized device")
    minor = max(eligible,key=lambda k:(readings[k]["free"],devices[k]["uuid"]))
    selector, allocation = allowed[minor]
    return dict(devices[minor],visible=selector,scheduler=allocation,authorization=auth,limits=budget,
                mode=config["mode"],sm=config["sm"],node=node_name())


def owns_process(pid, root):
    """Only descendants of our supervised process may occupy the selected GPU."""
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == root:
            return True
        seen.add(pid)
        try:
            proc = Path("/proc")/str(pid)
            if proc.stat().st_uid != os.getuid():
                return False
            pid = int((proc/"stat").read_text().rsplit(")",1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return False
    return False


@contextmanager
def exclusive_launch(uid, directory=None):
    """A local collision guard for this user. It never conveys site authorization."""
    import fcntl
    require(uuid_ok(uid),"invalid lock identity")
    directory = directory or Path.home()/".cache"/"cascade-native"
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    info = directory.stat()
    require(not directory.is_symlink() and info.st_uid==os.getuid() and info.st_mode & 0o077==0,
            "private launch lock directory required")
    with (directory/(uid.lower()+".lock")).open("a") as lock:
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another launcher already holds this device") from exc
        yield


def monitor(binding, path, root, previous=()):
    sample_start = time.time()
    devices, readings = sample(binding["uuid"])
    minor = binding["minor"]
    require(len(devices)==1 and minor in devices and
            all(binding[k]==v for k,v in devices[minor].items()),"device identity changed")
    obs = readings[minor]
    log(path,dict(uuid=binding["uuid"],minor=minor,root=root,sample_start=sample_start,reading=obs))
    require(binding["sm"]==obs["sm"] and obs["compute_mode"] in COMPUTE_MODES
            and (binding.get("mode")!="rental" or binding["sm"]!="sm89" or 45056 <= obs["total"] <= 49152)
            and 0 <= obs["util"] <= 100
            and binding["limits"]["min_free_mib"] <= obs["free"] <= obs["total"],
            "device changed or memory pressure")
    for pid in obs["pids"]:
        if owns_process(pid,root):
            continue
        # nvidia-smi XML and CSV are separate snapshots. Only a previously
        # observed descendant that has disappeared from /proc and a fresh
        # hardware sample may be treated as a normal process exit.
        require(pid in previous, "foreign compute process")
        try:
            (Path("/proc")/str(pid)).stat()
        except FileNotFoundError:
            log(path,dict(rechecking_retired_pid=pid))
            return monitor(binding,path,root)
        raise ValueError("foreign compute process")
    return set(obs["pids"])


def recheck(config, source, env, binding, *, before=False):
    require(digest(source) == binding["policy_sha256"], "policy changed")
    auth = policy(config,source.parent,env,time.time())
    devices, readings = sample()
    minor = binding["minor"]
    if binding["mode"]=="rental":
        require(len(devices)==1 and (binding["sm"]!="sm89" or 45056<=readings[minor]["total"]<=49152),
                "rental device inventory changed")
    allowed = permitted(config,auth,env,devices,readings)
    require(auth==binding["authorization"] and allowed.get(minor)==(binding["visible"],binding["scheduler"])
            and all(binding[k]==v for k,v in devices[minor].items()), "assignment or authorization changed")
    if before:
        require(idle(config,binding["limits"],devices[minor],readings[minor]),"device no longer idle")


def close_group(child):
    """Reap our dedicated session even when the leader exited before its workers."""
    def signal_group(sig):
        try:
            os.killpg(child.pid,sig)
        except ProcessLookupError:
            return False
        return True
    if child.poll() is None:
        signal_group(signal.SIGTERM)
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            signal_group(signal.SIGKILL)
            child.wait(timeout=5)
    elif not signal_group(0):
        return False
    if signal_group(0):
        signal_group(signal.SIGTERM)
        for _ in range(10):
            if not signal_group(0):
                return True
            time.sleep(.1)
        signal_group(signal.SIGKILL)
        return True
    return False


def supervise(cmd, config, source, parent, env, binding, folder, label):
    """One foreground launch, one owned process group. No background scheduling."""
    pulse = folder/"binding.live"
    recheck(config,source,parent,binding,before=True)
    pulse.touch()
    log(folder/"commands.jsonl",dict(label=label,argv=list(map(str,cmd))))
    try:
        require(active(env)==binding,"inactive device lease")
        with (folder/(label+".log")).open("xb") as f:
            completed = False
            start = time.time()
            child = subprocess.Popen(list(map(str,cmd)),env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                next_check = time.monotonic()+10
                previous = set()
                while child.poll() is None:
                    if time.monotonic() >= next_check:
                        recheck(config,source,parent,binding)
                        next_check = time.monotonic()+10
                    previous = monitor(binding,folder/"live.jsonl",child.pid,previous)
                    require(active(env)==binding,"device authorization changed")
                    pulse.touch()
                    time.sleep(1)
                require(child.returncode == 0,label+" exited "+str(child.returncode))
                recheck(config,source,parent,binding)
                completed = True
            finally:
                residual = False
                if binding.get("mode")=="rental":
                    residual=close_group(child)
                    completed=completed and not residual
                elif child.poll() is None:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:
                        child.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
                end = time.time()
                f.flush()
                save(folder/(label+"-launch.json"),dict(label=label,pid=child.pid,
                     session_id=binding["session_id"],argv=list(map(str,cmd)),
                     start=start,end=end,completed=completed,exit_code=child.returncode,log_sha256=digest(folder/(label+".log"))))
                if residual and sys.exc_info()[0] is None:
                    raise ValueError("worker left a live process group")
    finally:
        pulse.unlink(missing_ok=True)


def service_checks(paths, stage, config, source, parent, env, binding, folder):
    """Run matching installed CLI/HTTP probes after the measured arms."""
    from .practical_resume import MODELS
    cli = paths["installed_python"]
    suite = paths["inputs"]
    root = paths["out"]
    common = [cli,"-I","-B",Path(__file__).with_name("entry_probe.py"),"--uuid",binding["uuid"],
              "--wheel",paths["wheel"]]
    cases = [json.loads(line) for line in (stage/"cases.jsonl").read_text().splitlines()]
    for model in MODELS:
        row, = [r for r in cases if r["model"]==model and r["variant"]=="new" and r["scene"]=="p128"]
        require(row["status"]=="PASS","installed probe requires passed p128")
        panel = suite/model/"p128"
        requests = folder/(model+"-requests.json")
        save(requests,[dict(prompt_tokens=r["prompt_ids"],eos_token_ids=[],
                            sampling=dict(top_k=1,temperature=0.,max_new_tokens=len(r["forced_ids"])+1))
                       for r in load(panel/"case.json")["requests"]])
        output = root/"07_service"/binding["session_id"]/model
        cmd = [*common,"--manifest",panel/"entry.json","--requests",requests,
               "--hf",Path(row["path"])/"hf","--out",output]
        supervise(cmd,config,source,parent,env,binding,folder,model+"-installed")
        from .entry_probe import verify_streams, verify_installed_monitor
        verify_installed_monitor(output,binding)
        verify_streams(output,load(requests),load(output/"http.json"))
        check_installed(panel,Path(row["path"]),output)


def check_installed(panel, capture, output):
    """Tie the installed CLI and HTTP results to the admitted ordinary free run."""
    score = capture/"score"/"report.json"
    done = load(capture/"complete.json")
    report = load(score)
    require(done["status"]=="PASS" and done["report_sha256"]==digest(score)
            and report["service_quality"]["eligible"] and report["case_sha256"]==digest(panel/"case.json")
            and report["entry_sha256"]==digest(panel/"entry.json"),"installed reference changed")
    roles = report["natural_by_role"]["free-ordinary"]
    ids = [item["id"] for item in load(panel/"case.json")["requests"]]
    actual = load(output/"http.json")["rows"]
    ordinary = [roles[k]["candidate_tokens"] for k in ids]
    hf = [roles[k]["hf_tokens"] for k in ids]
    check = load(output/"comparison.json")
    save(output/"validated_outputs.json",dict(ordinary_equal=ordinary==actual,hf_equal=hf==actual,
         report_sha256=done["report_sha256"],scope="SHARED_ENTRY_SMOKE_ONLY"))
    require(check["cli_http_equal"] and check["hf_equal"] == (actual==hf)
            and ordinary==actual,"installed output differs from validated ordinary run")


def oversize(paths, config, source, parent, env, binding, folder):
    root = paths["out"]/"06_over_vram"/binding["session_id"]
    allowed = binding["authorization"].get("host_memory_mib",0)
    if not all(k in paths for k in ("over_entry","over_requests","over_headers")) or not allowed:
        root.mkdir(parents=True)
        save(root/"not_run.json",dict(reason="missing oversize inputs or explicit host memory authorization"))
        return "NOT_RUN"
    manifest = load(paths["over_entry"])
    need = manifest["limits"]["host_budget_mib"]
    require(type(allowed) is int and type(need) is int and need > 0,"invalid host allowance")
    available = int(re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())[1])//1024
    if allowed < need or available <= need*1.25:
        root.mkdir(parents=True)
        save(root/"not_run.json",dict(reason="insufficient host allocation or headroom",authorized=allowed,
                                      available_mib=available,need=need))
        return "NOT_RUN"
    root.mkdir(parents=True,exist_ok=False)
    common = ["--manifest",paths["over_entry"],"--requests",paths["over_requests"],"--headers",paths["over_headers"]]
    hf = [sys.executable,"-B","-m","tools.practical_oversize_hf",*common,"--allow-cuda","--output",root/"hf"]
    supervise(hf,config,source,parent,env,binding,folder,"over-reference")
    actor = [sys.executable,"-B","-m","tools.practical_oversize"]
    for role in ("ordinary","repeat"):
        supervise([*actor,role,*common,"--root",root],config,source,parent,env,binding,folder,"over-"+role)
    output = root/"installed"
    cmd = [paths["installed_python"],"-I","-B",Path(__file__).with_name("entry_probe.py"),
           "--manifest",paths["over_entry"],"--requests",paths["over_requests"],
           "--wheel",paths["wheel"],"--uuid",binding["uuid"],"--out",output]
    supervise(cmd,config,source,parent,env,binding,folder,"over-vram")
    checkpoint = (paths["over_entry"].parent/manifest["checkpoint"]).resolve(strict=True)
    cpu = dict(parent,CUDA_VISIBLE_DEVICES="-1",NVIDIA_VISIBLE_DEVICES="void")
    subprocess.run([sys.executable,"-B","-m","tools.practical_over_vram",
                    output,paths["over_headers"],"--checkpoint",checkpoint],check=True,env=cpu)
    report = root/"comparison.json"
    subprocess.run([*actor,"grade",*common,"--root",root,"--wheel",paths["wheel"],
                    "--environment",folder,"--report",report],check=True,env=cpu)
    require(load(report)["capacity"]["claim"] is True, "oversize evidence incomplete")
    return "PASS_SINGLE_GREEDY_ONLY"


def release_command(phase, model, suite, root, binding, *, now):
    """Use the same dynamic inputs as the D2 gate and the comparison arm."""
    from .practical_bench import timing_input
    from .practical_resume import MODELS
    require(model in MODELS and phase in ("d1-short", "soak", "d3"), "invalid release phase or model")
    manifest = suite/model/"dynamic"/"entry.json"
    spec = timing_input(suite/model,"dynamic")
    lengths = {len(r["input_ids"]) for r in spec["requests"]}
    require(len(lengths) >= 2, "release needs mixed lengths")
    cfg = load(manifest)
    require(cfg["profile"] == "native_practical_sdpa" and cfg["native"]["sm"] == binding["sm"],
            "wrong release operator or target")
    if phase == "soak":
        end = binding["authorization"].get("expires_at")
        require(end is None or end-now > 8*3600, "authorization cannot cover the eight-hour soak")
    root.mkdir(parents=True,exist_ok=False)
    workload = root/"workload.json"
    save(workload,spec)
    common = ["--manifest",manifest,"--workload",workload,"--allow-cuda","--timeout","1200"]
    if phase == "d1-short":
        return [sys.executable,"-B","-m","tools.soak_dense_release",*common,
                "--short-diagnostic","--output",root/"diagnostic.jsonl"]
    if phase == "soak":
        return [sys.executable,"-B","-m","tools.soak_dense_release",*common,"--output",root/"soak.jsonl"]
    return [sys.executable,"-B","-m","tools.d3_benchmark","suite",*common,"--warmups","2","--repeats","3",
            "--output",root/"suite"]


def finish_release(phase, root, stage, model, binding):
    gate = stage/model/"new"/"gate.json"
    document = load(gate)
    require(document["practical_pass"] is True and document["identity_pass"] is True
            and document["gpu_uuid"] == binding["uuid"] and document["model"] == model
            and document["profile"] == "native_practical_sdpa", "release quality gate changed")
    if phase == "soak":
        record = root/"soak.jsonl"
        from .soak_route_proof import finalize_evidence
        finalize_evidence(record, gate=document, binding=binding, workload=root/"workload.json")
    else:
        from .d3_observe import digest as canonical_digest
        from .soak_route_proof import release_input
        cfg, spec = release_input(document,root/"workload.json")
        record = root/"suite"/"assessment.json"
        from .d3_benchmark import verify_suite
        data = load(record)
        verified = verify_suite(record.parent,Path(document["suite"]),binding)
        require(canonical_digest(data)==canonical_digest(verified),"D3 assessment differs from raw records")
        auth = data["identity"]["device_authorization"]
        require(all(auth[k] == binding[k] for k in ("session_id","policy_sha256","mode","uuid","node","sm","pci"))
                and data["identity"]["manifest_sha256"] == canonical_digest(cfg)
                and data["workload_sha256"] == canonical_digest(spec), "different D3 launch or input")
        require(data["observation_scope"] == "SHARED" and data["matched_measurement"] == "real_card"
                and data["scheduled_multi_request_decode"] is True
                and data["physical_multi_request_decode"] is False and data["hardware_speedup_claim"] is False
                and data["identity"]["card"]["uuid"].lower() == binding["uuid"].lower()
                and data["identity"]["entry_identity"]["checkpoint_sha256"] == document["checkpoint_sha256"]
                and data["workload_file_sha256"] == digest(root/"workload.json"), "incomplete shared D3 observation")
    save(root/"links.json",dict(scope="SHARED",phase=phase,session_id=binding["session_id"],
         gpu_uuid=binding["uuid"], report_sha256=digest(record), gate_sha256=digest(gate),
         workload_sha256=digest(root/"workload.json"), deployment_authorized=False))


G5 = ("g5-plan", "g5")
DIAGNOSTICS = ("diagnostic-plan", "diagnostic", *G5)
PHASES = ("inspect","check","short","pairs","numerical","service","d3","soak","oversize","all", *DIAGNOSTICS)


def execute(source, phase, *, model=None, scene=None, seconds=None, reserve_seconds=None, replay=None, resume=None):
    raw = source.read_bytes()
    config = json.loads(raw)
    policy_sha = hashlib.sha256(raw).hexdigest()
    require(phase in PHASES, "invalid launch phase")
    targeted = phase in ("d3","soak")
    diagnostic = phase in DIAGNOSTICS
    formal = phase in G5
    require(formal == (config.get("matrix")=="g5") == ("g5" in config)
            and (formal or resume is None), "G5 requires its dedicated launcher, site and resume scope")
    if formal:
        from . import t07_campaign_plan as g5_plan
        require(model is None and scene is None and replay is None
                and g5_plan.request(config,live=phase=="g5")["seconds"]==seconds,
                "G5 cannot change the approved time or select partial inputs")
    if not diagnostic:
        require(targeted == bool(model), "d3 and soak each require one --model")
        require(all(v is None for v in (scene, seconds, reserve_seconds, replay)), "diagnostic options require diagnostic phase")
    paths = paths_for(config,source.parent)
    output = paths["out"]
    session = uuid.uuid4().hex
    envdir = output/"00_environment"/session
    envdir.mkdir(parents=True)
    parent = os.environ.copy()
    binding = version = None
    print("Evidence",envdir,flush=True)
    try:
        require(config.get("schema")=="cascade.native.site.v1" and config.get("mode") in ("slurm","direct","rental"),
                "unknown site mode")
        if config.get("matrix") in ("g2","g4","g5") or config.get("authorization",{}).get("target")=="l40s":
            require(config["mode"]=="rental","dedicated rental cannot switch site mode")
        if phase=="inspect":
            if config.get("mode")=="rental":
                auth=policy(config,source.parent,parent,time.time())
            devices,readings = sample()
            if config.get("mode")=="rental":
                require(len(devices)==1 and permitted(config,auth,parent,devices,readings),
                        "wrong rental inspection scope")
            blocked = None
            observations = []
            if config["scheduler"]["kind"]=="slurm":
                from .practical_slurm import blocked_minors
                blocked = sorted(blocked_minors(config["scheduler"],devices,node_name(),readings,observations))
            info = dict(scope="READ_ONLY_NO_ALLOCATION",node=node_name(),devices=devices,
                        samples=readings,excluded_minors=blocked,placement=observations)
            save(envdir/"inventory.json",info)
            print(json.dumps(info))
            return
        from . import l40s_rental
        rental=l40s_rental.target(config)
        plus=config.get("run_large_plus",False)
        require(type(plus) is bool and (not plus or
                (rental and diagnostic and config.get("run_large") is True and config.get("matrix")=="g2"
                 and config.get("compute_compare") is False and config.get("fusion") is None
                 and model is None and scene is None and replay is None)), "invalid G3+ scope")
        if rental:
            require(diagnostic or phase=="check","use protected diagnostics for this rental")
            if phase in ("diagnostic","g5"):
                policy(config,source.parent,parent,time.time())
                require(formal or config.get("matrix")=="g2" or (config.get("matrix")=="g4" and
                        config.get("compute_compare") is True and config.get("run_large", False) is False),
                        "rental requires G2 or isolated p128 G4 controls")
                require(type(config.get("compute_compare",False)) is bool and
                        (not (config.get("run_large") or config.get("compute_compare")) or
                         (model is None and scene is None and replay is None)), "optional stages require their complete controls")
        resume_phase = "ready" if targeted or phase in ("service","oversize") else phase
        command = [sys.executable,"-B","-u","-m","tools.practical_resume",resume_phase,"--inputs",paths["inputs"],
                   "--sha256",config["suite_sha256"],"--c8",paths["c8"],"--wheel",paths["wheel"]]
        if resume_phase in ("ready","all"):
            require(paths.get("installed_python") and paths["installed_python"].is_file(),
                    "installed wheel interpreter is required for service checks")
            command.extend(["--installed-python",paths["installed_python"]])
        if targeted:
            command.extend(["--model",model])
        controller = Path(__file__).resolve().parents[1]
        require(Path.cwd()==controller,"start from the clean controller checkout")
        require(digest(paths["wheel"])==config["wheel_sha256"] and
                digest(paths["inputs"]/"inputs.json")==config["suite_sha256"],"wheel or suite changed")
        version = subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],text=True).splitlines()
        require(version==config["version"] and not subprocess.check_output(["git","status","--porcelain"]),
                "unfrozen controller")
        require(config.get("schema")=="cascade.native.site.v1" and config.get("mode") in ("direct","rental","slurm"),
                "unknown site schema or run mode")
        limits(config.get("limits",{}))
        from .practical_resume import MODELS
        require(not targeted or model in MODELS, "unknown release model")
        for key in MODELS:
            require(load(paths["inputs"]/key/"whole"/"entry.json")["native"]["sm"] == config["sm"],
                    "site target and frozen suite disagree")
        launch_options=dict(interpreter=sys.executable,resume=str(resume.resolve()) if resume else None) if formal else {}
        save(envdir/"inputs.json",dict(version=version,arguments=sys.argv,phase=phase,config_sha256=policy_sha,
             **launch_options,
             paths={k:str(v) for k,v in paths.items()},suite_sha256=config["suite_sha256"],
             wheel_sha256=config["wheel_sha256"]))
        if phase=="check":
            cpu = dict(parent,CUDA_VISIBLE_DEVICES="-1",NVIDIA_VISIBLE_DEVICES="void")
            subprocess.run([*command,"--out",output/"01_cpu_regression"/session],env=cpu,check=True)
            return
        if diagnostic:
            from . import practical_launch_diagnostic as diag
            setup, window = diag.prepare(phase="diagnostic-plan" if phase=="g5-plan" else phase,
                config=config, source=source, paths=paths, version=version,
                parent=parent, folder=envdir, model=model, scene=scene, seconds=seconds,
                reserve=600 if reserve_seconds is None else reserve_seconds, replay=replay)
            if formal:
                g5 = g5_plan.prepare(config,source,paths,envdir,setup,parent,window,resume)
            if phase in ("diagnostic-plan","g5-plan"):
                return
            if rental:
                l40s_rental.ready(config,envdir,load(Path(setup["plan"])))
                if plus:
                    require(window.check()>=l40s_rental.plus_reserve()+900+diag.initial_budget(diag.plan_cases(matrix="g2")),
                            "insufficient G3+ grant before device selection")
        require(digest(source) == policy_sha,"policy changed before selection")
        if diagnostic:
            with diag.work_time(window):
                candidate = select(config,source.parent,parent,envdir/"selection.jsonl",
                                   required_uuid=setup["replay_uuid"])
            require(setup["replay_uuid"] in (None, candidate["uuid"]), "replay requires the original authorized card")
        else:
            candidate = select(config,source.parent,parent,envdir/"selection.jsonl")
        binding = dict(candidate,schema="cascade.native.device.v1",session_id=session,uid=os.getuid(),
                       issued_at=time.time(),policy_sha256=policy_sha)
        if diagnostic:
            if rental:
                setup.update(matrix="g2" if formal else config["matrix"], factorial=config.get("compute_compare",False),
                             fusion=config.get("fusion"),
                             compute_compare=config.get("compute_compare",False),
                             run_large=config.get("run_large",False))
                if plus:
                    setup["run_large_plus"]=True
            binding["diagnostic"] = setup
            if formal:
                binding["g5"] = g5
        path = envdir/"binding.json"
        save(path,binding)
        path.chmod(0o600)
        env = dict(parent,**RUNTIME_ENV,CASCADE_DEVICE_BINDING=str(path),CASCADE_DEVICE_SHA256=digest(path),
                   CASCADE_GPU_AUTHORIZED="yes",ALLOCATED_GPU_UUID=binding["uuid"],
                   CUDA_VISIBLE_DEVICES=binding["visible"])
        print("Bound",binding["uuid"],binding["sm"],binding["mode"],flush=True)
        results = output/"02_gpu_correctness"
        stage = results/version[0]/binding["uuid"]/session
        with exclusive_launch(binding["uuid"]):
            if diagnostic:
                if rental:
                    l40s_rental.gate(supervise,config,source,parent,env,binding,envdir,window)
                diag.run(supervise, config, source, parent, env, binding, envdir, version)
                if formal:
                    with diag.work_time(window):
                        save(envdir/"diagnostic-drain.json",l40s_rental._drain(config,binding,sample,idle))
                    if config.get("fusion") is not None:
                        l40s_rental.gate(supervise,config,source,parent,env,binding,envdir,window,
                                         compute=True,base=True)
                if rental and config.get("run_large"):
                    l40s_rental.gate(supervise,config,source,parent,env,binding,envdir,window,large=True)
                    if plus:
                        l40s_rental.large_plus(supervise,config,source,parent,env,binding,envdir,window)
                if rental and config.get("compute_compare"):
                    l40s_rental.gate(supervise,config,source,parent,env,binding,envdir,window,compute=True)
                if formal:
                    from .t07_campaign import run
                    run(supervise,config,source,parent,env,binding,envdir,window)
                return
            supervise([*command,"--out",results],config,source,parent,env,binding,envdir,"campaign")
            require(load(stage/"summary.json")["status"]=="COMPLETED","incomplete campaign")
            if phase in ("all","service"):
                service_checks(paths,stage,config,source,parent,env,binding,envdir)
            over_status = "NOT_REQUESTED"
            if phase in ("all","oversize"):
                over_status = oversize(paths,config,source,parent,env,binding,envdir)
                require(phase!="oversize" or over_status!="NOT_RUN","insufficient host grant or oversize inputs")
            if targeted:
                category = "07_service" if phase == "soak" else "05_performance"
                root = output/category/version[0]/binding["uuid"]/session/model/phase
                job = release_command(phase,model,paths["inputs"],root,binding,now=time.time())
                supervise(job,config,source,parent,env,binding,envdir,phase)
                finish_release(phase,root,stage,model,binding)
        record = output/"09_final_report"/session
        record.mkdir(parents=True)
        save(record/"completed.json",dict(phase=phase,stage=str(stage),scope="SHARED",version=version,oversize=over_status,
                                          uuid=binding["uuid"],session_id=session))
    except BaseException:
        failed = output/"08_failures"/session
        failed.mkdir(parents=True)
        save(failed/"failure.json",dict(phase=phase,reason=traceback.format_exc(),environment=str(envdir)))
        if diagnostic and binding is not None:
            diag.preserve(envdir, failed, version, binding)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=PHASES)
    p.add_argument("--model", help="target one frozen model for d3, soak or a diagnostic case")
    p.add_argument("--scene", help="single frozen diagnostic case, including long512/long1024/long2048")
    p.add_argument("--seconds", type=int, help="diagnostic wall-time cap including exit reserve")
    p.add_argument("--reserve-seconds", type=int, help="diagnostic cleanup reserve, minimum and default 600")
    p.add_argument("--replay", type=Path, help="diagnose a previously started case on a new authorized lease")
    p.add_argument("--resume", type=Path, help="recheck and reuse the verified prefix of a matching G5")
    p.add_argument("--config",type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    def stop(*_):
        raise InterruptedError("launcher interrupted")
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    execute(args.config.resolve(),args.phase,model=args.model,scene=args.scene,seconds=args.seconds,
            reserve_seconds=args.reserve_seconds,replay=args.replay,resume=args.resume)


if __name__=="__main__":
    main()
