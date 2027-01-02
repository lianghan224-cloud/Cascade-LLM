"""Prepare immutable practical inputs, or run one authorized single-device case at a time."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

from .d2_coverage import check_contract
from .release_d2_evidence import case_check, demand
from .practical_device import RUNTIME_ENV, active, inventory, limits
from .practical_quality import review

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"teacher": ["teacher", "teacher-ordinary"], "s1": ["serial"],
          "s2": ["serial2"], "free": ["free", "free-ordinary"]}


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(inputs, models, sm, out):
    from layer_streaming.entry_manifest import SDPA
    from layer_streaming.attention_target import AttentionTarget
    AttentionTarget(sm)
    out.mkdir(parents=True)
    for filename in ("weights.sha256", "tokenizer.sha256"):
        shutil.copyfile(inputs/filename, out/filename)
    for src in sorted((inputs/"contracts").glob("*.json")):
        model, scene = src.stem.split("-", 1)
        base = inputs/model/scene
        original = load(base/"entry.json")
        spec = load(base/"case.json")
        case_check(spec)
        contract = load(src)
        check_contract(spec, contract, digest(base/"case.json"), digest(base/"entry.json"))
        path = (models/Path(original["checkpoint"]).name).resolve(strict=True)
        config = load(path/"config.json")
        case_check(spec, config["vocab_size"])
        frozen = dict(original, checkpoint=str(path), profile=SDPA, native=dict(original["native"], sm=sm))
        dest = out/model/scene
        dest.mkdir(parents=True)
        shutil.copyfile(base/"case.json", dest/"case.json")
        save(dest/"entry.json", frozen)
        save(dest/"contract.json", dict(contract, entry_sha256=digest(dest/"entry.json")))
        save(dest/"c8-entry.json",dict(frozen,profile="native_gather_sdpa"))
        save(dest/"c8-contract.json",dict(contract,entry_sha256=digest(dest/"c8-entry.json")))
    files = {p.relative_to(out).as_posix():digest(p) for p in out.rglob("*") if p.is_file()}
    demand(sum(k.endswith("/case.json") for k in files)==10, "incomplete suite")
    save(out/"inputs.json",files)
    print(digest(out/"inputs.json"))


def query(kind, fields, uuid):
    # minor_number is available in -q -x, not in this driver's CSV fields.
    if kind == "gpu" and "minor_number" in fields.split(","):
        device, = inventory(uuid).values()
        demand(device["uuid"] == uuid, "device identity changed")
        row, = query(kind, fields.replace("minor_number,", ""), uuid)
        row.insert(fields.split(",").index("minor_number"), device["minor"])
        return [row]
    result = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-"+kind+"="+fields,
                                      "--format=csv,noheader,nounits"], timeout=6, text=True)
    return list(csv.reader(result.splitlines(), skipinitialspace=True))


def inspect_card(uuid, device_minor, log, group=None, budget=None):
    budget = limits(budget or {})
    gpu, = query("gpu","uuid,minor_number,memory.free,memory.total,utilization.gpu",uuid)
    processes = query("compute-apps","gpu_uuid,pid,used_memory",uuid)
    log.write(json.dumps(dict(time=time.time(), gpu=gpu, processes=processes))+"\n")
    log.flush()
    demand(gpu[0]==uuid and gpu[1]==device_minor, "not the allocated GPU minor")
    for device, pid, _ in processes:
        try:
            ours = group is not None and device==uuid and os.getpgid(int(pid))==group
        except ProcessLookupError:
            ours = False
        demand(ours, "foreign compute process")
    free, total, utilization = map(int,gpu[2:])
    demand(budget["min_free_mib"] <= free <= total and 0 <= utilization <= 100, "invalid reading or insufficient safety margin")
    if group is None:
        demand(free>=max(total-budget["max_idle_used_mib"],budget["min_start_free_mib"]) and utilization==0, "device not idle or too small")


def score_status(report):
    return 0 if review(report) else 1


def run_case(args, *, diagnostic=None):
    env = os.environ.copy()
    binding = active(env)
    if diagnostic is not None:
        demand(args.action == "run" and binding.get("diagnostic")
               and env.get("CASCADE_DIAGNOSTIC_EVIDENCE") == "1", "unbound diagnostic campaign")
    minor, budget = binding["minor"], binding["limits"]
    uuid = args.uuid
    demand(binding["uuid"] == uuid, "requested UUID differs from authorization")
    demand(uuid.startswith("GPU-") and len(uuid)==40, "full allocated UUID required")
    demand(Path.cwd().resolve()==ROOT and not subprocess.check_output(["git","status","--porcelain"]),
           "start in clean checkout")
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if args.action=="bench":
        entry=load(args.entry)
    else:
        suite=args.inputs.resolve()
        demand(digest(suite/"inputs.json")==args.sha256,"wrong suite")
        for name,value in load(suite/"inputs.json").items():
            demand(digest(suite/name)==value,"input drift: "+name)
        src=suite/args.model/args.scene
        entry=load(src/"entry.json")
        if binding.get("mode")=="rental" and "dense_compute_mode" in entry["native"]:
            from .t07_campaign import authorized
            demand(diagnostic is not None and args.action=="run" and
                   authorized(panel=src,formal=args.out,out=args.out,action="formal")[0]==binding,
                   "a selected rental capture requires the active formal launch")
        case=src/"case.json"
        check_contract(load(case),load(src/"contract.json"),digest(case),digest(src/"entry.json"))
    out=args.out.resolve()
    out.mkdir(parents=True)
    demand(entry["native"]["sm"] == binding["sm"], "manifest and device architecture differ")
    c8_uuid = (args.action == "baseline" or (args.action == "bench" and entry["profile"]=="native_gather_sdpa")) and binding["visible"] == uuid
    save(out/"run.json",dict(session_id=binding["session_id"],device_minor=minor,uuid=uuid,head=head,
                             sm=binding["sm"], guard_sha256=digest(ROOT/"tools/practical_device.py"),
                             c8_external_uuid_admission=c8_uuid,
                             action=args.action,inputs=getattr(args,"sha256",None),
                             scope="SHARED",arguments=sys.argv,allocation=binding,
                             repeat_id=getattr(args,"repeat_id",None),created_ns=time.time_ns()))
    env.update(RUNTIME_ENV)
    env.pop("CASCADE_G5_AUTHORIZED",None)
    def stop(*_):
        raise InterruptedError("scheduler stop")
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    actors = {}
    inherited = binding.get("mode")=="rental" and diagnostic is not None
    with (out/"monitor.jsonl").open("x") as log:
        def invoke(name, cmd, *, device=True, repo=ROOT, score=False):
            demand(active(env) == binding, "authorization changed")
            if device:
                for _ in range(3):
                    demand(active(env) == binding, "authorization changed")
                    inspect_card(uuid,minor,log,budget=budget)
                    time.sleep(2)
            child_env=env.copy()
            if not device:
                child_env.update(CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
                for key in ("CASCADE_GPU_AUTHORIZED","CASCADE_DEVICE_BINDING","CASCADE_DEVICE_SHA256","ALLOCATED_GPU_UUID",
                            "CASCADE_DIAGNOSTIC_EVIDENCE"):
                    child_env.pop(key,None)
            with (out/(name+".log")).open("xb") as f:
                child=subprocess.Popen([sys.executable,"-B",*cmd],stdout=f,stderr=f,env=child_env,cwd=repo,start_new_session=not inherited)
                actors[name] = child.pid
                accepted = False
                try:
                    if diagnostic is not None:
                        diagnostic(name, child.pid, [sys.executable, "-B", *cmd], None)
                    while child.poll() is None:
                        demand(active(env) == binding, "authorization changed")
                        inspect_card(uuid,minor,log,(os.getpgrp() if inherited else child.pid) if device else 0,budget=budget)
                        time.sleep(1)
                    demand(child.returncode == 0 or (score and child.returncode == 1),
                           name+" failed: "+str(child.returncode))
                    inspect_card(uuid,minor,log,0,budget=budget)
                    if device:
                        time.sleep(2)  # let the last utilization sampling period finish
                    accepted = True
                    return child.returncode
                finally:
                    if child.poll() is None:
                        if inherited:
                            child.terminate()
                        else:
                            os.killpg(child.pid,signal.SIGTERM)
                        try:
                            child.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            if inherited:
                                child.kill()
                            else:
                                os.killpg(child.pid,signal.SIGKILL)
                            child.wait()
                    if diagnostic is not None:
                        diagnostic(name, child.pid, [sys.executable, "-B", *cmd], child.returncode,
                                   accepted=accepted)
        invoke("smoke",["-c","from tools.practical_device import smoke; smoke()"])
        if args.action=="bench":
            gate=load(args.qualification)
            demand(gate["gpu_uuid"]==uuid and gate["practical_pass"] is True and
                   gate["identity_pass"] is True,"wrong gate")
            invoke("bench",["-I",ROOT/"tools/practical_bench.py","run","--repo",args.repo,
                            "--entry",args.entry,"--workload",args.workload,"--qualification",
                            args.qualification,"--repeat-id",args.repeat_id,"--out",out/"trial"])
            demand(active(env) == binding, "allocation changed")
            save(out/"bench_complete.json",dict(trial_sha256=digest(out/"trial"/"raw.json"),
                 monitor_sha256=digest(out/"monitor.jsonl"),repeat_id=args.repeat_id,
                 run_sha256=digest(out/"run.json"),actors=actors))
            return 0
        baseline=args.action=="baseline"
        actor=ROOT
        options=[]
        manifest=src/"entry.json"
        contract=src/"contract.json"
        hf=out/"hf"
        if baseline:
            from .practical_score import c8_root
            actor=c8_root(args.repo)
            manifest=src/"c8-entry.json"
            contract=src/"c8-contract.json"
            hf=args.hf.resolve()
            ref=load(hf/"receipt.json")
            demand(ref["identity"]["entry_manifest_sha256"]==digest(src/"entry.json") and
                   ref["identity"]["device"]["gpu_uuid"]==uuid[4:].replace("-","").lower() and
                   ref["raw_sha256"]==digest(hf/"raw.pt"),"wrong baseline HF")
            options=["--repo",actor,"--reference-entry",src/"entry.json"]
        else:
            invoke("hf",["-m","tools.qualify_release_d2","hf","--case",case,"--checkpoint",entry["checkpoint"],
                         "--entry-manifest",src/"entry.json","--manifest",suite/"weights.sha256",
                         "--wheel",args.wheel.resolve(),"--sm",entry["native"]["sm"],
                         "--workspace-mib",str(entry["native"]["workspace_mib"]),
                         "--gpu-weight-mib",str(entry["limits"]["gpu_weight_budget_mib"]),"--output",out/"hf"])
        for name,roles in GROUPS.items():
            launch = (["-I",ROOT/"tools/practical_device.py","frozen-capture"] if baseline
                      else ["-m","tools.native_sdpa_capture"])
            invoke(name,[*launch,"--case",case,"--entry",manifest,
                         "--out",out/name,"--roles",*roles],repo=actor)
        rc=invoke("score",["-m","tools.practical_score",*options,"--hf",hf,"--contract",contract,
                        "--captures",*[out/k for k in GROUPS],"--out",out/"score"],device=False,score=True)
        result=load(out/"score"/"report.json")
        demand(rc == score_status(result) and active(env) == binding, "inconsistent score or allocation")
        from .practical_bench import check_service_rows
        rows = out/"score"/"rows.jsonl"
        demand(digest(rows) == result["rows_sha256"], "scoring rows changed")
        check_service_rows(result, load(case), rows)
        save(out/"complete.json",dict(actors=actors,status="PASS" if not rc else "NUMERICAL_OR_QUALITY_FAILURE",
             finished_ns=time.time_ns(), run_sha256=digest(out/"run.json"), hf=str(hf),
             hf_receipt_sha256=digest(hf/"receipt.json"), monitor_sha256=digest(out/"monitor.jsonl"),
             rows_sha256=result["rows_sha256"], report_sha256=digest(out/"score"/"report.json")))
        return rc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("prepare")
    a.add_argument("--inputs",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--models",type=Path,required=True)
    a.add_argument("--sm",required=True)
    for name in ("run","baseline","bench"):
        b=sub.add_parser(name)
        b.add_argument("--uuid",required=True)
        b.add_argument("--out",type=Path,required=True)
        if name!="run":
            b.add_argument("--repo",type=Path,required=True)
        if name=="bench":
            b.add_argument("--repeat-id",required=True,choices=("1","2","3"))
            for key in ("entry","workload","qualification"):
                b.add_argument("--"+key,type=Path,required=True)
            continue
        b.add_argument("--inputs",type=Path,required=True)
        b.add_argument("--model",choices=("llama","qwen"),required=True)
        b.add_argument("--scene",choices=("p128","whole","primary","holdout","dynamic","fresh","long512","long1024","long2048"),required=True)
        b.add_argument("--wheel" if name=="run" else "--hf",type=Path,required=True)
        b.add_argument("--sha256",required=True)
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.inputs,args.models,args.sm,args.out)
    else:
        try:
            return run_case(args)
        except Exception as error:
            print("STOP",repr(error),file=sys.stderr)
            return 2

if __name__=="__main__":
    sys.exit(main())
