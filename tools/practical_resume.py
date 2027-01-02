"""Run monitored single-device pairs, then optionally complete the model gates and SHARED timing.

The offline 'check' action never queries an accelerator or the scheduler.
Live runs receive an authorization from the environment launcher.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from . import practical_bench as bench
from .practical_campaign import GROUPS, ROOT, score_status
from .practical_bench import read, require, save, sha
from .practical_device import RUNTIME_ENV, active

MODELS = ("llama", "qwen")
FIRST = ("whole", "p128", "dynamic")
MORE = ("primary", "holdout", "fresh", "long512", "long1024", "long2048")
SUITE = FIRST + MORE


def commands(model, stage):
    for name in bench.TIMING:
        for repeat, order in enumerate((("c8","new"),("new","c8"),("c8","new")), 1):
            for variant in order:
                yield model, name, variant, str(repeat), stage/model/variant/"bench"/name/str(repeat)


def check_inputs(suite, digest):
    bench.check_suite(suite, digest)
    require(set(SUITE) == bench.REQUIRED, "inconsistent coverage")
    from .d2_coverage import check_contract
    from .release_d2_evidence import case_check
    from .d3_capture import workload
    from layer_streaming.attention_target import AttentionTarget
    target = None
    for model in MODELS:
        root = suite/model
        require(read(root/"whole"/"case.json")["requests"] == read(root/"p128"/"case.json")["requests"],
                "whole and p128 inputs differ")
        for scene in SUITE:
            src = root/scene
            case = read(src/"case.json")
            entry = read(src/"entry.json")
            target = target or AttentionTarget(entry["native"]["sm"])
            require(case["case_id"] == scene and entry["profile"] == bench.NEW
                    and entry["native"]["sm"] == target.sm
                    and read(src/"c8-entry.json") == dict(entry,profile=bench.OLD), "panel identity")
            case_check(case, read(Path(entry["checkpoint"])/"config.json")["vocab_size"])
            for prefix in ("","c8-"):
                check_contract(case,read(src/(prefix+"contract.json")),sha(src/"case.json"),sha(src/(prefix+"entry.json")))
        for name, scene in bench.TIMING.items():
            spec = bench.timing_input(root,name)
            workload(spec)
            for prefix, profile in (("",bench.NEW),("c8-",bench.OLD)):
                gate = dict(model=model, profile=profile, suite=str(suite))
                bench.check_timing(gate, read(root/scene/(prefix+"entry.json")), spec)


def guard_space(folder, src, baseline):
    """Bound full-vocabulary files, including HF in the candidate run. Refuse disk exhaustion."""
    entry = read(src/"entry.json")
    vocab = read(Path(entry["checkpoint"])/"config.json")["vocab_size"]
    rows = sum(len(r["prompt_ids"])+len(r["forced_ids"]) for r in read(src/"case.json")["requests"])
    need = (6 if baseline else 8)*4*vocab*rows + (22 << 30)
    require(shutil.disk_usage(folder).free > need, "insufficient disk space for untruncated captures")


def model_identity(inputs):
    from .qualify_native_varlen import freeze_checkpoint
    from .qualify_release_d2 import tokenizer_pin
    files = {}
    for model in MODELS:
        src = inputs/model
        entry = read(src/"whole"/"entry.json")
        root = Path(entry["checkpoint"])
        require(all(read(src/scene/"entry.json")["checkpoint"] == str(root)
                    and read(src/scene/"entry.json")["checkpoint_sha256"] == entry["checkpoint_sha256"]
                    for scene in SUITE), "inconsistent model identity")
        weights, _, _ = freeze_checkpoint(root, inputs/"weights.sha256", full=True)
        files[model] = dict(checkpoint=weights, tokenizer=tokenizer_pin(root))
    return files


def probe(binding, stage):
    """Run BF16 in a separate process. The controller never retains a CUDA context."""
    data = subprocess.check_output([sys.executable,"-B","-c",
             "from tools.practical_device import smoke; smoke()"],text=True,timeout=120)
    record = json.loads(data)
    save(stage/"probe.json",record)
    require(record["session_id"] == binding["session_id"] and record["bf16"] is True,
            "missing startup proof")
    bench.check_card(binding,record["card"])
    return record["card"]


def environment(args, binding, version, hardware):
    import torch
    drivers = subprocess.check_output(["nvidia-smi","-i",binding["uuid"],"--query-gpu=driver_version",
                                      "--format=csv,noheader"],text=True,timeout=6).strip()
    require(drivers and torch.version.cuda, "missing CUDA build identity")
    controls = ("CUBLAS_WORKSPACE_CONFIG","CUDA_MODULE_LOADING","CUDA_DEVICE_ORDER",
                "PYTORCH_CUDA_ALLOC_CONF","NVIDIA_TF32_OVERRIDE","TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "CUDA_LAUNCH_BLOCKING","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")
    return dict(version=version, wheel=sha(args.wheel), suite=args.sha256, uuid=binding["uuid"],
                visible=binding["visible"], card=hardware, guard=sha(ROOT/"tools/practical_device.py"),
                controls={name:os.environ.get(name) for name in controls},
                models=model_identity(args.inputs), node=binding["node"], sm=binding["sm"],
                mode=binding["mode"], policy_sha256=binding["policy_sha256"],
                limits=binding["limits"], device_name=binding["name"],minor=binding["minor"],
                pci=binding["pci"], driver=drivers, torch=str(torch.__version__), cuda=torch.version.cuda,
                build=hashlib.sha256(torch.__config__.show().encode()).hexdigest(), python=sys.version,
                packages={n:importlib.metadata.version(n) for n in
                          ("transformers","accelerate","tokenizers","safetensors","numpy")})


def run(cmd, *, cpu=False, may_fail=False):
    env = os.environ.copy()
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
        for key in ("CASCADE_GPU_AUTHORIZED","CASCADE_DEVICE_BINDING","CASCADE_DEVICE_SHA256","ALLOCATED_GPU_UUID"):
            env.pop(key,None)
    result = subprocess.run(list(map(str,cmd)),env=env)
    require(result.returncode == 0 or (may_fail and result.returncode == 1), "stage failure "+str(result.returncode))
    return result.returncode


def score_again(folder, src, out, repo):
    """Never accept a cached pass flag. Re-run the independent offline scorer from sealed payloads."""
    done = read(folder/"complete.json")
    options = ["--repo",repo,"--reference-entry",src/"entry.json"] if repo else []
    contract = src/("c8-contract.json" if repo else "contract.json")
    run([sys.executable,"-I","-B",ROOT/"tools/practical_score.py",*options,"--hf",done["hf"],
         "--contract",contract,"--captures",*[folder/k for k in GROUPS],"--out",out],cpu=True)
    original = folder/"score"/"report.json"
    require(read(out/"report.json") == read(original) and sha(original) == done["report_sha256"]
            and sha(out/"rows.jsonl") == sha(original.with_name("rows.jsonl")) == done["rows_sha256"],
            "cached result not reproducible")


def find_pass(root, identity, model, scene, variant, gate, actor, hf, log):
    for prior in sorted(root.iterdir(),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        folder = prior/model/variant/scene
        if not (folder/"complete.json").is_file():
            continue
        done = read(folder/"complete.json")
        if done["status"] != "PASS" or read(prior/"environment.json") != identity:
            continue
        if hf is not None and Path(done["hf"]) != hf:
            continue
        data = read(Path(done["hf"])/"receipt.json")["identity"]
        binding = read(prior/"allocation.json")
        original = read(folder/"run.json")
        witness = read(prior/"probe.json")
        require(binding == original["allocation"] and binding["session_id"] == prior.name
                and all(binding[k] == identity[k] for k in
                        ("uuid","minor","pci","visible","sm","mode","node","policy_sha256","limits"))
                and binding["name"] == identity["device_name"] and original["guard_sha256"] == identity["guard"]
                and original["c8_external_uuid_admission"] == (variant=="c8" and binding["visible"]==binding["uuid"])
                and witness["session_id"] == prior.name and witness["bf16"] is True
                and witness["card"] == identity["card"] == data["device"]
                and (variant == "c8" or Path(done["hf"]) == folder/"hf"),
                "cached execution identity mismatch")
        require(all(data[k] == v for k,v in identity["models"][model].items())
                and data["python"] == identity["python"] and data["device"]["torch"] == identity["torch"]
                and data["device"]["cuda_build"] == identity["cuda"]
                and data["transformers"] == identity["packages"]["transformers"], "HF environment drift")
        file = folder/"score"/"report.json"
        bound = dict(gate,reports={str(file):sha(file)})
        bench.validate_reports(bound,bench.checkout(actor),actor,single=scene)
        score_again(folder,Path(gate["suite"])/model/scene,log,actor if variant == "c8" else None)
        return folder


def capture(args, state, model, scene, variant):
    stage, identity, chosen = state
    baseline = variant == "c8"
    actor = args.c8 if baseline else ROOT
    src = args.inputs/model/scene
    hf = chosen[model,"new",scene]/"hf" if baseline else None
    uid = identity["uuid"]
    gate = dict(head=bench.C8 if baseline else identity["version"][0], gpu_uuid=uid, model=model,
                profile=bench.OLD if baseline else bench.NEW, controller=identity["version"][0],
                suite=str(args.inputs), suite_sha256=args.sha256, wheel_sha256=identity["wheel"],
                checkpoint_sha256=read(src/"entry.json")["checkpoint_sha256"])
    folder = find_pass(stage.parent,identity,model,scene,variant,gate,actor,hf,stage/"rescored"/model/variant/scene)
    reused = folder is not None
    if not reused:
        guard_space(stage,src,baseline)
        folder = stage/model/variant/scene
        options = ["baseline","--repo",actor,"--hf",hf] if baseline else ["run","--wheel",args.wheel]
        rc = run([sys.executable,"-B","-m","tools.practical_campaign",*options,"--uuid",uid,
                  "--model",model,"--scene",scene,"--inputs",args.inputs,"--sha256",args.sha256,"--out",folder],
                 may_fail=True)
    else:
        rc = 0
    report = read(folder/"score"/"report.json")
    done = read(folder/"complete.json")
    require(rc == score_status(report) and (done["status"] == "PASS") == (rc == 0)
            and done["report_sha256"] == sha(folder/"score"/"report.json"), "incomplete capture")
    require(report["card"] == identity["card"], "runtime device or math settings changed")
    chosen[model,variant,scene] = folder
    record = dict(model=model, scene=scene, variant=variant, reused=reused, path=str(folder),
                  fixed=report["fixed_trajectory_pass"], service=report["service_quality"]["status"],
                  strict=report["strict"], status=done["status"])
    print(json.dumps(record),flush=True)
    with (stage/"cases.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")
    return rc


def category(stage, name):
    # All experiment stages use the same version / UUID / session suffix.
    return stage.parents[3]/name/stage.relative_to(stage.parents[2])


def compare_primary(stage, chosen, model):
    from .practical_pair import compare_cases
    pair = [chosen[model,"new",s] for s in ("whole","p128")]
    result = compare_cases(*pair,category(stage,"03_numerical_diagnosis")/model)
    return int(result["hf"]["different_rows"] != 0)


def qualify(args, state, model, variant):
    stage, identity, chosen = state
    dest = stage/model/variant/"gate.json"
    dest.parent.mkdir(exist_ok=True,parents=True)
    actor = args.c8 if variant == "c8" else ROOT
    run([sys.executable,"-I","-B",ROOT/"tools/practical_bench.py","qualify","--repo",actor,
         "--uuid",identity["uuid"],"--inputs",args.inputs,"--sha256",args.sha256,"--model",model,
         "--wheel",args.wheel,"--reports",*[chosen[model,variant,s]/"score"/"report.json" for s in SUITE],
         "--out",dest],cpu=True)


def timing(args, state, model):
    stage, identity, _ = state
    paths = {}
    perf = category(stage,"05_performance")
    (perf/model).mkdir(parents=True)
    for name in bench.TIMING:
        paths[name] = perf/model/(name+".json")
        save(paths[name],bench.timing_input(args.inputs/model,name))
    for _,name,variant,repeat,folder in commands(model,perf):
        baseline = variant == "c8"
        repo = args.c8 if baseline else ROOT
        manifest = args.inputs/model/bench.TIMING[name]/("c8-entry.json" if baseline else "entry.json")
        run([sys.executable,"-B","-m","tools.practical_campaign","bench","--uuid",identity["uuid"],
             "--entry",manifest,"--workload",paths[name],"--qualification",stage/model/variant/"gate.json",
             "--repo",repo,"--out",folder,"--repeat-id",repeat])
        if repeat == "3" and variant == "new":
            def group(side):
                return [perf/model/side/"bench"/name/str(n) for n in (1,2,3)]
            run([sys.executable,"-I","-B",ROOT/"tools/practical_bench.py","paired",
                 "--c8",*group("c8"),"--practical",*group("new"),"--out",perf/model/(name+"-shared.json")],
                cpu=True)


def natural(args, state, model):
    """New holdout texts plus controlled stop requests, before any timing."""
    from .practical_natural import validate
    stage, identity, _ = state
    root = category(stage,"07_service")/model/"natural"
    ref = root/"hf"
    delivered = root/"installed"
    manifest = args.inputs/model/"fresh"/"entry.json"
    binding = active(os.environ)
    run([sys.executable,"-B","-m","tools.practical_natural","--manifest",manifest,"--output",ref])
    run([args.installed_python,"-I","-B",ROOT/"tools/entry_probe.py","--manifest",manifest,
         "--requests",ref/"requests.json","--natural-expected",ref/"expected.json",
         "--wheel",args.wheel,"--uuid",binding["uuid"],"--out",delivered])
    require(binding == active(os.environ), "natural delivery authorization changed")
    ok = validate(ref, manifest, delivered, binding=binding, identity=identity)
    print("natural",model,"PASS" if ok else "INVESTIGATE",flush=True)
    return int(not ok)


def short_observation(args, stage, identity, model):
    """Keep the same monitored site grant and frozen dynamic inputs as D2."""
    import time
    from .practical_launch import release_command
    binding = active(os.environ)
    require(binding["uuid"] == identity["uuid"] and binding["session_id"] == stage.name,
            "D1 session or card changed")
    root = category(stage, "07_service")/model/"d1-short"
    cmd = release_command("d1-short", model, args.inputs, root, binding, now=time.time())
    run(cmd)
    log = root/"diagnostic.jsonl"
    with log.open(encoding="utf8") as stream:
        events = [json.loads(line) for line in stream]
    first, last = events[0], events[-1]
    drains = [e["snapshot"] for e in events if e["event"] == "drain"]
    cfg = read(args.inputs/model/"dynamic"/"entry.json")
    require(binding == active(os.environ) and first["event"] == "identity" and not first["dirty"]
            and first["git"] == identity["version"] and first["runtime"]["card"]["uuid"] == binding["uuid"]
            and first["entry"]["profile"] == bench.NEW
            and first["entry"]["checkpoint_sha256"] == cfg["checkpoint_sha256"]
            and first["workload"] == bench.timing_input(args.inputs/model, "dynamic")
            and last["event"] == "finished" and last["status"] == "D1_SHORT_DIAGNOSTIC_ONLY"
            and len(drains) == 2 and drains == last["drains"]
            and all(d["route_evidence"]["setup"]["session_id"] == binding["session_id"] for d in drains),
            "missing or unbound D1 diagnostic")
    save(root/"evidence.json",dict(scope=last["status"], sha256=sha(log), session_id=stage.name,
                                   uuid=binding["uuid"], model=model))


def proceed(args, stage, identity):
    chosen = {}
    state = stage,identity,chosen
    failures = 0
    models = (args.model,) if getattr(args, "model", None) else MODELS
    if args.phase == "short":
        for model in models:
            short_observation(args, stage, identity, model)
        for model in models:
            for scene in (*FIRST, "holdout"):
                if capture(args, state, model, scene, "new"):
                    return 1
                if scene == "p128" and compare_primary(stage, chosen, model):
                    return 1
        return 0
    for model in models:
        for scene in FIRST:
            failures += capture(args,state,model,scene,"new")
        failures += compare_primary(stage,chosen,model)
    if failures or args.phase == "pairs":
        return failures
    for model in models:
        for scene in MORE:
            failures += capture(args,state,model,scene,"new")
    if failures or args.phase == "numerical":
        return failures
    for model in models:
        qualify(args,state,model,"new")
        failures += natural(args,state,model)
    if failures or args.phase == "ready":
        return failures
    for model in MODELS:
        for scene in SUITE:
            failures += capture(args,state,model,scene,"c8")
    if failures:
        return failures
    for model in MODELS:
        qualify(args,state,model,"c8")
    for model in MODELS:
        timing(args,state,model)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("check","short","pairs","numerical","ready","all"))
    p.add_argument("--installed-python",type=lambda value:Path(value).absolute())
    p.add_argument("--model",choices=MODELS)
    for key in ("inputs","c8","wheel","out"):
        p.add_argument("--"+key,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--sha256",required=True)
    a = p.parse_args()
    if a.model and a.phase != "ready":
        p.error("--model is for the single-model readiness gate only")
    if a.phase in ("ready","all") and (not a.installed_python or not a.installed_python.is_file()):
        p.error("provide --installed-python to check the installed CLI and HTTP service")
    require(Path.cwd() == ROOT,"use the clean candidate root")
    version = bench.checkout(ROOT)
    require(bench.checkout(a.c8)[0] == bench.C8 and version[0] != bench.C8, "wrong branch")
    check_inputs(a.inputs,a.sha256)
    from .qualify_release_d2 import wheel_pin
    wheel = wheel_pin(a.wheel)
    if a.phase == "check":
        a.out.mkdir(parents=True,exist_ok=False)
        save(a.out/"offline.json",dict(scope="CPU_ONLY", models=list(MODELS), scenes=list(SUITE),
             checkpoints=model_identity(a.inputs),
             wheel=wheel, version=version, suite=a.sha256, timing=[list(row[:4])
                 for model in MODELS for row in commands(model,a.out)]))
        return 0
    binding = active(os.environ)
    os.environ.update(RUNTIME_ENV)
    require(binding["sm"] == read(a.inputs/MODELS[0]/"whole"/"entry.json")["native"]["sm"], "wrong suite SM")
    stage = a.out/version[0]/binding["uuid"]/binding["session_id"]
    stage.mkdir(parents=True,exist_ok=False)
    save(stage/"allocation.json",binding)
    print(stage,flush=True)
    try:
        identity = environment(a,binding,version,probe(binding,stage))
        save(stage/"environment.json",identity)
        failures = proceed(a,stage,identity)
        require(active(os.environ) == binding and bench.checkout(ROOT) == version, "assignment or source changed")
        save(stage/"summary.json",dict(scope="SHARED",phase=a.phase,failures=failures,
             gpu_uuid=binding["uuid"],status="NUMERICAL_OR_QUALITY_FAILURE" if failures else "COMPLETED"))
        return int(bool(failures))
    except BaseException:
        save(stage/"failure.json",dict(scope="SHARED",phase=a.phase,reason=traceback.format_exc()))
        raise


if __name__ == "__main__":
    sys.exit(main())
