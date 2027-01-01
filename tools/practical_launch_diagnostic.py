"""Diagnostics reuse the site launcher's policy, locked selector, monitor and process-group cleanup."""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import signal
import subprocess
import sys
import traceback

from .practical_device import RUNTIME_ENV, require
from .practical_diagnostic import check_replay_start, initial_budget, plan_cases, schedule
from .practical_diagnostic_plan import PROFILE, SCHEMA, Window, check_budget, require_replay


@contextmanager
def work_time(window):
    """Stop even during blocked selection, a child stage, a monitor query or a hung scorer."""
    if window is None:
        yield
        return
    def expired(*_):
        raise TimeoutError("diagnostic reached the exit reserve")
    require(hasattr(signal, "setitimer") and signal.getitimer(signal.ITIMER_REAL) == (0., 0.),
            "a dedicated supervised process with a free deadline timer is required")
    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, window.check())
        yield
        window.check()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def prepare(*, phase, config, source, paths, version, parent, folder, model, scene, seconds, reserve, replay):
    """Run explicit CPU-only preflight before the first possible device or scheduler query."""
    from .practical_launch import digest, load, save
    check_budget(seconds, reserve)
    require(config.get("limits",{}).get("min_start_free_mib",22528) >= 22528,
            "diagnostic requires at least 22528 MiB of starting free memory")
    spec = None
    if replay is not None:
        require(model is None and scene is None, "a replay selects exactly its recorded model and scene")
        spec = check_replay_start(replay)
        model, scene = spec["model"], spec["scene"]
    cases = plan_cases(model, scene, config.get("matrix","full"))
    window = None if phase == "diagnostic-plan" else Window.start(seconds, reserve, config, parent)
    plan_path = (folder/"diagnostic-plan.json").absolute()
    cmd = [sys.executable, "-B", "-m", "tools.practical_diagnostic", "plan",
           "--config", source, "--plan", plan_path]
    if model:
        cmd += ["--model",model,"--scene",scene]
    cpu = dict(parent, **RUNTIME_ENV, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void")
    for key in ("CASCADE_GPU_AUTHORIZED","ALLOCATED_GPU_UUID","CASCADE_DEVICE_BINDING",
                "CASCADE_DEVICE_SHA256","CASCADE_DIAGNOSTIC_EVIDENCE","CASCADE_G5_AUTHORIZED"):
        cpu.pop(key, None)
    with (folder/"diagnostic-preflight.log").open("xb") as stream:
        subprocess.run(cmd, env=cpu, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       timeout=window.check() if window else None)
    plan = load(plan_path)
    require(plan["schema"] == SCHEMA and plan["qualification"] is False and plan["version"] == version
            and plan["cases"] == [list(item) for item in cases] and plan["profile"] == PROFILE
            and plan["wheel"]["sha256"] == config["wheel_sha256"]
            and plan["suite_sha256"] == config["suite_sha256"] and plan["sm"] == config["sm"]
            and plan["paths"] == {k:str(paths[k]) for k in ("wheel","inputs","c8")}, "preflight identity changed")
    if spec is not None:
        require_replay(spec, plan)
    setup = dict(plan=str(plan_path), plan_sha256=digest(plan_path), seconds=seconds, reserve_seconds=reserve,
                 out=str(paths["out"]/"03_numerical_diagnosis"), window=asdict(window) if window else None,
                 order=[list(item) for item in schedule(cases)], replay_sha256=digest(replay) if replay is not None else None,
                 replay_uuid=spec["original_uuid"] if spec is not None else None)
    save(folder/"diagnostic-request.json", setup)
    if window is not None:
        if window.check() < initial_budget(cases):
            raise TimeoutError("insufficient time for both D1 drains and the first diagnostic")
        minimum = max(plan["panels"][k]["minimum_free_disk_bytes"]
                      for k in ("llama/dynamic", "qwen/dynamic", "/".join(cases[0])))
        require(shutil.disk_usage(folder).free > minimum, "insufficient evidence space before selection")
        allowed = config["authorization"].get("host_memory_mib")
        if allowed is not None:
            need = max(p["service"]["ranks"][0]["streaming_budget"]["host_total_bytes"]
                       for p in plan["panels"].values())
            require(type(allowed) is int and allowed*2**20 >= need, "insufficient site host memory grant")
    print("Diagnostic order", setup["order"], "exit reserve", reserve, "seconds", flush=True)
    return setup, window


def verify_closed(stage, summary, binding):
    """Reconcile worker decisions and receipts after its supervised group has exited."""
    from .practical_launch import load, digest
    require(load(stage/"allocation.json") == binding
            and load(stage/"plan.json") == load(Path(binding["diagnostic"]["plan"])),
            "worker plan or allocation changed")
    with (stage/"progress.jsonl").open(encoding="utf8") as stream:
        progress = list(map(json.loads, stream))
    rows = summary["completed"]
    require(len(progress) == 2*len(rows), "unexpected error, missing or extra progress event")
    for index, row in enumerate(rows):
        start, end = progress[2*index:2*index+2]
        model, scene, proof = row["model"], row["scene"], row["evidence"]
        require(start["event"] == "START" and start["model"] == model and start["scene"] == scene
                and end["event"] == "VERIFIED" and 0 < start["at_ns"] <= end["at_ns"]
                and {k:v for k,v in end.items() if k not in ("event","at_ns")} == row
                and proof["session_id"] == binding["session_id"], "diagnostic progress disagrees with summary")
        if scene == "d1":
            root = stage/model/"d1"
            require(proof == load(root/"evidence.json") and proof["uuid"] == binding["uuid"]
                    and proof["status"] == "D1_SHORT_DIAGNOSTIC_ONLY" and proof["drains"] == 2
                    and proof["sha256"] == digest(root/"diagnostic.jsonl"), "unbound D1 receipt")
            continue
        root = stage/model/"new"/scene
        complete = load(root/"complete.json")
        require(proof["status"] == "DIAGNOSTIC_ONLY" and complete["status"] == "PASS"
                and proof["complete_sha256"] == digest(root/"complete.json")
                and proof["report_sha256"] == digest(root/"score"/"report.json")
                and proof["rows_sha256"] == digest(root/"score"/"rows.jsonl")
                and proof["device_sha256"] == digest(root/"device-review.json"),
                "incomplete diagnostic score")
        review = load(root/"device-review.json")
        require(review["status"] == "PASS" and review["passed"] is True
                and review["session_id"] == binding["session_id"] and review["gpu_uuid"] == binding["uuid"]
                and review["case_id"] == scene, "changed device verdict")
        if scene == "p128" and [model,"whole"] in summary["order"]:
            require(proof["pair"]["passed"] is True
                    and proof["pair"]["sha256"] == digest(stage/model/"paired"/"summary.json"),
                    "missing or changed independent paired HF receipt")
        with (root/"commands.jsonl").open(encoding="utf8") as stream:
            commands = list(map(json.loads, stream))
        actors = ["smoke","hf","teacher","s1","s2","free","score"]
        require(len(commands) == 2*len(actors), "unexpected diagnostic subprocess count")
        for i, arm in enumerate(actors):
            started, exited = commands[2*i:2*i+2]
            require(started["event"] == "START" and exited["event"] == "EXIT"
                    and started["stage"] == arm == exited["stage"]
                    and started["pid"] == complete["actors"][arm] == exited["pid"]
                    and exited["accepted"] is True and type(exited["rc"]) is int and exited["rc"] == 0
                    and exited["log_sha256"] == digest(root/(arm+".log")), "unverified actor exit")


def run(supervise, config, source, parent, env, binding, folder, version):
    from .practical_launch import save, load, digest
    grant = binding["diagnostic"]
    plan = Path(grant["plan"])
    root = Path(grant["out"])
    require(grant["plan_sha256"] == digest(plan) and grant["replay_uuid"] in (None, binding["uuid"]),
            "unbound plan or changed replay device")
    # The evidence flag is not a grant. The worker must verify the live lease and its pinned plan.
    env = dict(env, CASCADE_DIAGNOSTIC_EVIDENCE="1")
    stage = root/version[0]/binding["uuid"]/binding["session_id"]
    cmd = [sys.executable, "-B", "-u", "-m", "tools.practical_diagnostic", "worker",
           "--plan", plan, "--out", root]
    with work_time(Window(**grant["window"])):
        supervise(cmd, config, source, parent, env, binding, folder, "diagnostic")
    summary = load(stage/"summary.json")
    expected = [list(row) for row in grant["order"]]
    require(summary["schema"] == SCHEMA and summary["scope"] == "DIAGNOSTIC_ONLY"
            and summary["status"] == "COMPLETED" and summary["qualification"] is False
            and summary["plan_sha256"] == grant["plan_sha256"] == digest(plan)
            and summary["session_id"] == binding["session_id"] and summary["uuid"] == binding["uuid"]
            and not (stage/"failure.json").exists() and not summary["not_run"] and summary["order"] == expected
            and [[r["model"], r["scene"]] for r in summary["completed"]] == expected
            and all(r["evidence"]["passed"] is True for r in summary["completed"]),
            "incomplete or failed bounded diagnostic")
    verify_closed(stage, summary, binding)
    save(folder/"diagnostic-completed.json", dict(scope="DIAGNOSTIC_ONLY", qualification=False,
         summary_sha256=digest(stage/"summary.json"), stage=str(stage), session_id=binding["session_id"]))


def preserve(folder, failed, version, binding):
    """Run only after the supervisor has stopped the owned group. Never rewrite child evidence."""
    from .practical_launch import save, digest
    if not binding or not binding.get("diagnostic"):
        return
    stage = Path(binding["diagnostic"]["out"])/version[0]/binding["uuid"]/binding["session_id"]
    index = {}
    try:
        for root in (folder, stage):
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    index[str(path)] = dict(bytes=path.stat().st_size, sha256=digest(path))
    except BaseException:
        save(failed/"seal-error.json", dict(reason=traceback.format_exc()))
    save(failed/"preserved.json", dict(scope="DIAGNOSTIC_ONLY", qualification=False, stage=str(stage),
         session_id=binding["session_id"], files=index, inventory_complete=not (failed/"seal-error.json").exists()))
