"""Bounded, fail-fast experiment worker. Live work requires the site launcher's current lease."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from . import practical_bench as bench
from . import practical_campaign as campaign
from . import practical_resume as resume
from .practical_campaign import GROUPS, ROOT, load, save
from .practical_device import active, require
from .practical_diagnostic_plan import (CORE, EXTENSIONS, G2, G4, PROFILE, SCHEMA, Window, build_plan,
    digest_value, plan_cases, rank_receipt, replay_spec)

# Initial admission estimates in seconds, not timeouts or measured performance.
# Once observed, use at least the cost of a similar completed case with 25% headroom.
ESTIMATES = {"d1": 180, "whole": 180, "p128": 210, "dynamic": 480, "long512": 240,
             "long1024": 300, "long2048": 480, "primary": 600, "holdout": 300, "fresh": 240}


def event(path, name, **fields):
    row = dict(event=name, at_ns=time.time_ns(), **fields)
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, allow_nan=False)+"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return row


def schedule(cases):
    cases = tuple(map(tuple, cases))
    require(cases in (CORE + EXTENSIONS,G2,G4) or (len(cases) == 1 and cases == plan_cases(*cases[0])),
            "unbound diagnostic order")
    return [(m, "d1") for m in resume.MODELS] + list(cases)


def run_suite(stage, cases, *, remaining, run_d1, run_case, pair, guard):
    """Stop on the first missing proof, exception, budget boundary or negative decision."""
    order = schedule(cases)
    journal = stage/"progress.jsonl"
    records = []
    observed = []
    current = None
    def summary(status):
        return dict(schema=SCHEMA, scope="DIAGNOSTIC_ONLY", qualification=False, status=status,
                    order=order, completed=records, not_run=order[len(records):])
    try:
        for model, scene in order:
            current = None
            guard()
            need = ESTIMATES[scene]
            if observed and scene != "d1":
                # The upper median avoids extrapolating from the fastest first pair.
                need = max(need, math.ceil(1.25 * sorted(observed)[len(observed)//2]))
            left = remaining()
            require(type(left) in (int, float) and math.isfinite(left), "invalid remaining diagnostic budget")
            if left < need:
                event(journal, "NOT_RUN_BUDGET", model=model, scene=scene, remaining=left, estimate=need)
                return summary("STOPPED_BUDGET")
            current = (model, scene)
            event(journal, "START", model=model, scene=scene, remaining=left, estimate=need)
            started = time.monotonic()
            evidence = run_d1(model) if scene == "d1" else run_case(model, scene)
            require(isinstance(evidence, dict) and evidence.get("passed") is True,
                    "missing or negative diagnostic evidence for "+model+"/"+scene)
            if scene == "p128" and (model, "whole") in order:
                comparison = pair(model)
                require(isinstance(comparison, dict) and comparison.get("passed") is True,
                        "independent HF whole/p128 mismatch")
                evidence = dict(evidence, pair=comparison)
            guard()
            left = remaining()
            require(type(left) in (int, float) and math.isfinite(left) and left > 0,
                    "diagnostic reached cleanup reserve")
            elapsed = time.monotonic()-started
            if scene != "d1":
                observed.append(elapsed)
            row = dict(model=model, scene=scene, elapsed_seconds=elapsed, evidence=evidence)
            event(journal, "VERIFIED", **row)
            records.append(row)
        return summary("COMPLETED")
    except BaseException:
        event(journal, "FAILED", current=current, reason=traceback.format_exc())
        failure = summary("FAILED")
        failure.update(failed=current, not_run=order[len(records)+int(current is not None):], reason=traceback.format_exc())
        save(stage/"failure.json", failure)
        raise


def check_d1_log(path, *, binding, version, panel, spec):
    """Join live D1 attestations to this launch. A short run never issues a soak result."""
    from layer_streaming.resource_accounting import _check_drain_samples
    from .soak_route_proof import verify_work
    with path.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    events = [r["event"] for r in rows]
    expected = ["identity", "isolated_serial_reference", "wave", "wave", "warmup_complete",
                "drain", "wave", "wave", "drain", "finished"]
    require(events and events[0] == "identity" and events[-1] == "finished"
            and [e for e in events if e != "aten_sample"] == expected, "incomplete D1 sequence or error event")
    first, last = rows[0], rows[-1]
    runtime, entry = first["runtime"], first["entry"]
    require(first["git"] == version and not first["dirty"] and first["workload"] == spec
            and runtime["device_type"] == "cuda" and runtime["card"]["uuid"] == binding["uuid"]
            and entry["device"] == "cuda:0" and entry["profile"] == PROFILE
            and entry["checkpoint_sha256"] == panel["checkpoint_sha256"]
            and entry["native"] == panel["native"] and entry["native"]["sm"] == binding["sm"]
            and entry["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=PROFILE)
            and entry["executor"] == panel["paths"]["executor"] and entry["production_admitted"] is False
            and entry["writer"] == panel["service"]["native_phased_decode"]["planned_writer"]
            and entry["writer"]["name"] == panel["paths"]["writer"]
            and all(entry["configured_limits"][k] == v for k,v in panel["controls"].items())
            and entry["plan_sha256"] == digest_value({k:v for k,v in entry.items() if k != "plan_sha256"}),
            "D1 runtime, entry or checkpoint drift")
    drains = [r["snapshot"] for r in rows if r["event"] == "drain"]
    ids = [r["id"] for r in spec["requests"]]
    counts = dict(submitted=2*len(ids)+1, finished=2*len(ids), cancelled=1, failed=0,
                  replacements=1, cross_page=1, mixed_lengths=1)
    require(last["status"] == "D1_SHORT_DIAGNOSTIC_ONLY" and last["drains"] == drains
            and last["counters"] == counts, "missing D1 measured replacement or drain")
    _check_drain_samples(drains, last["counters"], gpu=True)
    serial, = [r["tokens"] for r in rows if r["event"] == "isolated_serial_reference"]
    require(set(serial) == set(ids) and all(len(serial[r["id"]]) == r["max_new_tokens"]
            and all(type(token) is int and token >= 0 for token in serial[r["id"]]) for r in spec["requests"]),
            "incomplete D1 independent serial reference")
    for cut, row in zip((True, False, True, False), (r for r in rows if r["event"] == "wave"), strict=True):
        require(row["cut"] is cut and [v[0] for v in row["requests"]] == ids+ids[:int(cut)]
                and all(v[2] == ("cancelled" if cut and i == 0 else "finished")
                        for i, v in enumerate(row["requests"]))
                and all(v[3] and v[3] == serial[v[0]][:len(v[3])]
                        and (len(v[3]) < len(serial[v[0]]) if cut and i == 0 else v[3] == serial[v[0]])
                        for i, v in enumerate(row["requests"])), "incomplete D1 wave")
    source = {k:first[k] for k in ("git", "dirty", "source_sha256", "driver_sha256")}
    for snap in drains:
        live, receipt = snap["run_identity"], snap["route_evidence"]
        setup = receipt["setup"]
        require(live["entry"] == entry and live["source"] == source and live["hardware"] == runtime["card"]
                and setup["session_id"] == binding["session_id"] and setup["runtime_digest"] == digest_value(runtime)
                and all(setup[k] == panel["provider"][k] for k in ("geometry", "layers", "execution"))
                and receipt["completed_layer_events"] > 0
                and receipt["dispatch"]["fallback_calls"] == receipt["dispatch"]["reference_fallback_calls"] == 0,
                "D1 drain session, source, route or physical geometry changed")
    require(drains[1]["route_evidence"]["owners"]-drains[0]["route_evidence"]["owners"] == counts["submitted"],
            "unaccounted D1 owners")
    samples = [r for r in rows if r["event"] == "aten_sample"]
    require({r["phase"] for r in samples} == {"prefill","decode"}, "missing D1 physical samples")
    for row in samples:
        verify_work(row, PROFILE, panel["provider"]["layers"], tuple(panel["provider"]["geometry"]), profiled=True)
    return dict(passed=True, status=last["status"], drains=2, sha256=bench.sha(path),
                session_id=binding["session_id"], uuid=binding["uuid"])


def device_stage(folder, *, panel):
    from .practical_device_evidence import validate_device_stage
    result = validate_device_stage(folder, case=load(panel/"case.json"), entry=load(panel/"entry.json"))
    require(isinstance(result, dict) and result.get("passed") is True, "missing stage device proof")
    return result


def validate_case(folder, *, panel, identity, binding, model, scene, verify=False):
    """The same raw hashes, six per-phase denominators, monitors and service paths as the full gate."""
    from .practical_device_evidence import validate_device_evidence
    case, entry = load(panel/"case.json"), load(panel/"entry.json")
    run = load(folder/"run.json")
    done = load(folder/"complete.json")
    path = folder/"score"/"report.json"
    report = load(path)
    hf = load(folder/"hf"/"receipt.json")
    ref = hf["identity"]
    version = identity["version"]
    require(panel.name == scene and panel.parent.name == model and case["case_id"] == scene
            and run["allocation"] == binding and run["guard_sha256"] == identity["guard"]
            and run["c8_external_uuid_admission"] is False
            and Path(done["hf"]) == folder/"hf" and report["card"] == identity["card"]
            and ref["source"]["tree"] == version[1] and ref["python"] == identity["python"]
            and ref["transformers"] == identity["packages"]["transformers"]
            and all(ref[k] == v for k,v in identity["models"][model].items())
            and identity["policy_sha256"] == binding["policy_sha256"]
            and identity["uuid"] == binding["uuid"] and report["checkpoint"] == entry["checkpoint_sha256"],
            "different case, model, isolated HF, assignment, version or runtime")
    actors = done["actors"]
    require(set(actors) == {"smoke", "hf", "score", *GROUPS}
            and all(type(v) is int and v > 0 for v in actors.values()) and len(set(actors.values())) == len(actors)
            and hf["pid"] == actors["hf"], "expected independent reference and candidate processes")
    end = hf["ended_ns"]
    require(type(end) is int and 0 < hf["started_ns"] < end, "unbound HF interval")
    for group, roles in GROUPS.items():
        info = load(folder/group/"observed.json")
        require(end <= info["started_ns"] < info["ended_ns"], "overlapping reference or capture processes")
        end = info["ended_ns"]
        require(set(info["roles"]) == set(roles) and info["session_id"] == binding["session_id"]
                and info["policy_sha256"] == binding["policy_sha256"] and info["pid"] == actors[group]
                and all(Path(report["captures"][k]["path"]) == folder/group/(k+".pt") for k in roles),
                "foreign capture or execution group")
        for key in roles:
            service = info["roles"][key]["entry"]
            require(service["runtime"] == "layer_streaming.mixed_runtime.MixedDtypeRuntime"
                    and service["executor"] == ("layer_streaming.qwen3.Qwen3DecodeExecutor" if model == "qwen"
                                                else "layer_streaming.llama31.Llama31DecodeExecutor")
                    and service["writer"]["name"] == "native_cuda_kv" and service["device"] == "cuda:0"
                    and service["dtype"] == "torch.bfloat16" and service["native"] == entry["native"]
                    and service["phase_providers"] == dict(prefill="gather_sdpa_prefill", decode=PROFILE)
                    and service["production_admitted"] is False, "unexpected Native execution path")
    proof = validate_device_evidence(folder, case=case, entry=entry)
    require(isinstance(proof, dict) and proof.get("passed") is True, "missing or failed device evidence")
    if verify:
        require(digest_value(load(folder/"device-review.json"))==digest_value(proof),
                "saved device verdict differs from replay")
    else:
        save(folder/"device-review.json", proof)
    require(proof["status"] == done["status"] == "PASS", "numerical or quality gate failed")
    gate = dict(head=version[0], gpu_uuid=binding["uuid"], model=model, profile=PROFILE, controller=version[0],
                suite=str(panel.parents[1]), suite_sha256=identity["suite"], wheel_sha256=identity["wheel"],
                checkpoint_sha256=entry["checkpoint_sha256"], reports={str(path):bench.sha(path)})
    require(bench.validate_reports(gate, version, ROOT, single=scene) == identity["card"],
            "missing active launch, numerical or execution receipt")
    return dict(passed=True, status="DIAGNOSTIC_ONLY", session_id=binding["session_id"],
                report_sha256=bench.sha(path), complete_sha256=bench.sha(folder/"complete.json"),
                device_sha256=bench.sha(folder/"device-review.json"), rows_sha256=report["rows_sha256"])


def archive_inputs(stage, plan):
    """Include raw input bytes, contracts, tokenizer and shard inventories before running a case."""
    source, target = Path(plan["paths"]["inputs"]), stage/"inputs"
    items = {name:bench.sha(source/name) for name in ("inputs.json","long-inputs.json","weights.sha256","tokenizer.sha256")}
    for key, panel in plan["panels"].items():
        items.update({key+"/"+name:value for name, value in panel["files"].items()})
    require(items["inputs.json"] == plan["suite_sha256"], "changed input index")
    for name, expected in items.items():
        dest = target/name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and dest.resolve().is_relative_to(target.resolve()), "invalid input artifact")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (source/name).open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        require(bench.sha(dest) == expected, "input changed while sealing "+name)
    save(stage/"inputs-index.json", items)


def check_replay_start(path):
    """A plan, D1 failure or omitted case never creates a replayable numerical run."""
    spec = load(path)
    folder = path.parent
    started, run = folder/"hf-start.json", folder/"run.json"
    require(path.name == "replay.json" and not path.is_symlink() and not started.is_symlink()
            and not run.is_symlink() and spec["started_sha256"] == bench.sha(started)
            and spec["run_sha256"] == bench.sha(run), "missing or changed replay start")
    receipt, original = load(started), load(run)
    pin = spec["frozen"]
    commands = folder/"commands.jsonl"
    require(commands.is_file() and not commands.is_symlink(), "missing replay command log")
    with commands.open(encoding="utf8") as stream:
        starts = [row for row in map(json.loads, stream) if row["event"] == "START" and row["stage"] == "hf"]
    require(len(starts) == 1, "expected exactly one original HF command for replay")
    start, = starts
    panel = Path(pin["paths"]["inputs"])/spec["model"]/spec["scene"]
    require(type(start["pid"]) is int and start["pid"] == receipt["pid"]
            and all(type(t) is int for t in (original["created_ns"], start["at_ns"], receipt["started_ns"]))
            and 0 < original["created_ns"] <= start["at_ns"] <= receipt["started_ns"]
            and receipt["command_sha256"] == digest_value(start)
            and start["argv"][1:7] == ["-B","-m","tools.qualify_release_d2","hf","--case",str(panel/"case.json")],
            "replay has no matching original HF command")
    require(receipt["stage"] == "hf" and type(receipt["pid"]) is int and receipt["pid"] > 0
            and receipt["model"] == spec["model"] and receipt["scene"] == spec["scene"]
            and receipt["session_id"] == original["session_id"] == original["allocation"]["session_id"]
            and receipt["started_ns"] >= original["created_ns"] and original["action"] == "run"
            and original["head"] == pin["version"][0] and original["inputs"] == pin["suite_sha256"]
            and original["uuid"] == spec["original_uuid"] == original["allocation"]["uuid"]
            and receipt["frozen_sha256"] == spec["frozen_sha256"] == digest_value(pin),
            "replay must identify an actually started HF run")
    return spec


def _library_metadata(name, torch_dist):
    """Recognize NVIDIA wheels, libraries shipped with Torch and versioned toolkit installations."""
    from importlib import metadata
    import re
    package = "nvidia-cuda-"+name+"-cu12"
    filename = "lib"+name+".so.12"
    try:
        dist = metadata.distribution(package)
    except metadata.PackageNotFoundError:
        dist = None
    if dist is not None:
        source, version = package, dist.version
        paths = {Path(dist.locate_file(f)).resolve(strict=True) for f in dist.files or () if f.name == filename}
    else:
        bundled = re.compile(r"lib"+name+r"(?:-[a-f0-9]+)?\.so\.12(?:\.\d+)*")
        paths = {Path(torch_dist.locate_file(f)).resolve(strict=True) for f in torch_dist.files or ()
                 if bundled.fullmatch(f.name)}
        source, version = "torch", "12.1"
        if not paths:
            prefix = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
            toolkit = Path(prefix)
            meta = toolkit/"version.json"
            require(toolkit.is_absolute() and meta.is_file(), "missing CUDA 12.1 metadata for "+name)
            version = load(meta).get("cuda_"+name, {}).get("version", "")
            source = str(meta)
            paths = {p.resolve(strict=True) for sub in ("lib64","extras/CUPTI/lib64","targets/x86_64-linux/lib")
                     if (p := toolkit/sub/filename).is_file() and p.resolve().is_relative_to(toolkit.resolve())}
    require(isinstance(version,str) and re.fullmatch(r"12\.1(?:\.\d+)*",version),
            f"expected CUDA 12.1 metadata for {name}, got {version}")
    require(len(paths) == 1, "missing or ambiguous "+filename)
    path, = paths
    require(path.is_file() and path.stat().st_size > 0, "empty CUDA library "+filename)
    return dict(path=str(path), sha256=bench.sha(path), source=source, version=version)


def check_software():
    """Check packages after active authorization and before any CUDA initialization."""
    from importlib import metadata
    try:
        torch_dist = metadata.distribution("torch")
        versions = dict(torch=torch_dist.version, transformers=metadata.version("transformers"))
    except metadata.PackageNotFoundError as exc:
        raise ValueError("missing diagnostic dependency "+str(exc)) from exc
    require(versions["torch"] in ("2.4.1","2.4.1+cu121") and versions["transformers"] == "4.51.3",
            "expected Torch 2.4.1+cu121 and Transformers 4.51.3, got "+str(versions))
    files = {name:_library_metadata(name,torch_dist) for name in ("nvrtc","cupti")}
    import torch
    require(str(torch.__version__) == "2.4.1+cu121" and torch.version.cuda == "12.1",
            "Torch module and expected CUDA build differ")
    return dict(packages=versions, libraries=files, torch=str(torch.__version__),cuda=torch.version.cuda,
                python=sys.version)


def initial_budget(cases):
    """A live allocation must have time for both drains and at least the selected first case."""
    return 2*ESTIMATES["d1"] + ESTIMATES[cases[0][1]]


def capture_panel(model, scene, *, args, panel, folder, plan, identity, binding, guard, formal=False):
    """Shared monitored actors and proofs. Only diagnostic captures get single-case replay tickets."""
    spec = None if formal else replay_spec(plan, model, scene, binding)

    def actor(name, pid, argv, rc, *, accepted=False):
        log = folder/"commands.jsonl"
        if rc is None:
            command = event(log, "START", stage=name, pid=pid, argv=list(map(str, argv)))
            if name == "hf" and not formal:
                started = folder/"hf-start.json"
                save(started, dict(stage=name, started_ns=time.time_ns(), pid=pid, model=model, scene=scene,
                     session_id=binding["session_id"], frozen_sha256=spec["frozen_sha256"],
                     command_sha256=digest_value(command)))
                save(folder/"replay.json", dict(spec, started_sha256=bench.sha(started),
                                                run_sha256=bench.sha(folder/"run.json")))
            return
        event(log, "EXIT", stage=name, pid=pid, rc=rc, accepted=accepted,
              log_sha256=bench.sha(folder/(name+".log")))
        if rc != 0 or not accepted:
            return
        guard()
        if name in ("hf", *GROUPS):
            receipt = device_stage(folder/name, panel=panel)
            require(receipt["pid"] == pid and receipt["session_id"] == binding["session_id"]
                    and receipt["stage"] == name and receipt["card"] == identity["card"]
                    and receipt["commit"] == plan["version"]
                    and receipt["case_sha256"] == bench.sha(panel/"case.json")
                    and receipt["entry_sha256"] == bench.sha(panel/"entry.json"),
                    "device proof differs from running actor or frozen inputs")
            expected = plan["panels"][model+"/"+scene]
            if name == "hf":
                actual = rank_receipt(load(folder/name/"plan.json"), checkpoint=expected["checkpoint"],
                                      provider=expected["provider"])
                require(actual == expected["service"], "HF service plan changed after admission")
            else:
                roles = load(folder/name/"observed.json")["roles"]
                writer = expected["service"]["native_phased_decode"]["planned_writer"]
                require(all(roles[k]["entry"]["writer"] == writer for k in GROUPS[name]),
                        "Native KV writer differs from frozen service plan")
            save(folder/(name+"-device-review.json"), receipt)

    request = SimpleNamespace(**vars(args), action="run", model=model, scene=scene, out=folder,
                              uuid=binding["uuid"])
    rc = campaign.run_case(request, diagnostic=actor)
    guard()
    receipt = validate_case(folder, panel=panel, identity=identity, binding=binding, model=model, scene=scene)
    require(type(rc) is int and rc == 0, "numerical diagnostic exited "+str(rc))
    return receipt


def run_bound(plan_path, out):
    """Only the foreground supervised worker receives this short-lived binding."""
    from .practical_launch import release_command
    from .practical_pair import compare_cases
    binding = active(os.environ)
    grant = binding.get("diagnostic")
    require(isinstance(grant, dict), "diagnostic requires a site-supervised plan")
    from .practical_device_evidence import validate_device_stage, validate_device_evidence
    require(os.environ.get("CASCADE_DIAGNOSTIC_EVIDENCE") == "1"
            and grant["plan_sha256"] == bench.sha(plan_path)
            and str(plan_path) == grant["plan"] and str(out) == grant["out"]
            and callable(validate_device_stage) and callable(validate_device_evidence),
            "missing site-bound diagnostic plan or validators")
    plan = load(plan_path)
    window = Window(**grant["window"])
    cases = tuple(map(tuple, plan["cases"]))
    require(grant["order"] == [list(row) for row in schedule(cases)]
            and grant["replay_uuid"] in (None, binding["uuid"]),
            "diagnostic order or assigned replay device changed")
    require(plan["schema"] == SCHEMA and plan["qualification"] is False and plan["profile"] == PROFILE
            and plan["groups"] == GROUPS and plan["d1"] == list(resume.MODELS) and binding["sm"] == plan["sm"]
            and plan["version"] == bench.checkout(ROOT) and Path.cwd() == ROOT,
            "diagnostic source, profile or target changed")
    stage = out/plan["version"][0]/binding["uuid"]/binding["session_id"]
    stage.mkdir(parents=True, exist_ok=False)
    save(stage/"allocation.json", binding)
    save(stage/"plan.json", plan)
    args = SimpleNamespace(inputs=Path(plan["paths"]["inputs"]), wheel=Path(plan["paths"]["wheel"]),
                           sha256=plan["suite_sha256"])
    def guard():
        window.check()
        require(active(os.environ) == binding and bench.sha(plan_path) == grant["plan_sha256"]
                and bench.checkout(ROOT) == plan["version"] and bench.sha(args.wheel) == plan["wheel"]["sha256"],
                "assignment, source, wheel or plan changed")
        bench.check_suite(args.inputs, args.sha256)

    def check_space(model, scene):
        panel = args.inputs/model/scene
        resume.guard_space(stage, panel, False)
        frozen = plan["panels"][model+"/"+scene]
        require(shutil.disk_usage(stage).free > frozen["minimum_free_disk_bytes"], "insufficient evidence space")
        return panel

    def d1(model):
        check_space(model, "dynamic")
        root = stage/model/"d1"
        cmd = release_command("d1-short", model, args.inputs, root, binding, now=time.time())
        event(stage/"commands.jsonl", "D1", model=model, argv=list(map(str, cmd)))
        with (root/"service.log").open("xb") as log:
            subprocess.run(cmd, check=True, timeout=window.check(), stdout=log, stderr=subprocess.STDOUT)
        guard()
        receipt = check_d1_log(root/"diagnostic.jsonl", binding=binding, version=plan["version"],
                               panel=plan["panels"][model+"/dynamic"], spec=bench.timing_input(args.inputs/model, "dynamic"))
        save(root/"evidence.json", receipt)
        return receipt

    def capture(model, scene):
        return capture_panel(model, scene, args=args, panel=check_space(model,scene),
                             folder=stage/model/"new"/scene, plan=plan, identity=identity,
                             binding=binding, guard=guard)

    def compare(model):
        root = stage/model/"new"
        dest = stage/model/"paired"
        proof = compare_cases(root/"whole", root/"p128", dest)
        require(proof["hf"]["rows"] > 0 and proof["hf"]["different_rows"] == 0, "HF whole/p128 differs")
        return dict(passed=True, sha256=bench.sha(dest/"summary.json"))

    try:
        guard()
        archive_inputs(stage, plan)
        check_space("llama", "dynamic")
        check_space("qwen", "dynamic")
        check_space(*cases[0])
        save(stage/"software.json", check_software())
        guard()
        require(window.check() >= initial_budget(cases), "insufficient time to start a diagnostic")
        card = resume.probe(binding, stage)
        identity = resume.environment(args, binding, plan["version"], card)
        save(stage/"environment.json", identity)
        require(identity["models"] == plan["models"] and identity["wheel"] == plan["wheel"]["sha256"]
                and identity["suite"] == plan["suite_sha256"] and identity["torch"] == "2.4.1+cu121"
                and identity["cuda"] == "12.1" and identity["packages"]["transformers"] == "4.51.3",
                "software, tokenizer or checkpoint mismatch")
        report = run_suite(stage, cases, remaining=window.remaining, run_d1=d1, run_case=capture,
                           pair=compare, guard=guard)
        guard()
        save(stage/"summary.json", dict(report, session_id=binding["session_id"], uuid=binding["uuid"],
                                        plan_sha256=grant["plan_sha256"]))
        return 0 if report["status"] == "COMPLETED" else 3
    except BaseException:
        if not (stage/"failure.json").exists():
            save(stage/"failure.json", dict(scope="DIAGNOSTIC_ONLY", status="FAILED",
                                           qualification=False, reason=traceback.format_exc()))
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = p.add_subparsers(dest="action", required=True)
    offline = subs.add_parser("plan")
    offline.add_argument("--config", type=Path, required=True)
    offline.add_argument("--model", choices=resume.MODELS)
    offline.add_argument("--scene", choices=resume.SUITE)
    live = subs.add_parser("worker")
    live.add_argument("--out", type=Path, required=True)
    for parser in (offline, live):
        parser.add_argument("--plan", type=Path, required=True)
    args = p.parse_args(argv)
    if args.action == "plan":
        from .practical_launch import paths_for
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and os.environ.get("NVIDIA_VISIBLE_DEVICES") == "void",
                "offline preflight requires masked devices")
        config = load(args.config)
        paths = paths_for(config, args.config.parent)
        save(args.plan, build_plan(paths, config, plan_cases(args.model, args.scene, config.get("matrix","full"))))
        return 0
    def stop(*_):
        raise InterruptedError("diagnostic interrupted")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    return run_bound(args.plan, args.out)


if __name__ == "__main__":
    sys.exit(main())
