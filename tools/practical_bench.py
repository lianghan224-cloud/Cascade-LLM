"""SHARED-only Native timing. Launch run under the active single-GPU guard.

Use python -I -B /path/to/practical_bench.py run --repo <clean-tree> to test
either version. The service runs from that checkout, never the caller's PYTHONPATH.
Only run may use a GPU. For offline paired analysis pass each arm's campaign
directories in repeat order, e.g. paired --c8 A1 A2 A3 --practical B1 B2 B3
--out shared.json. Run the arms in order A1 B1 B2 A2 A3 B3 (or reversed).
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from statistics import median
from tempfile import TemporaryDirectory
import sys
import time
import traceback
from unittest.mock import patch


if __package__:
    from .practical_device import active, pci_address, verify_driver, frozen_admission
    from .practical_quality import comparison_ranges, quality, review, summarize
else:
    # Load the current policies even when the measured checkout is frozen C8.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from practical_device import active, pci_address, verify_driver, frozen_admission
        from practical_quality import comparison_ranges, quality, review, summarize
    finally:
        sys.path.pop(0)


C8 = "f277da2637e8ab55e582ae5691781c31ff32a25d"
OLD, NEW = "native_gather_sdpa", "native_practical_sdpa"
REQUIRED = {"primary", "whole", "p128", "holdout", "dynamic", "fresh",
            "long512", "long1024", "long2048"}
ROLES = {"teacher", "teacher-ordinary", "serial", "serial2", "free", "free-ordinary"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkout(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    require(Path(git("rev-parse", "--show-toplevel")).resolve() == repo.resolve() and
            not git("status", "--porcelain"), "benchmark needs a clean worktree")
    return git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()


def check_uuid(uid):
    require(re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uid)
            and int(uid[4:].replace("-", ""), 16), "full GPU UUID required")


def binding_digest(binding):
    return hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def check_binding(binding, uid):
    """Validate common authorization evidence without contacting a device or scheduler."""
    check_uuid(uid)
    fields = ("mode","node","pci","name","sm","uuid","session_id","policy_sha256","minor","visible")
    require(isinstance(binding,dict) and all(isinstance(binding.get(k),str) and binding[k].strip()
                                             for k in fields), "incomplete device authorization")
    minimum = binding["limits"]["min_free_mib"]
    basis = binding["authorization"]["basis"]
    visible = binding["visible"]
    require(binding["uuid"] == uid and re.fullmatch("[0-9a-f]{32}", binding["session_id"])
            and re.fullmatch("[0-9a-f]{64}", binding["policy_sha256"])
            and binding["minor"].isdecimal() and (visible.isdecimal() or visible == uid)
            and type(minimum) is int and minimum >= 2048 and isinstance(basis,str) and basis.strip(),
            "incomplete device authorization")
    pci_address(binding["pci"])
    return minimum


def check_card(binding, card):
    verify_driver(binding, card, card["sm"], card["device_name"])


def allocation(env, uid):
    check_uuid(uid)
    require(env.get("CASCADE_GPU_AUTHORIZED") == "yes" and env.get("ALLOCATED_GPU_UUID") == uid,
            "requires an explicitly authorized GPU UUID")
    binding = active(env)
    check_binding(binding, uid)
    require(binding["visible"] == env.get("CUDA_VISIBLE_DEVICES"), "device visibility changed")
    return binding


def validate_metrics(report):
    try:
        passed = review(report)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("missing or malformed six-arm evidence") from exc
    require(passed, "six-arm numerical gate failed, ordinary service "+report["service_quality"]["status"])

    for role in ROLES:
        for phase in ("prefill", "decode"):
            s = report["by_role"][role][phase]
            n = s["rows"]
            require(type(n) is int and n > 0 and s["practical_pass"] is True
                    and 99*n <= 100*s["top1_hits"] <= 100*n
                    and 98*5*n <= 100*s["top5_hits"] <= 100*5*n
                    and -1e-12 <= s["mean_kl_hf_to_cascade_nats"] <= .001
                    and .995 <= s["min_raw_cosine"] <= 1, "failed practical phase")


def check_suite(suite, suite_sha):
    index = suite/"inputs.json"
    require(index.is_file() and sha(index) == suite_sha, "suite digest")
    files = read(index)
    for model in ("llama", "qwen"):
        for case in REQUIRED:
            keys = {"case.json", "contract.json", "entry.json", "c8-contract.json", "c8-entry.json"}
            if case.startswith("long") or case == "fresh":
                keys.update(("workload.json", "source.json"))
            require(all(f"{model}/{case}/{key}" in files for key in keys), "missing frozen case "+case)
    require({"long-inputs.json", "weights.sha256", "tokenizer.sha256"} <= files.keys(), "missing inventory")
    for name, expected in files.items():
        item = suite/name
        require(not Path(name).is_absolute() and item.resolve().is_relative_to(suite.resolve())
                and sha(item) == expected, "input drift: "+name)


def validate_completion(file, report, gate):
    """Bind a completed score to the monitored run, same frozen case and independent HF payload."""
    folder = file.parent.parent
    done = read(folder/"complete.json")
    run = read(folder/"run.json")
    model, case = gate["model"], report["case_id"]
    allowed=REQUIRED
    if run["allocation"].get("g5") and gate["profile"]==NEW:
        from .t07_scenes import EXTRA
        allowed=set(REQUIRED).union(EXTRA)
    require(model in ("llama", "qwen") and case in allowed, "unknown panel")
    src = Path(gate["suite"])/model/case
    prefix = "c8-" if gate["profile"] == OLD else ""
    hf = Path(done["hf"])
    receipt = read(hf/"receipt.json")
    ident = receipt["identity"]
    binding = run["allocation"]
    minimum = check_binding(binding, gate["gpu_uuid"])
    check_card(binding, report["card"])
    require(done["status"] == "PASS" and sha(folder/"run.json") == done["run_sha256"]
            and done["report_sha256"] == sha(file) and done["rows_sha256"] == report["rows_sha256"]
            and done["monitor_sha256"] == sha(folder/"monitor.jsonl")
            and run["scope"] == "SHARED" and run["action"] == ("baseline" if prefix else "run")
            and run["head"] == gate["controller"] and run["inputs"] == gate["suite_sha256"]
            and run["uuid"] == run["allocation"]["uuid"] == gate["gpu_uuid"]
            and run["device_minor"] == binding["minor"] and run["sm"] == binding["sm"]
            and run["session_id"] == binding["session_id"],
            "unbound, incomplete or unsuccessful campaign")
    require(sha(hf/"receipt.json") == done["hf_receipt_sha256"] and receipt["arm"] == "hf"
            and receipt["run_id"] == report["hf_run"] and ident["device"] == report["card"]
            and ident["source"]["head"] == gate["controller"] and not ident["source"]["dirty"]
            and ident["wheel"]["sha256"] == gate["wheel_sha256"]
            and ident.get("argv_schema") == "native_practical_sdpa_hf_v1"
            and ident.get("reference_profile") == NEW
            and (prefix or (ident.get("session_id") == binding["session_id"]
                            and ident.get("policy_sha256") == binding["policy_sha256"]))
            and receipt["scope"] == "REAL_CUDA_DIAGNOSTIC_NOT_PRODUCTION"
            and receipt["raw_sha256"] == report["hf_raw_sha256"] == sha(hf/"raw.pt"),
            "unbound HF payload")
    require(report["case_sha256"] == ident["case_sha256"] == sha(src/"case.json")
            and report["hf_entry_sha256"] == ident["entry_manifest_sha256"] == sha(src/"entry.json")
            and report["entry_sha256"] == sha(src/(prefix+"entry.json"))
            and report["contract_sha256"] == sha(src/(prefix+"contract.json"))
            and report["checkpoint"] == ident["entry_checkpoint_sha256"] == gate["checkpoint_sha256"]
            and ident["case"] == read(src/"case.json"), "wrong frozen input, checkpoint or contract")
    observed = set()
    pids = {str(p["pid"]) for p in report["captures"].values()}
    if not prefix:
        pids.add(str(receipt["pid"]))
    actors = done["actors"]
    expected = {str(actors[k]) for k in ("teacher", "free", "s1", "s2")}
    if not prefix:
        expected.add(str(actors["hf"]))
    require(pids == expected and str(actors["smoke"]) not in pids, "wrong capture process")
    last = None
    with (folder/"monitor.jsonl").open() as f:
        for line in f:
            sample = json.loads(line)
            uuid, minor, free, total, util = sample["gpu"]
            require(uuid == run["uuid"] and minor == run["device_minor"] and minimum <= int(free) <= int(total)
                    and 0 <= int(util) <= 100 and (last is None or sample["time"] > last),
                    "invalid device or pressure")
            last = sample["time"]
            for device, pid, _ in sample["processes"]:
                require(device == uuid and (pid in pids or pid == str(actors["smoke"])),
                        "unknown process in capture")
                if pid in pids:
                    observed.add(pid)
    require(observed == pids, "no active monitor evidence for a capture")
    check_service_rows(report, ident["case"], file.with_name("rows.jsonl"))
    return hf


def check_service_rows(report, case, path):
    """Rebuild all six per-position denominators and numerical summaries before timing."""
    expected = {}
    groups = {role: {"prefill": [], "decode": []} for role in ROLES}
    for trajectories in report["natural_by_role"].values():
        require(len(trajectories) == len(case["requests"]) and
                set(trajectories) == {r["id"] for r in case["requests"]}, "service owner mismatch")
        for r in case["requests"]:
            item = trajectories[r["id"]]
            require(item["prompt_length"] == len(r["prompt_ids"]) and
                    len(item["hf_tokens"]) == len(r["forced_ids"])+1 and
                    item["stop"] == ("cancelled" if r.get("cancel_tick") is not None else "finished"),
                    "service request or stop mismatch")
    for role, owner, p, positions in comparison_ranges(report):
        for pos in positions:
            expected[role,owner,pos] = "prefill" if pos < p else "decode"
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            key = row["role"], row["owner"], row["position"]
            require(key in expected and all(type(row[k]) is int and row[k] >= 0
                    for k in ("position","candidate","hf","top5_hits")) and row["top5_hits"] <= 5
                    and all(type(row[k]) in (int,float) and math.isfinite(row[k]) for k in ("kl","cosine"))
                    and row["kl"] >= -1e-12 and -1 <= row["cosine"] <= 1, "unbound or invalid service row")
            phase = expected.pop(key)
            require(row["phase"] == phase, "invalid service phase")
            if row["role"] in report["natural_by_role"]:
                trajectories = report["natural_by_role"][row["role"]]
                if row["position"] >= trajectories[row["owner"]]["prompt_length"]-1:
                    item = trajectories[row["owner"]]
                    delivery = item["deliveries"][row["position"]-item["prompt_length"]+1]
                    require(all(row[k] == delivery[k] for k in
                            ("phase","candidate","hf","top5_hits","kl","cosine")), "unbound service row")
            groups[row["role"]][phase].append(row)
    require(not expected, "missing service rows")
    for role, phases in groups.items():
        reported = report["by_role"][role]
        require(set(reported) == {p for p, rows in phases.items() if rows}, "missing phase summary")
        for phase, stats in reported.items():
            require(summarize(phases[phase]).items() <= stats.items(), "unbound practical phase summary")


def validate_physical(physical,entry,case,role):
    require(set(physical)=={"prefill","decode"},"incomplete physical phases")
    if entry["native"].get("attention_mode")!="bucketed_sdpa":
        require(all(s["physical_width"]==1 and all(type(v) is int and v>0 for v in s.values())
                    and s["operator_calls"]>=s["max_scheduled_requests"] for s in physical.values()),
                "missing requestwise dispatch evidence")
        return
    from .t06_gemm_proof import plan_for_case
    from .t05_attention_proof import _buckets
    plan=plan_for_case(entry,case,role=role)
    for phase,row in physical.items():
        ticks=[t for t in plan.steps if t.phase==phase]
        expected=[]
        for tick in ticks:
            sizes=tuple(a+b for a,b in zip(tick.starts,tick.lengths,strict=True))
            widths=[len(b) for b in _buckets(tick.lengths,sizes)]
            expected.extend(widths*plan.layers)
        require(ticks and expected and binding_digest(row)==binding_digest(
            dict(physical_widths=expected,physical_width=max(expected),operator_calls=len(expected),
                 max_scheduled_requests=max(len(t.owners) for t in ticks))),
            "physical bucket evidence differs from independently frozen schedule")


def validate_reports(gate, version, repo, *, single=None):
    require(gate["head"] == version[0] and gate["profile"] == (OLD if version[0] == C8 else NEW),
            "unqualified source/profile")
    check_uuid(gate["gpu_uuid"])
    scorer_sha = sha(Path(__file__).with_name("practical_score.py"))
    quality_sha = sha(Path(__file__).with_name("practical_quality.py"))
    uid = gate["gpu_uuid"][4:].replace("-", "").lower()
    seen, runs = set(), set()
    card = None
    for filename, expected in gate["reports"].items():
        file = Path(filename)
        require(file.is_absolute() and sha(file) == expected, "report digest mismatch")
        report = read(file)
        require(report["scorer_sha256"] == scorer_sha and report["quality_sha256"] == quality_sha
                and report["profile"] == gate["profile"],
                "wrong scoring code or operator profile")
        if not seen:
            check_suite(Path(gate["suite"]),gate["suite_sha256"])
        validate_metrics(report)
        validate_completion(file, report, gate)
        case = report["case_id"]
        card = card or report["card"]
        require(case not in seen and card == report["card"] and card["gpu_uuid"].lower() == uid
                and report["commit_tree"] == version and report["checkpoint"] == gate["checkpoint_sha256"]
                and set(report["captures"]) == ROLES and sha(file.with_name("rows.jsonl")) == report["rows_sha256"],
                "panel duplicate, missing role, wrong device, source or checkpoint")
        seen.add(case)
        checked = {}
        for role, proof in report["captures"].items():
            path = Path(proof["path"])
            obs_path = path.with_name("observed.json")
            if obs_path not in checked:
                obs = read(obs_path)
                require(obs["run_id"] not in runs and obs["card"] == card and obs["commit_tree"] == version
                        and obs["case_sha256"] == report["case_sha256"] == sha(path.with_name("case.json"))
                        and read(path.with_name("case.json"))["case_id"] == case
                        and obs["entry_sha256"] == report["entry_sha256"] == sha(path.with_name("entry.json"))
                        and obs["operator"] == gate["profile"], "changed capture identity")
                runs.add(obs["run_id"])
                sources = obs["runtime_sources"]
                require({"layer_streaming/engine.py", "layer_streaming/llama31.py",
                         "layer_streaming/attention/paged/reference.py"} <= sources.keys()
                        and all((repo / k).resolve().is_relative_to(repo) and sha(repo / k) == v
                                for k, v in sources.items()), "loaded checkout mismatch")
                checked[obs_path] = obs
            obs = checked[obs_path]
            rec = obs["roles"][role]
            if gate["profile"] == NEW:
                physical = proof["physical"]
                entry=read(path.with_name("entry.json"))
                require(physical==rec["physical"] and rec["entry"]["native"]==entry["native"],
                        "changed physical dispatch or configured execution")
                validate_physical(physical,entry,read(path.with_name("case.json")),role)
            require(path.name == role + ".pt" and sha(obs_path) == proof["observed_sha256"]
                    and obs["run_id"] == proof["run"] and obs["pid"] == proof["pid"]
                    and rec["digest"] == proof["digest"] == sha(path)
                    and rec["end_pages"] == 0 and rec["events"] > 0
                    and rec["entry"]["profile"] == gate["profile"]
                    and rec["entry"]["checkpoint_sha256"] == gate["checkpoint_sha256"], "changed role")
    require(seen == (REQUIRED if single is None else {single}), "incomplete model gate")
    return card


def replay_reports(gate, repo, parent):
    """Before issuing a new gate, compare every cached result with the actual six raw captures."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from tools.practical_resume import score_again
    finally:
        sys.path.pop(0)
    for filename, expected in gate["reports"].items():
        file = Path(filename)
        require(sha(file) == expected, "report changed before replay")
        src = Path(gate["suite"])/gate["model"]/read(file)["case_id"]
        with TemporaryDirectory(dir=parent) as temp:
            score_again(file.parent.parent, src, Path(temp)/"score", repo if gate["profile"] == OLD else None)
        require(sha(file) == expected, "report changed during replay")


TIMING = {"short":"primary", "512":"long512", "1024":"long1024", "2048":"long2048", "dynamic":"dynamic"}


def timing_input(root, name):
    """Use complete, non-cancelled prompts from the numerical case and its exact entry."""
    src = root/TIMING[name]
    case = read(src/"case.json")
    width = case["limits"]["max_batch_requests"] if name == "dynamic" else 1
    requests = [r for r in case["requests"] if r.get("cancel_tick") is None][:width]
    require(len(requests) == width and all(len(r["forced_ids"]) >= 7 for r in requests),
            "short or missing qualified trajectory")
    result = dict(schema="cascade.d3.workload.v1", requests=[
        dict(id=r["id"], input_ids=r["prompt_ids"], max_new_tokens=8) for r in requests])
    if name.isdecimal():
        require(len(requests[0]["prompt_ids"]) == int(name) and result == read(src/"workload.json"),
                "long timing differs from HF inputs")
    return result


def check_timing(gate, cfg, spec):
    root = Path(gate["suite"])/gate["model"]
    entry = "c8-entry.json" if gate["profile"] == OLD else "entry.json"
    require(any(cfg == read(root/scene/entry) and spec == timing_input(root, name)
                for name, scene in TIMING.items()), "unqualified timing input or controls")


def observe(burst, server, svc, *args, **kwargs):
    """Count actual per-owner GEMM rows, head tiles and SDPA shapes without a profiler."""
    from torch.nn import functional as fn
    ex = svc.scheduler.executor
    counts = Counter()
    original = fn.scaled_dot_product_attention
    policy = getattr(svc.scheduler,"precision_policy",None)

    def gemm(name, owners, m):
        counts["transformer_gemm_rows"] += m
        counts["transformer_gemm_calls"] += 1

    def head(rec):
        counts["head_calls"] += 1
        counts["head_output_elements"] += rec["m"] * rec["n"]
        counts["head_macs"] += rec["m"] * rec["n"] * rec["k"]

    def sdpa(query, key, value, *a, **kw):
        result = original(query, key, value, *a, **kw)
        batch, heads, q, _ = query.shape
        require(batch == 1 and key.shape[0] == value.shape[0] == batch, "non-requestwise SDPA operands")
        counts["sdpa_physical_width"] = batch
        counts["sdpa_calls"] += 1
        counts["sdpa_queries"] += batch * q
        # Rectangular operand area. Causal kernels may skip part of this area.
        counts["sdpa_rectangular_area"] += batch * heads * q * key.shape[-2]
        return result

    with patch.object(ex, "_diagnostic_weight_consumer", gemm), \
            patch.object(ex, "_diagnostic_head_projection", head), \
            patch.object(fn, "scaled_dot_product_attention", sdpa):
        if policy is None:
            result = burst(server, svc, *args, **kwargs)
        else:
            with policy.window() as rows:
                result = burst(server, svc, *args, **kwargs)
            result["actual_workers"]=rows
    stats = svc.scheduler.kv_runtime.profile_stats()
    require(stats["kv_pool_allocated_pages"] == stats["active_requests"] == 0, "KV leak")
    result["observed_work"] = dict(counts)
    return result


def validate_trial(trial, identity, profile):
    routes = trial["route_counter"]
    layers = identity["layer_count"]
    counts = trial["observed_work"]
    require(profile in (OLD, NEW) and type(layers) is int and layers > 0, "unknown timing route")
    expected = Counter()
    for phase, width, n in routes["phase_widths"]:
        require(phase in ("prefill", "decode") and all(type(i) is int and i > 0 for i in (width, n)),
                "unbound work items")
        expected[phase, width] += n * layers
    actual = Counter()
    for *b, n in routes["rows"]:
        phase, width = b[7:9]
        require(phase in ("prefill", "decode") and all(type(i) is int and i > 0 for i in (width, n)),
                "phase or width")
        dec = phase == "decode"
        provider = profile if dec else "gather_sdpa_prefill"
        requestwise = dec or profile == NEW
        require(len(b) == 13 and b[3] is False
                and (not requestwise or (type(b[11]) is int and type(b[12]) is int))
                and b[:9] == [profile, provider, "native_decode" if dec else "configured_prefill", False,
                          "cuda_event", provider, provider, phase, width]
                and b[9:] == (["requestwise_gather_sdpa", "aten::scaled_dot_product_attention", 1, width]
                              if requestwise else [None]*4), "wrong phase provider")
        actual[phase, width] += n
    require(not routes["invalid"] and actual and actual == expected
            and all(type(i) is int and i > 0 for i in
                    (trial["cuda_events_completed"], routes["work_items"], counts["sdpa_calls"],
                     counts["sdpa_physical_width"], counts["transformer_gemm_rows"], counts["head_calls"]))
            and counts["sdpa_physical_width"] == 1
            and trial["cuda_events_completed"] == sum(actual.values()) == routes["work_items"] * layers
            and counts["sdpa_calls"] == sum(w*n for (_,w),n in actual.items())
            and counts["transformer_gemm_rows"] > 0 and counts["head_calls"] > 0, "timed physical execution")
    if profile==NEW:
        require(len(trial.get("actual_workers",()))==routes["work_items"],"incomplete timed worker evidence")
    payload = trial["ledger"]["software_weight_h2d_bytes"]
    require(type(payload) is int and payload >= 0, "missing transfer receipt")
    if trial["offered_concurrency"] > 1:
        require(max(w for _, w in actual) > 1, "no concurrent batch observed")
    owners = {o["request_id"]: o for o in trial["work_owners"]}
    require(len(owners) == len(trial["work_owners"]), "duplicate work owner")
    for row, want in zip(trial["requests"], identity["requests"], strict=True):
        work = owners.pop(row["request_id"])
        require(work["prefill"] == want["input_ids"] and work["decode"] == row["token_ids"][:-1],
                "timed input ownership")
    require(not owners, "unattributed owner")


def run(args):
    repo = args.repo.resolve()
    gate = read(args.qualification)
    cfg = read(args.entry)
    spec = read(args.workload)
    binding = allocation(os.environ, gate["gpu_uuid"])
    require(gate["practical_pass"] is True and gate["identity_pass"] is True
            and cfg["profile"] == gate["profile"] and gate["checkpoint_sha256"] == cfg["checkpoint_sha256"],
            "qualification required for this profile and model")
    version = checkout(repo)
    card = validate_reports(gate, version, repo)
    check_card(binding, card)
    check_timing(gate, cfg, spec)
    require(card["sm"] == cfg["native"]["sm"] and sys.flags.isolated, "use -I and same SM as qualification")
    sys.path.insert(0, str(repo))
    from tools import d3_benchmark
    from tools.d3_score import summarize
    from tools.research_old_model_replay import research_hw
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.entry_manifest import load_manifest, serve_manifest
    import torch
    require(Path(d3_benchmark.__file__).resolve().is_relative_to(repo), "foreign service code")
    with frozen_admission(version[0] == C8,repo):
        require(research_hw(torch, AttentionTarget(card["sm"])) == card, "physical allocation or stack changed")
    manifest = load_manifest(args.entry)
    require(manifest.profile == gate["profile"] and manifest.sha256 == gate["checkpoint_sha256"], "entry drift")
    layers = read(manifest.checkpoint/"config.json")["num_hidden_layers"]
    args.out.mkdir(parents=True, exist_ok=False)
    # Keep the exact qualified bytes, including their serialization.
    (args.out/"gate.json").write_bytes(args.qualification.read_bytes())
    require(read(args.out/"gate.json") == gate, "qualification changed during admission")
    save(args.out/"entry.json", cfg)
    save(args.out/"workload.json", spec)
    burst = d3_benchmark.burst

    def measured(*a, **kw):
        trial = observe(burst, *a, **kw)
        if gate["profile"] == NEW:
            from layer_streaming.execution_precision import verify_observations
            workers=trial["actual_workers"]
            verify_observations(workers,card,pid=os.getpid())
            require(not any(w["fusions"] for w in workers),"timing used different projection settings")
        save(args.out/("burst-%02d.json" % len(list(args.out.glob("burst-*.json")))), trial)
        validate_trial(trial, dict(layer_count=layers, requests=spec["requests"]), manifest.profile)
        return trial

    started_ns = time.time_ns()
    before = time.perf_counter()
    with patch.object(d3_benchmark, "burst", measured):
        data = d3_benchmark.measure(
            lambda cb: serve_manifest(manifest, on_listening=cb), cfg, spec, "batch",
            "timing", args.repeat_id, args.warmups, args.timeout, allow_cuda=True,
            **({"binding": binding, "entry": manifest} if manifest.profile == NEW else {}))
    data.update(worker_pid=os.getpid(),started_ns=started_ns, ended_ns=time.time_ns(), monotonic=[before,time.perf_counter()],
                scope="SHARED", runner_sha256=sha(Path(__file__)), session_id=binding["session_id"],
                allocation_sha256=binding_digest(binding),
                qualification_sha256=sha(args.out/"gate.json"))
    save(args.out/"raw.json", data)
    require(data["status"] == "ok", data.get("error", "timing failed"))
    ident = data["identity"]
    service = ident["entry_identity"]
    require(ident["layer_count"] == layers and service["profile"] == manifest.profile
            and service["checkpoint_sha256"] == manifest.sha256
            and service["dtype"] == "torch.bfloat16" and service["device"] == "cuda:0"
            and ident["card"]["uuid"].lower() == gate["gpu_uuid"].lower()
            and checkout(repo) == version == data["git_provenance"], "timed identity")
    t = data["trial"]
    summary = dict(scope="SHARED", version=version, raw_sha256=sha(args.out/"raw.json"),
                   **summarize([t]), resources=t["resources"], work=t["observed_work"], h2d=t["ledger"])
    validate_summary(data, summary)
    save(args.out/"summary.json", summary)
    print(json.dumps(summary))


def validate_summary(data, summary):
    t = data["trial"]
    r = t["requests"]
    require(data["mode"] == "timing" and data["arm"] == "batch"
            and data["git_provenance"] == summary["version"] and summary["scope"] == "SHARED"
            and len(data["warmups"]) >= 2 and len(r) == len(data["workload"]["requests"])
            and all(o["status"] == "finished" and not o["error"]
                    and o["sample_id"] == w["id"] and len(o["token_ids"]) == w["max_new_tokens"] >= 2
                    for o,w in zip(r, data["workload"]["requests"], strict=True))
            and summary["work"] == t["observed_work"] and summary["resources"] == t["resources"]
            and summary["h2d"] == t["ledger"]
            and summary["ttft_median"] == median(o["ttft"] for o in r) > 0
            and summary["tpot_median"] == median(o["tpot"] for o in r) > 0
            and summary["throughput_median"] == sum(len(o["token_ids"]) for o in r)/t["wall_seconds"] > 0,
            "timing summary or trial changed")


def load_pair(left, right):
    rows = []
    for folder, expected in ((left, OLD), (right, NEW)):
        data = read(folder/"raw.json")
        summary = read(folder/"summary.json")
        require(summary["raw_sha256"] == sha(folder/"raw.json") and data["status"] == "ok"
                and data["scope"] == "SHARED" and data["identity"]["entry_identity"]["profile"] == expected,
                "invalid arm")
        validate_summary(data, summary)
        for t in [*data["warmups"], data["trial"]]:
            validate_trial(t, dict(layer_count=data["identity"]["layer_count"],
                                   requests=data["workload"]["requests"]), expected)
        rows.append((data, summary))
    (base, a), (candidate, b) = rows
    require(base["git_provenance"][0] == C8 and base["workload"] == candidate["workload"]
            and base["repeat_id"] == candidate["repeat_id"] and base["runner_sha256"] == candidate["runner_sha256"]
            and len(base["warmups"]) == len(candidate["warmups"]),
            "mismatched workload, baseline or controls")
    x, y = base["identity"], candidate["identity"]
    require(all(x[k] == y[k] for k in ("card", "weights", "torch", "transformers", "cuda_build", "placement",
                                        "actual_scheduler_controls", "host_machine_fingerprint", "thread_env",
                                        "torch_num_threads", "torch_build_sha256", "config_sha256", "layer_count",
                                        "attention_geometry", "python", "executor", "runtime"))
            and all(x["entry_identity"][k] == y["entry_identity"][k] for k in
                    ("checkpoint_sha256", "native", "configured_limits", "effective_limits", "writer",
                     "weights_sha256", "model_config_sha256", "tokenizer_sha256", "logical_weight_layout_sha256")), "different environment")
    return rows


def outputs(data):
    return [[r["token_ids"] for r in t["requests"]] for t in [*data["warmups"], data["trial"]]]


def compare(left, right):
    # Keep the original single-pair CLI as a diagnostic. No ratio from one trial.
    (base, a), (candidate, b) = load_pair(left, right)
    generated = outputs(base) + outputs(candidate)
    return dict(scope="SHARED", exclusive_claim=False, hardware_speedup_claim=False,
                same_output_tokens=all(o == generated[0] for o in generated), status="SINGLE_PAIR_ONLY",
                candidate_over_c8={}, c8=a, practical=b)


def verify_monitor(folder, data):
    """Bind the timing process to the successful parent monitor, excluding its earlier smoke."""
    root = folder.parent
    run = read(root/"run.json")
    done = read(root/"bench_complete.json")
    path = root/"monitor.jsonl"
    card = data["identity"]["card"]
    uid = card["uuid"]
    binding = run["allocation"]
    check_binding(binding, uid)
    require(run["action"] == "bench" and run["scope"] == "SHARED" and run["uuid"] == uid
            and run["session_id"] == data["session_id"] == binding["session_id"]
            and done["run_sha256"] == sha(root/"run.json")
            and data["allocation_sha256"] == binding_digest(binding)
            and run["device_minor"] == binding["minor"] and card["name"] == binding["name"]
            and run["sm"] == binding["sm"] == "sm%d%d" % tuple(card["sm"])
            and run["repeat_id"] == done["repeat_id"] == data["repeat_id"]
            and done["trial_sha256"] == sha(folder/"raw.json")
            and done["monitor_sha256"] == sha(path) and not (folder/"failure.json").exists(),
            "incomplete or changed campaign")
    boot, pid, started = data["process_run_id"].split(":")
    smoke, actor = done["actors"]["smoke"], done["actors"]["bench"]
    require(boot and int(started) > 0 and type(smoke) is type(actor) is int
            and smoke > 0 and actor > 0 and actor != smoke and str(actor) == pid,
            "missing process identity")
    begin, end = data["started_ns"]/1e9, data["ended_ns"]/1e9
    first, last = data["monotonic"]
    require(0 < begin < end and 0 < first < last and abs((end-begin)-(last-first)) < 1,
            "invalid timing window")
    previous, seen = None, False
    with path.open(encoding="utf8") as f:
        for line in f:
            obs = json.loads(line)
            device, minor, free, total, util = obs["gpu"]
            require(device == uid and minor == binding["minor"] and int(total) == card["nvidia_smi_mib"]
                    and int(total) >= int(free) >= binding["limits"]["min_free_mib"] and 0 <= int(util) <= 100,
                    "resource pressure or device change")
            now = obs["time"]
            require(previous is None or now > previous, "monitor time reversed")
            if now >= begin and (previous is None or previous < end):
                require(previous is not None and now-previous <= 8, "unmonitored timing interval")
            for gpu, owner, _ in obs["processes"]:
                require(gpu == uid and (owner == pid or (now < begin and owner == str(smoke))),
                        "foreign process during timing")
                if begin <= now <= end:
                    seen = True
            previous = now
    require(seen and previous >= end, "no active monitored timing process")
    return run["head"], done["monitor_sha256"], binding


def check_bursts(folder, data, minimum):
    """Recheck work, resources, per-request timing and the original standalone burst files."""
    from math import isclose
    ident = data["identity"]
    weights = ident["weights"]
    cfg = read(folder/"entry.json")
    entry = ident["entry_identity"]
    canonical = json.dumps(cfg,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    require(hashlib.sha256(canonical).hexdigest() == ident["manifest_sha256"]
            and cfg["profile"] == entry["profile"] and cfg["native"] == entry["native"]
            and cfg["checkpoint_sha256"] == entry["checkpoint_sha256"]
            and entry["dtype"] == "torch.bfloat16" and entry["device"] == "cuda:0"
            and entry["phase_providers"] == dict(prefill="gather_sdpa_prefill",decode=cfg["profile"]),
            "manifest or timed executor drift")
    require(ident["device_type"] == "cuda" and weights["unique_weight_bytes"] > 0
            and weights["method"] == "actual_loaded_cpu_tensors_sha256", "unverified runtime weights")
    vram = ident["card"]["physical_vram_bytes"]
    ceiling = min(vram, ident["card"]["nvidia_smi_mib"] << 20) - (minimum << 20)
    previous, stop = data["monotonic"]
    all_bursts = [*data["warmups"], data["trial"]]
    require(len(list(folder.glob("burst-*.json"))) == len(all_bursts), "burst count")
    for i, trial in enumerate(all_bursts):
        require(trial == read(folder/("burst-%02d.json" % i)) and not trial["service_cleanup_errors"]
                and not trial["ticks"] and not trial["routes"], "burst changed or diagnostic trial")
        if cfg["profile"]==NEW:
            from layer_streaming.execution_precision import verify_observations
            workers=trial["actual_workers"]
            gate=read(folder/"gate.json")
            report=Path(next(iter(gate["reports"])))
            require(sha(report)==gate["reports"][str(report)],"timing reference card changed")
            verify_observations(workers,read(report)["card"],pid=data["worker_pid"])
            require(not any(w["fusions"] for w in workers),"unexpected timing fusion")
        rows = trial["requests"]
        start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
        require(previous <= start < end <= stop and isclose(trial["wall_seconds"], end-start)
                and len(rows) == trial["completed"] == trial["requested"] == trial["offered_concurrency"],
                "incomplete or overlapping bursts")
        previous = end
        for r, want in zip(rows, data["workload"]["requests"], strict=True):
            stamps = r["token_delivered"]
            sequence = [r["start"], *stamps, r["end"]]
            require(r["sample_id"] == want["id"] and r["status"] == "finished" and not r["error"]
                    and r["request_id"] == r["server_request_id"]
                    and len(r["token_ids"]) == len(stamps) == want["max_new_tokens"] >= 2
                    and sorted(sequence) == sequence and isclose(r["ttft"], stamps[0]-r["start"])
                    and isclose(r["tpot"], (stamps[-1]-stamps[0])/(len(stamps)-1)),
                    "invalid request timing or output count")
        owner_counts = Counter(prefill=sum(o["prefill_chunks"] for o in trial["work_owners"]),
                               decode=sum(len(o["decode"]) for o in trial["work_owners"]))
        widths = Counter()
        for phase, width, n in trial["route_counter"]["phase_widths"]:
            widths[phase] += width*n
        require(owner_counts == widths, "scheduled phase work mismatch")
        ledger = trial["ledger"]
        require(ledger["software_weight_h2d_bytes"] == ledger["software_transformer_payload_bytes"]
                + sum(ledger["software_vocab_payload_bytes"].values()), "H2D payload mismatch")
        res = trial["resources"]
        require(not res["whole_card_sampling_errors"] and res["whole_card_samples"] > 0
                and 0 < res["whole_card_sampled_peak_bytes"] <= ceiling
                and 0 < res["torch_process_allocated_peak_bytes"] <= res["torch_process_reserved_peak_bytes"] <= ceiling,
                "memory pressure or missing peak samples")


def paired(c8, practical):
    require(len(c8) == len(practical) >= 3, "need at least three complete pairs")
    repeats, processes, arms, pairs = set(), set(), {}, []
    last_end, last_mono, last_order, first_output = 0, 0, None, None
    same, session = True, None
    for left, right in zip(c8, practical, strict=True):
        dirs = [p/"trial" if (p/"trial").is_dir() else p for p in (left, right)]
        rows = load_pair(*dirs)
        base, candidate = (r[0] for r in rows)
        repeat = base["repeat_id"]
        require(isinstance(repeat,str) and repeat.strip() and repeat not in repeats, "duplicate repeat")
        repeats.add(repeat)
        require(base["process_run_id"].split(":")[0] == candidate["process_run_id"].split(":")[0],
                "different host boot for monotonic clock comparison")
        first = "c8" if base["started_ns"] < candidate["started_ns"] else "practical"
        require(first != last_order, "pair order must alternate")
        last_order = first
        pair = dict(repeat_id=repeat, first=first)
        for index in ((0,1) if first == "c8" else (1,0)):
            data, summary = rows[index]
            folder, name = dirs[index], ("c8","practical")[index]
            run_id = data["process_run_id"]
            require(run_id not in processes and data["started_ns"] > last_end
                    and data["monotonic"][0] > last_mono, "overlapping or reused timing process")
            processes.add(run_id)
            last_end, last_mono = data["ended_ns"], data["monotonic"][1]
            head, monitor, binding = verify_monitor(folder, data)
            if session is None:
                session = binding
            require(binding == session, "different authorization across timing arms")
            check_bursts(folder, data, binding["limits"]["min_free_mib"])
            gate = read(folder/"gate.json")
            ident = data["identity"]
            entry = ident["entry_identity"]
            require(head == candidate["git_provenance"][0] and head != C8
                    and data["runner_sha256"] == sha(Path(__file__))
                    and data["qualification_sha256"] == sha(folder/"gate.json")
                    and gate["head"] == data["git_provenance"][0] and gate["profile"] == entry["profile"]
                    and gate["practical_pass"] is True and gate["identity_pass"] is True
                    and gate["gpu_uuid"] == ident["card"]["uuid"]
                    and gate["checkpoint_sha256"] == entry["checkpoint_sha256"]
                    and data["workload"] == read(folder/"workload.json"), "run or gate identity changed")
            controls = (data["git_provenance"], data["qualification_sha256"], ident, data["workload"],
                        len(data["warmups"]), run_id.split(":")[0])
            require(arms.setdefault(name, controls) == controls, "environment changed across repeats")
            out = outputs(data)
            first_output = first_output or out[0]
            same = same and all(tokens == first_output for tokens in out)
            pair[name] = dict(summary, folder=str(folder.resolve()), monitor_sha256=monitor,
                              started_ns=data["started_ns"], ended_ns=data["ended_ns"], process=run_id)
        pairs.append(pair)
    ratios = {k:median(p["practical"][k]/p["c8"][k] for p in pairs)
              for k in ("ttft_median","tpot_median","throughput_median")} if same else {}
    return dict(scope="SHARED", exclusive_claim=False, hardware_speedup_claim=False,
                session_id=session["session_id"], allocation_sha256=binding_digest(session),
                status="PAIRED_OBSERVATIONS" if same else "OUTPUT_MISMATCH", pairs=pairs,
                same_output_tokens=same, candidate_over_c8=ratios, aggregation="median of paired ratios")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action, names in (("prepare", ("inputs",)), ("qualify", ("repo", "inputs", "wheel")),
                          ("run", ("repo", "entry", "workload", "qualification")),
                          ("compare", ("c8", "practical"))):
        sub = actions.add_parser(action)
        for name in (*names, "out"):
            sub.add_argument("--"+name, type=Path, required=True)
        if action in ("prepare", "qualify"):
            sub.add_argument("--sha256", required=True)
            sub.add_argument("--model", choices=("llama","qwen"), required=True)
        if action == "qualify":
            sub.add_argument("--uuid", required=True)
            sub.add_argument("--reports", type=Path, nargs="+", required=True)
        elif action == "run":
            sub.add_argument("--warmups", type=int, default=2)
            sub.add_argument("--repeat-id", default="1")
            sub.add_argument("--timeout", type=float, default=1200)
    multi = actions.add_parser("paired")
    multi.add_argument("--c8", type=Path, nargs="+", required=True)
    multi.add_argument("--practical", type=Path, nargs="+", required=True)
    multi.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        args.out.mkdir(parents=True, exist_ok=False)
        check_suite(args.inputs, args.sha256)
        for name in TIMING:
            save(args.out/(name+".json"), timing_input(args.inputs/args.model, name))
    elif args.action == "qualify":
        version = checkout(args.repo)
        gate = dict(head=version[0], gpu_uuid=args.uuid, profile=OLD if version[0] == C8 else NEW,
                    checkpoint_sha256=read(args.reports[0])["checkpoint"],
                    controller=checkout(Path(__file__).resolve().parents[1])[0],
                    model=args.model, suite=str(args.inputs.resolve()), suite_sha256=args.sha256,
                    wheel_sha256=sha(args.wheel),
                    reports={str(f.resolve()):sha(f) for f in args.reports})
        require(len(gate["reports"]) == len(args.reports), "duplicate report")
        validate_reports(gate, version, args.repo.resolve())
        replay_reports(gate, args.repo.resolve(), args.out.parent)
        save(args.out, dict(gate, practical_pass=True, identity_pass=True))
    elif args.action == "run":
        require(not args.out.exists(), "do not overwrite an earlier run")
        try:
            run(args)
        except BaseException:
            args.out.mkdir(parents=True, exist_ok=True)
            save(args.out/"failure.json", dict(error=traceback.format_exc()))
            raise
    elif args.action == "paired":
        try:
            report = paired(args.c8, args.practical)
        except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as e:
            report = dict(scope="SHARED", exclusive_claim=False, hardware_speedup_claim=False,
                          status="INCOMPLETE_OR_INVALID", reason=str(e), candidate_over_c8={},
                          c8=list(map(str,args.c8)), practical=list(map(str,args.practical)))
        save(args.out, report)
        if report["status"] != "PAIRED_OBSERVATIONS":
            raise SystemExit(1)
    else:
        save(args.out, compare(args.c8, args.practical))


if __name__ == "__main__":
    main()
