"""Offline input and time contracts for a bounded Native diagnostic. No device discovery."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time

from . import practical_bench as bench
from . import practical_resume as resume
from .practical_campaign import ROOT, GROUPS
from .practical_device import require

CORE = (("llama", "whole"), ("llama", "p128"), ("qwen", "whole"), ("qwen", "p128"),
        ("qwen", "long1024"), ("llama", "long1024"), ("llama", "dynamic"), ("qwen", "dynamic"))
EXTENSIONS = (("qwen", "long512"), ("qwen", "long2048"), ("llama", "long2048"))
G2 = CORE[:4] + CORE[6:] + (("qwen", "long1024"),)
G4 = tuple(case for case in CORE if case[1]=="p128")
MIN_RESERVE = 600
PROFILE = "native_practical_sdpa"
SCHEMA = "cascade.native.diagnostic.v1"


def plan_cases(model=None, scene=None, matrix="full"):
    """An explicitly selected numerical case always follows both D1 checks."""
    require(matrix in ("full","g2","g4","g5"),"unknown matrix")
    if matrix == "g5":
        require(model is None and scene is None, "G5 always begins with the complete G2 controls")
        return G2
    if model is None and scene is None:
        return {"g2":G2, "g4":G4, "full":CORE + EXTENSIONS}[matrix]
    require(model in resume.MODELS and scene in resume.SUITE, "select one known --model and --scene together")
    return ((model, scene),)


def digest_value(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_budget(seconds, reserve):
    require(type(seconds) is int and type(reserve) is int and seconds > reserve >= MIN_RESERVE,
            "provide --seconds exceeding the exit reserve (at least 600 seconds)")


@dataclass(frozen=True)
class Window:
    started_at: float
    started_mono: float
    end: float
    reserve: int

    @classmethod
    def start(cls, seconds, reserve, config, env):
        check_budget(seconds, reserve)
        now, mono = time.time(), time.monotonic()
        end = now + seconds
        expiry = config["authorization"].get("expires_at")
        if expiry is not None:
            require(type(expiry) is int and expiry > 0, "invalid site expiry")
            end = min(end, expiry)
        if config["mode"] == "slurm" and "SLURM_JOB_END_TIME" in env:
            job_end = env["SLURM_JOB_END_TIME"]
            require(job_end.isdecimal() and int(job_end) > 0, "invalid Slurm end time")
            end = min(end, int(job_end))
        result = cls(now, mono, end, reserve)
        result.check()
        return result

    def remaining(self):
        # A wall-clock correction cannot grant extra execution time.
        return self.end - self.reserve - max(time.time(), self.started_at + time.monotonic() - self.started_mono)

    def check(self):
        left = self.remaining()
        if not math.isfinite(left) or left <= 0:
            raise TimeoutError("stopping before diagnostic cleanup reserve")
        return left


def check_panel(panel, model, scene, sm):
    """Bind token/position contracts to the actual native entry, including direct long cases."""
    from .d2_coverage import check_contract
    from .release_d2_evidence import case_check
    case = bench.read(panel/"case.json")
    cfg = bench.read(panel/"entry.json")
    checkpoint = Path(cfg["checkpoint"])
    config = bench.read(checkpoint/"config.json")
    case_check(case, config["vocab_size"])
    check_contract(case, bench.read(panel/"contract.json"), bench.sha(panel/"case.json"), bench.sha(panel/"entry.json"))
    rows = case["requests"]
    lim, controls, native = case["limits"], cfg["limits"], cfg["native"]
    require(case["case_id"] == scene and cfg["profile"] == PROFILE
            and config["model_type"] == {"llama": "llama", "qwen": "qwen3"}[model]
            and native["sm"] == sm and native["max_context"] == lim["max_context_tokens"]
            and native["prefill_batch_tokens"] == lim["max_batch_tokens"]
            and controls["max_batch_size"] == lim["max_batch_requests"]
            and all(controls[k] == lim[k] for k in ("max_active", "page_count", "page_size", "prefill_chunk_tokens")),
            "model, phase, limits or target drift")
    if scene.startswith("long"):
        length = int(scene[4:])
        require(len(rows) == 1 and len(rows[0]["prompt_ids"]) == length and len(rows[0]["forced_ids"]) == 7
                and lim["prefill_chunk_tokens"] == lim["max_batch_tokens"] == 256
                and lim["max_context_tokens"] == length + 8 and lim["max_batch_requests"] == 1
                and lim["page_size"] == 16 and lim["page_count"] == (length + 23)//16,
                "a long diagnostic must use the entire frozen prompt and seven Decode steps")
        bench.timing_input(panel.parent, str(length))
    if scene in ("whole", "p128"):
        chunk = 129 if scene == "whole" else 64
        require([len(r["prompt_ids"]) for r in rows] == [127, 128, 129]
                and all(len(r["forced_ids"]) == 3 for r in rows)
                and lim["prefill_chunk_tokens"] == chunk and lim["max_batch_tokens"] == 3*chunk,
                "unexpected boundary workload")
    if scene == "dynamic":
        require(len(rows) == 8 and lim["page_size"] == 16 and lim["max_batch_requests"] == 4
                and lim["prefill_chunk_tokens"] == 15 and lim["max_batch_tokens"] == 24
                and rows[0].get("cancel_tick") == 2 and rows[7].get("admit_tick") == 3
                and case["assertions"]["require_live_join"] is True, "dynamic joins or cancellation changed")
    return case, cfg, config


def native_bound(case, cfg, config):
    """Use the provider's own admission arithmetic. No CUDA target check or allocation."""
    from layer_streaming.attention_target import AttentionTarget
    from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchPlan
    lim, native = case["limits"], cfg["native"]
    h = config["num_attention_heads"]
    geom = (h, config["num_key_value_heads"], config.get("head_dim") or config["hidden_size"]//h)
    plan = NativeVarlenResearchPlan(target=AttentionTarget(native["sm"]), device_index=0,
        provider=PROFILE, geometry=geom, page_size=lim["page_size"],
        max_batch_requests=lim["max_batch_requests"], max_visible_length=native["max_context"],
        max_prefill_tokens=lim["prefill_chunk_tokens"], max_prefill_batch_tokens=native["prefill_batch_tokens"],
        workspace_bytes=native["workspace_mib"] * 2**20, attention_mode=native.get("attention_mode","requestwise"))
    execution = plan.execution
    if "attention_mode" in native:
        require(native["attention_mode"]=="bucketed_sdpa" and execution.compact_output
                and not execution.requestwise_decode and execution.attention_mode=="bucketed_sdpa",
                "bucketed attention mode lost")
    else:
        require(execution.compact_output and execution.requestwise_decode, "unexpected phase execution")
    return dict(geometry=list(geom), layers=config["num_hidden_layers"], execution=execution.report(),
                attention_workspace_bytes=execution.total_reserved_bytes)


def rank_receipt(report, *, checkpoint, provider):
    """Bind planned host staging, KV, workspace, LM head and physical rank to one service route."""
    route = report["native_phased_decode"]
    ranks = report["ranks"]
    require(report["device"] == "cuda" and report["mode"] == "single"
            and report["checkpoint"] == str(checkpoint) and report["weight_mode"] == "pinned_staging"
            and report["topology"] == dict(dp=1, pp=1, ep=1, tp=1)
            and len(ranks) == 1 and ranks[0]["rank"] == 0 and ranks[0]["layers"] == [0, provider["layers"]]
            and route["execution"] == provider["execution"] and route["decode"] == PROFILE
            and route["prefill"] == "gather_sdpa_prefill" and route["fallback"] is False
            and route["planned_writer"]["name"] == "native_cuda_kv"
            and route["phase_separated"] is True and report["lm_head"] == route["lm_head"],
            "wrong single-rank service, writer or workspace plan")
    budget = ranks[0]["streaming_budget"]
    require(all(type(v) is int and v >= 0 for v in budget.values())
            and budget["host_total_bytes"] >= budget["host_pinned_bytes"] > 0
            and budget["gpu_total_bytes"] >= budget["gpu_weight_bytes"] + budget["gpu_kv_bytes"]
                + provider["attention_workspace_bytes"]
            and budget["gpu_kv_bytes"] == ranks[0]["kv_capacity_bytes"] > 0,
            "missing host, device, KV or attention budget")
    return {k:report[k] for k in ("device","mode","checkpoint","weight_mode","host_arena","lm_head",
            "slots","prefetch_depth","safety_margin_mib","scheduler","kv","native_phased_decode","ranks")}


def rank_plan(cfg, checkpoint, provider, *, packed=False):
    """Run the formal plan-only service arithmetic, without constructing a service or a device."""
    from contextlib import redirect_stdout
    from io import StringIO
    from layer_streaming.entry_manifest import BASE, GPU, service_arguments
    from .serve_native_varlen_research import main as serve
    controls = {**BASE, **GPU}
    require(cfg["limits"].keys() <= controls.keys()
            and all(type(v) is int and v >= int(k != "prefetch_depth") for k,v in cfg["limits"].items()),
            "invalid rank controls")
    controls.update(cfg["limits"])
    args = service_arguments(PROFILE, checkpoint, controls, cfg["native"])
    declared = cfg["native"].get("dense_compute_mode")
    if packed and declared is None:
        args.extend(("--dense-compute-mode","packed_live_rows"))
    if declared is not None:
        require(not packed or declared == "packed_live_rows", "conflicting Linear modes")
        packed = declared == "packed_live_rows"
    with redirect_stdout(StringIO()) as output:
        serve([*args, "--plan-only"])
    raw=json.loads(output.getvalue())
    require(raw.get("dense_compute_mode")==("packed_live_rows" if packed else None),"wrong Linear mode")
    receipt = rank_receipt(raw, checkpoint=checkpoint, provider=provider)
    budget = receipt["ranks"][0]["streaming_budget"]
    for key, control in (("host_total_bytes","host_budget_mib"), ("host_pinned_bytes","pinned_budget_mib"),
                         ("gpu_weight_bytes","gpu_weight_budget_mib")):
        require(budget[key] <= controls[control]*2**20, "rank exceeds "+control)
    return receipt


def build_plan(paths, config, cases):
    """Recompute the original offline gates in a masked process before any site sampling."""
    from .practical_long_inputs import tokenizer_identity
    from .qualify_release_d2 import wheel_pin
    from layer_streaming.entry_manifest import load_manifest
    from .qualify_release_d2 import check_entry
    require(Path.cwd().resolve() == ROOT, "start from the clean controller checkout")
    version = bench.checkout(ROOT)
    require(version == config["version"] and version[0] != bench.C8
            and bench.checkout(paths["c8"])[0] == bench.C8, "wrong source version")
    suite = paths["inputs"]
    resume.check_inputs(suite, config["suite_sha256"])
    wheel = wheel_pin(paths["wheel"])
    require(wheel["sha256"] == config["wheel_sha256"], "wheel changed before diagnostic")
    pins = resume.model_identity(suite)
    index = bench.read(suite/"inputs.json")
    # The two D1 workloads are mandatory even for a direct long or one-family replay.
    required = dict.fromkeys([*((m, "dynamic") for m in resume.MODELS), *cases])
    from layer_streaming.execution_precision import contract
    from .t06_semantics import frontend
    panels, semantics = {}, {}
    for model, scene in required:
        panel = suite/model/scene
        case, cfg, config_json = check_panel(panel, model, scene, config["sm"])
        checkpoint = Path(cfg["checkpoint"]).resolve(strict=True)
        # Hash all payloads once per family; the service and HF independently rebind every case.
        if scene == "dynamic":
            tokenizer_identity(checkpoint, suite/"weights.sha256", cfg["checkpoint_sha256"])
            manifest = load_manifest(panel/"entry.json")
            semantics[model] = frontend(checkpoint)
            check_entry(manifest, case, checkpoint, config["sm"], cfg["native"]["workspace_mib"],
                        cfg["limits"]["gpu_weight_budget_mib"])
        prefix = f"{model}/{scene}/"
        files = {k[len(prefix):]: v for k, v in index.items() if k.startswith(prefix)}
        rows = sum(len(r["prompt_ids"])+len(r["forced_ids"]) for r in case["requests"])
        provider = native_bound(case, cfg, config_json)
        service = rank_plan(cfg, checkpoint, provider)
        proofs={}
        if config["sm"]=="sm89":
            from .t06_gemm_proof import plan_for_case,plan_receipt
            for role in (r for group in GROUPS.values() for r in group):
                proof=plan_for_case(cfg,case,role=role,budget=service["ranks"][0]["streaming_budget"])
                proofs[role]=digest_value(plan_receipt(proof))
        panels[model+"/"+scene] = dict(model=model, scene=scene, files=files, service=service, gemm=proofs,
            checkpoint=str(checkpoint), checkpoint_sha256=cfg["checkpoint_sha256"],
            paths=dict(executor="layer_streaming.qwen3.Qwen3DecodeExecutor" if model == "qwen"
                       else "layer_streaming.llama31.Llama31DecodeExecutor",
                       prefill="gather_sdpa_prefill", decode=PROFILE, writer="native_cuda_kv"),
            controls=cfg["limits"], native=cfg["native"], provider=provider,
            minimum_free_disk_bytes=8*4*config_json["vocab_size"]*rows + (22 << 30))
    require(bench.checkout(ROOT) == version, "source changed during diagnostic plan")
    bench.check_suite(suite, config["suite_sha256"])
    extra = dict(precision=contract(),semantics=semantics)
    if config.get("run_large_plus"):
        from . import t06_large_plan as large
        require(config["run_large"] is True and not config["compute_compare"] and tuple(cases)==G2
                and config["matrix"]=="g2" and config["sm"]=="sm89" and config["mode"]=="rental"
                and bench.sha(paths["pins"])==config["pins_sha256"],"G3+ needs L40S G2 with G3")
        extra["large_plus"]=large.plan(paths["models"]/large.g3.MODEL,paths["pins"],live=False)
    if config.get("compute_compare"):
        from .t05_factorial import plan_comparison
        extra["comparison"] = plan_comparison(suite,panels)
    if config.get("fusion") is not None:
        from .r6_diagnostic import plan
        require(config.get("compute_compare") is True and not config.get("run_large")
                and (config.get("matrix")=="g4" and tuple(cases)==G4 or
                     config.get("matrix")=="g5" and tuple(cases)==G2 and config.get("g5")),
                "R6 requires both D controls")
        extra["r6"]=plan(config["fusion"],panels)
    return dict(schema=SCHEMA, scope="DIAGNOSTIC_ONLY", qualification=False, profile=PROFILE, **extra,
                version=version, wheel=wheel, sm=config["sm"], suite_sha256=config["suite_sha256"],
                models=pins, groups=GROUPS, d1=list(resume.MODELS), panels=panels,
                cases=[list(item) for item in cases], paths={k:str(paths[k]) for k in ("inputs","wheel","c8")})


def case_pin(plan, model, scene):
    """Everything needed to repeat the same numerical inputs, plus the mandatory D1 pair."""
    ids = {model+"/"+scene, *(m+"/dynamic" for m in resume.MODELS)}
    # Replaying a baseline failure never authorizes an additional G4 experiment.
    return {**{k:v for k,v in plan.items() if k not in ("comparison","r6","large_plus")}, "cases":[[model, scene]],
            "panels":{k:v for k,v in plan["panels"].items() if k in ids}}


def replay_spec(plan, model, scene, binding):
    pin = case_pin(plan, model, scene)
    return dict(schema=SCHEMA, scope="SINGLE_CASE_REPLAY", model=model, scene=scene,
                original_uuid=binding["uuid"], frozen=pin, frozen_sha256=digest_value(pin))


def require_replay(spec, plan):
    model, scene = spec["model"], spec["scene"]
    require(spec["schema"] == SCHEMA and spec["scope"] == "SINGLE_CASE_REPLAY"
            and plan["cases"] == [[model, scene]] and spec["frozen_sha256"] == digest_value(plan)
            and spec["frozen"] == plan, "replay input, source, model or execution plan changed")
    bench.check_uuid(spec["original_uuid"])
