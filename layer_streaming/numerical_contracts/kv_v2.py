"""Model-level Numerical Contract V2 evaluation for Paged KV providers."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


KV_NUMERICAL_CONTRACT_VERSION = 2


@dataclass(frozen=True)
class KVNumericalContractV2:
    name: str
    architecture: str
    provider_name: str
    provider_abi: int
    model_id: str
    kv_dtype: str
    layout: str
    stage_envelopes: dict
    logits_generation: dict
    quality: dict
    stability: dict
    schema_version: int = KV_NUMERICAL_CONTRACT_VERSION

    def __post_init__(self):
        if int(self.schema_version) != KV_NUMERICAL_CONTRACT_VERSION:
            raise ValueError("KV Numerical Contract must use schema V2")
        required = {"attention", "residual", "mlp", "final_norm", "logits"}
        missing = required.difference(self.stage_envelopes)
        if missing:
            raise ValueError(
                "stage envelopes missing {}".format(", ".join(sorted(missing)))
            )

    def as_dict(self):
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "architecture": self.architecture,
            "provider_name": self.provider_name,
            "provider_abi": self.provider_abi,
            "model_id": self.model_id,
            "kv_dtype": self.kv_dtype,
            "layout": self.layout,
            "stage_envelopes": self.stage_envelopes,
            "logits_generation": self.logits_generation,
            "quality": self.quality,
            "stability": self.stability,
        }


def load_kv_numerical_contract(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return KVNumericalContractV2(**payload)


def _component(stage_key):
    raw = stage_key.split("/")[1]
    return "residual" if raw == "hidden" else raw


def evaluate_model_stages(contract, comparison_report, attribution_report):
    """Evaluate L2 without treating HF-SDPA as the numerical truth."""

    comparisons = comparison_report.get("comparisons", {})
    observations = {}
    violations = []
    for component, envelope in contract.stage_envelopes.items():
        items = [
            value
            for key, value in comparisons.items()
            if _component(key) == component
        ]
        observed = {
            "count": len(items),
            "max_abs_error": max(
                (float(item.get("max_abs_error", 0.0)) for item in items),
                default=0.0,
            ),
            "mean_abs_error_max": max(
                (float(item.get("mean_abs_error", 0.0)) for item in items),
                default=0.0,
            ),
            "max_relative_error": max(
                (float(item.get("max_relative_error", 0.0)) for item in items),
                default=0.0,
            ),
        }
        checks = {
            "present": bool(items),
            "max_abs_error": (
                observed["max_abs_error"] <= float(envelope["max_abs_error"])
            ),
            "mean_abs_error": (
                observed["mean_abs_error_max"]
                <= float(envelope["mean_abs_error_max"])
            ),
        }
        observed["checks"] = checks
        observed["envelope"] = envelope
        observed["passed"] = all(checks.values())
        observations[component] = observed
        if not observed["passed"]:
            violations.append("{} exceeds versioned envelope".format(component))

    attribution_complete = bool(
        attribution_report.get("conclusion", {}).get(
            "all_failed_stages_attributed", False
        )
    )
    if not attribution_complete:
        violations.append("one or more strict diagnostic failures are unexplained")
    return {
        "level": "L2",
        "passed": not violations,
        "reference_role": (
            "versioned provider/model envelope; HF SDPA/eager are diagnostics"
        ),
        "strict_hf_diagnostic_failure_count": int(
            attribution_report.get("production_failed_stage_count", 0)
        ),
        "strict_hf_identity_required": False,
        "attribution_complete": attribution_complete,
        "unexplained_spike_count": len(violations),
        "observations": observations,
        "violations": violations,
    }


def evaluate_logits_generation(contract, comparison_report, long_replay):
    rules = contract.logits_generation
    logits = [
        value
        for key, value in comparison_report.get("comparisons", {}).items()
        if _component(key) == "logits"
    ]
    fixed_top1 = all(bool(item.get("top1_equal", False)) for item in logits)
    fixed_top10 = min(
        (float(item.get("topk_consistency", 0.0)) for item in logits),
        default=0.0,
    )
    teacher_forced_top1 = float(long_replay.get("top1_agreement_rate", 0.0))
    checks = {
        "fixed_prompt_top1": fixed_top1,
        "fixed_prompt_top10": (
            fixed_top10 >= float(rules["fixed_prompt_top10_min"])
        ),
        "teacher_forced_top1": (
            teacher_forced_top1
            >= float(rules["teacher_forced_top1_min"])
        ),
        "teacher_forced_coverage": int(
            long_replay.get("sampled_positions", 0)
        )
        >= int(rules.get("teacher_forced_min_positions", 1)),
        "finite": bool(long_replay.get("all_hf_logits_finite", False)),
    }
    return {
        "level": "L3",
        "passed": all(checks.values()),
        "checks": checks,
        "fixed_prompt_count": len(logits),
        "fixed_prompt_top10_min": fixed_top10,
        "teacher_forced_positions": int(long_replay.get("sampled_positions", 0)),
        "teacher_forced_top1": teacher_forced_top1,
    }


_REFERENCE = frozenset(("reference_paged_exact", "legacy_gather_sdpa_reference"))


def _positive_count(x):
    return type(x) is int and x > 0


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _exact_zero(x):
    return type(x) is int and x == 0


def _coverage_rows(group, arm, expected):
    payload = arm.get(group, {})
    rows = payload.get("examples" if group == "perplexity" else "results")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        return None
    ids = [r.get("id") for r in rows]
    if any(type(i) is not str or not i for i in ids) or len(set(ids)) != len(ids):
        return None
    if group == "perplexity":
        if not all(_positive_count(r.get("token_count")) for r in rows):
            return None
        counts = tuple((r["id"], r["token_count"]) for r in rows)
        return counts if sum(n for _, n in counts) == expected else None
    return tuple(ids) if len(ids) == expected else None


def matching_performance_rows(contract, reports):
    """Only the observed leaf on the target architecture may supply its metrics."""
    return [
        row for report in reports
        if report.get("hardware", {}).get("architecture") == contract.architecture
        for row in report.get("results", ())
        if contract.provider_name not in _REFERENCE and row.get("supported") is True
        and row.get("provider") == row.get("attention_backend") == contract.provider_name
        and not row.get("provider_fallback_reason")
    ]


def evaluate_model_quality(contract, quality_report=None):
    rules = contract.quality
    if not quality_report:
        return {
            "level": "L4",
            "passed": False,
            "status": "not_run",
            "missing": [
                "perplexity_dataset",
                "short_text_understanding",
                "long_context_retrieval",
                "fixed_dialogue_set",
            ],
        }
    values = quality_report.get("metrics", {})
    coverage = quality_report.get("coverage", {})
    checks = {
        "finite": quality_report.get("all_finite") is True,
        "evidence_class": quality_report.get("evidence_class") == "QUALIFICATION",
        "identity": (quality_report.get("candidate_provider") == contract.provider_name
                     and quality_report.get("hardware", {}).get("architecture") == contract.architecture
                     and quality_report.get("reference_provider") in _REFERENCE
                     and contract.provider_name not in _REFERENCE),
    }
    arms = quality_report.get("providers", {})
    for arm, label in (("candidate", "candidate_provider"), ("reference", "reference_provider")):
        checks[arm + "_identity"] = (
            arms.get(arm, {}).get("provider") == quality_report.get(label) and bool(quality_report.get(label)))
    for group, field, minimum, raw in (
            ("perplexity", "perplexity_tokens", "perplexity_min_tokens", "tokens"),
            ("short_text", "short_examples", "short_min_examples", "examples"),
            ("long_context", "long_context_examples", "long_min_examples", "examples"),
            ("dialogue", "dialogue_examples", "dialogue_min_examples", "examples")):
        count = coverage.get(field)
        floor = rules.get(minimum, 1)
        checks[group.replace("short_text", "short") + "_coverage"] = (
            _positive_count(count) and _positive_count(floor) and count >= floor
            and all(_positive_count(arms.get(a, {}).get(group, {}).get(raw))
                    and arms[a][group][raw] == count for a in ("candidate", "reference")))
        evidence = [_coverage_rows(group, arms.get(arm, {}), count) for arm in ("candidate", "reference")]
        checks[group + "_rows"] = evidence[0] is not None and evidence[0] == evidence[1]
    policy = quality_report.get("candidate_kv_policy", {})
    checks["candidate_policy"] = (policy.get("attention_backend") == contract.provider_name
        and policy.get("dtype") == contract.kv_dtype and policy.get("accuracy") == "exact"
        and policy.get("selection") == "none")
    for name, field, ceiling in (
            ("perplexity", "perplexity_relative_degradation", "perplexity_relative_degradation_max"),
            ("short_text", "short_accuracy_drop_pp", "short_accuracy_drop_pp_max"),
            ("long_context", "long_hit_rate_drop_pp", "long_hit_rate_drop_pp_max"),
            ("dialogue", "dialogue_accuracy_drop_pp", "dialogue_accuracy_drop_pp_max")):
        value = values.get(field)
        checks[name] = _finite(value) and 0 <= value <= rules[ceiling]
    return {
        "level": "L4",
        "passed": all(checks.values()),
        "status": "complete",
        "checks": checks,
        "metrics": values,
        "coverage": coverage,
    }


def evaluate_production_stability(
    contract,
    soak_report,
    ownership_report,
    performance_reports,
):
    rules = contract.stability
    acceptance = soak_report.get("acceptance", {})
    ownership = ownership_report.get("acceptance", {})
    ownership_drift = ownership_report.get("resource_drift", {})
    performance_results = matching_performance_rows(contract, performance_reports)
    count = soak_report.get("decode_tokens_per_cycle")
    loads = soak_report.get("load_cycles")
    ids = soak_report.get("generated_token_ids")
    iterations = ownership_report.get("cycles")
    operations = ownership_report.get("operations", {})
    ratio = soak_report.get("latency_ms", {}).get("last_vs_first_quartile_ratio")
    required = ("ownership_graph_exact_every_sample", "quiescent_pin_count_zero",
                "all_pages_released_after_close", "thread_count_stable",
                "cuda_allocated_returned", "cuda_reserved_steady_during_cycles",
                "allocator_cache_released_after_trim")
    checks = {
        "minimum_tokens": (
            _positive_count(count) and count >= rules["minimum_generated_tokens"]
            and _positive_count(loads) and soak_report.get("provider") == contract.provider_name
            and soak_report.get("token_source") == "generated" and isinstance(ids, list)
            and len(ids) == count * loads and all(type(i) is int and i >= 0 for i in ids)),
        "cuda_allocated_zero_drift": _exact_zero(soak_report.get("resource_drift", {}).get("cuda_allocated_bytes")),
        "cuda_reserved_zero_drift": _exact_zero(soak_report.get("resource_drift", {}).get("cuda_reserved_bytes")),
        "pages_released": acceptance.get("all_pages_released") is True,
        "ref_count_exact": acceptance.get("long_request_ref_count_exact") is True,
        "pin_count_zero": acceptance.get("quiescent_pin_count_zero") is True,
        "workspace_non_linear": bool(performance_results)
            and all(_exact_zero(item.get("workspace_peak_bytes")) for item in performance_results),
        "ownership_1000_cycle": (_positive_count(iterations) and iterations >= rules.get("minimum_ownership_cycles", 1000)
            and all(ownership.get(key) is True for key in required)
            and all(value is True for value in ownership.values())
            and all(type(operations.get(op)) is int and operations[op] == iterations
                    for op in ("beam_forks_and_discards", "speculative_forks_and_commits"))),
        "ownership_cuda_allocated_zero_drift": _exact_zero(ownership_drift.get("cuda_allocated_bytes")),
        "ownership_cuda_reserved_zero_drift": _exact_zero(ownership_drift.get("cuda_reserved_bytes")),
        "latency_no_sustained_degradation": _finite(ratio) and 0 < ratio <= rules["last_first_quartile_ratio_max"],
    }
    return {
        "level": "L5",
        "passed": all(checks.values()),
        "checks": checks,
        "tokens": count if _positive_count(count) else 0,
        "latency_ms": soak_report.get("latency_ms", {}),
        "resource_drift": soak_report.get("resource_drift", {}),
        "ownership_resource_drift": ownership_drift,
        "ownership_allocator_cache_before_trim": ownership_report.get(
            "allocator_cache_before_trim", {}
        ),
    }
