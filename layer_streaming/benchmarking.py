"""Versioned synthetic benchmark result types and aggregation helpers."""

from dataclasses import MISSING, asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from typing import Optional, Tuple


BENCHMARK_REPORT_SCHEMA_VERSION = 3
BENCHMARK_MEASUREMENT = {
    "measurement_kind": "preset_token_forward_microbenchmark",
    "ttft_ms_scope": "prefill_forward_return_without_sampling",
    "complete_generation_seconds": None,
    "input_recipe": "preset_tokens_v1",
}
COMPARISON_FACTORS = ("gpu_resident_weight_budget_bytes", "kv_block_size",
                      "vocab_chunk_bytes")


def comparison_fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_stamp(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


@dataclass(frozen=True)
class BenchmarkCheckpointIdentity:
    """Content identity plus local change detection; not a trusted loader attestation."""

    weights_sha256: str
    model_config_sha256: str
    _files: tuple = field(repr=False)

    @classmethod
    def capture(cls, checkpoint):
        from .checkpoint import _discover_files

        checkpoint = Path(checkpoint).resolve(strict=True)
        index_path = checkpoint / "model.safetensors.index.json"
        try:
            index_stamp = _file_stamp(index_path)
        except FileNotFoundError:
            index_stamp = None
        root, weight_map, shards = _discover_files(checkpoint)
        if not checkpoint.is_dir() or not shards:
            raise ValueError("benchmark checkpoint must be a nonempty model directory")
        names = tuple(dict.fromkeys(str(p.relative_to(root)) for p in shards))
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
            raise ValueError("shard paths must be relative to the checkpoint")
        filenames = ["config.json", "generation_manifest.json"]
        if weight_map is not None:
            filenames.append("model.safetensors.index.json")
        before = []
        hashes = {}
        for name in dict.fromkeys([*filenames, *names]):
            path = root / name
            if name == "generation_manifest.json" and not path.exists():
                before.append((path, None))
                continue
            with path.open("rb") as source:
                stamp = _file_stamp(path)
                st = os.fstat(source.fileno())
                if stamp != (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns):
                    raise ValueError("checkpoint files changed while opening")
                hashes[name] = _stream_sha256(source)
                before.append((path, stamp))
        if weight_map is None:
            before.append((root / "model.safetensors.index.json", None))
        result = cls(comparison_fingerprint({"weight_map": weight_map or {},
                                            "shards": {name: hashes[name] for name in names}}),
                     hashes["config.json"], tuple(before))
        result.verify_unchanged()
        # Detect an index replacement between reading its map and opening the files.
        if next(stamp for path, stamp in before if path == index_path) != index_stamp:
            raise ValueError("checkpoint file mapping changed while hashing")
        return result

    def verify_unchanged(self):
        for path, stamp in self._files:
            try:
                current = _file_stamp(path)
            except FileNotFoundError:
                current = None
            if current != stamp:
                raise ValueError("checkpoint changed during benchmark: {}".format(path.name))


def _stream_sha256(source):
    digest = hashlib.sha256()
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()



@dataclass(frozen=True)
class BenchmarkCase:
    checkpoint: str
    weight_format: str
    backend_requested: str
    granularity: str
    weight_store: str
    vocab_mode: str
    slot_count: int
    prefetch_depth: int
    prefill_tokens: int
    decode_tokens: int
    embedding_placement: str = "streamed"
    lm_head_placement: str = "streamed"
    gpu_resident_weight_budget_bytes: int = 0

    checkpoint_weights_sha256: Optional[str] = None
    model_config_sha256: Optional[str] = None

    @property
    def case_id(self):
        return "/".join(
            (
                "weights-{}".format(self.checkpoint_weights_sha256
                                    or comparison_fingerprint(self.checkpoint)),
                "config-{}".format(self.model_config_sha256 or "unknown"),
                "in{}".format(self.prefill_tokens),
                "out{}".format(self.decode_tokens),
                self.weight_format,
                self.backend_requested,
                self.granularity,
                self.weight_store,
                self.vocab_mode,
                "s{}".format(self.slot_count),
                "p{}".format(self.prefetch_depth),
                "e-{}".format(self.embedding_placement),
                "lm-{}".format(self.lm_head_placement),
                "r{}".format(self.gpu_resident_weight_budget_bytes),
            )
        )

    def as_dict(self):
        result = asdict(self)
        result["case_id"] = self.case_id
        return result

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value.pop("case_id", None)
        value.setdefault(
            "embedding_placement", value.get("vocab_mode", "streamed")
        )
        value.setdefault(
            "lm_head_placement", value.get("vocab_mode", "streamed")
        )
        value.setdefault("gpu_resident_weight_budget_bytes", 0)
        return cls(**value)


@dataclass(frozen=True)
class BenchmarkMetrics:
    pageable_to_pinned_ms: float
    combined_weight_scale_h2d_ms: float
    weight_h2d_bytes: int
    scale_h2d_bytes: int
    dequant_ms: float
    gemm_ms: float
    attention_ms: float
    embedding_ms: float
    lm_head_ms: float
    source_wait_ms: float
    compute_wait_ms: float
    ttft_ms: float
    decode_ms_per_token: float
    gpu_peak_allocated_bytes: int
    gpu_peak_reserved_bytes: int
    source_queue_max_depth: int
    ready_queue_max_depth: int
    transformer_weight_h2d_bytes_per_forward: float = 0.0
    lm_head_h2d_bytes_per_forward: float = 0.0
    effective_pageable_to_pinned_gbps: float = 0.0
    effective_h2d_gbps: float = 0.0
    source_stall_ratio: float = 0.0
    compute_stall_ratio: float = 0.0
    overlap_ratio: float = 0.0
    resident_weight_bytes: int = 0
    streamed_weight_bytes: int = 0
    resident_hit_ratio: float = 0.0
    transformer_compute_ms: float = 0.0
    decode_p50_ms: float = 0.0
    decode_p95_ms: float = 0.0
    decode_p99_ms: float = 0.0
    decode_first_window_ms: float = 0.0
    decode_last_window_ms: float = 0.0
    decode_latency_drift_ratio: float = 0.0
    decode_latency_window_tokens: int = 0

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        for name, item in cls.__dataclass_fields__.items():
            if name not in value and item.default is not MISSING:
                value[name] = item.default
        return cls(**value)


@dataclass(frozen=True)
class BenchmarkResult:
    case: BenchmarkCase
    status: str
    skip_reason: Optional[str]
    actual_backends: Tuple[str, ...]
    fallback_backends: Tuple[str, ...]
    samples: Tuple[BenchmarkMetrics, ...]
    median: Optional[BenchmarkMetrics]
    variability: dict = field(default_factory=dict)
    initialization: dict = field(default_factory=dict)
    comparison_identity: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "case": self.case.as_dict(),
            "status": self.status,
            "skip_reason": self.skip_reason,
            "actual_backends": list(self.actual_backends),
            "fallback_backends": list(self.fallback_backends),
            "samples": [item.as_dict() for item in self.samples],
            "median": (
                None if self.median is None else self.median.as_dict()
            ),
            "variability": dict(self.variability),
            "initialization": dict(self.initialization),
            "comparison_identity": dict(self.comparison_identity),
        }

    @classmethod
    def from_dict(cls, value):
        return cls(
            case=BenchmarkCase.from_dict(value["case"]),
            status=value["status"],
            skip_reason=value.get("skip_reason"),
            actual_backends=tuple(value.get("actual_backends", ())),
            fallback_backends=tuple(value.get("fallback_backends", ())),
            samples=tuple(
                BenchmarkMetrics.from_dict(item)
                for item in value.get("samples", ())
            ),
            median=(
                None
                if value.get("median") is None
                else BenchmarkMetrics.from_dict(value["median"])
            ),
            variability=dict(value.get("variability", {})),
            initialization=dict(value.get("initialization", {})),
            comparison_identity=dict(value.get("comparison_identity", {})),
        )


@dataclass(frozen=True)
class BenchmarkSuiteReport:
    schema_version: int
    synthetic_only: bool
    hardware: dict
    software: dict
    results: Tuple[BenchmarkResult, ...]
    baseline_comparisons: Tuple[dict, ...] = ()
    comparison_environment: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "schema_version": self.schema_version,
            "synthetic_only": self.synthetic_only,
            **BENCHMARK_MEASUREMENT,
            "comparison_environment": dict(self.comparison_environment),
            "hardware": dict(self.hardware),
            "software": dict(self.software),
            "results": [item.as_dict() for item in self.results],
            "baseline_comparisons": [
                dict(item) for item in self.baseline_comparisons
            ],
        }

    def to_json(self, indent=2):
        return json.dumps(self.as_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_dict(cls, value):
        version = int(value["schema_version"])
        if version not in {1, 2, BENCHMARK_REPORT_SCHEMA_VERSION}:
            raise ValueError(
                "unsupported benchmark report schema version {}".format(
                    version
                )
            )
        return cls(
            schema_version=BENCHMARK_REPORT_SCHEMA_VERSION,
            synthetic_only=bool(value["synthetic_only"]),
            hardware=dict(value["hardware"]),
            software=dict(value["software"]),
            comparison_environment=dict(value.get("comparison_environment", {})),
            results=tuple(
                BenchmarkResult.from_dict(item)
                for item in value["results"]
            ),
            baseline_comparisons=tuple(
                dict(item)
                for item in value.get("baseline_comparisons", ())
            ),
        )


def median_metrics(samples):
    samples = tuple(samples)
    if not samples:
        return None
    values = {}
    for name in BenchmarkMetrics.__dataclass_fields__:
        items = [getattr(sample, name) for sample in samples]
        median = statistics.median(items)
        field_type = BenchmarkMetrics.__dataclass_fields__[name].type
        values[name] = int(median) if field_type is int else float(median)
    return BenchmarkMetrics(**values)


def metric_variability(samples):
    """Return sample standard deviation and coefficient of variation."""

    samples = tuple(samples)
    result = {}
    for name in BenchmarkMetrics.__dataclass_fields__:
        values = [float(getattr(sample, name)) for sample in samples]
        mean = statistics.mean(values) if values else None
        stddev = statistics.stdev(values) if len(values) > 1 else None
        result[name] = {
            "mean": mean,
            "stddev": stddev,
            "coefficient_of_variation": (
                None if stddev is None or mean == 0.0 else abs(stddev / mean)
            ),
        }
    return result



def summarize_variability(samples):
    samples = tuple(samples)
    metrics = metric_variability(samples)
    cvs = [metrics[name]["coefficient_of_variation"] for name in
           ("ttft_ms", "decode_ms_per_token")]
    latency_cv = None if any(value is None for value in cvs) else max(cvs)
    stable = None if latency_cv is None else latency_cv < 0.05
    return {
        "metrics": metrics,
        "sample_count": len(samples),
        "latency_cv_threshold": 0.05,
        "max_latency_cv": latency_cv,
        "stable": stable,
        "status": ("insufficient_samples" if len(samples) < 2 else
                   "unavailable" if stable is None else "stable" if stable else "unstable"),
    }


def compare_benchmark_reports(current, baseline, *, factor=None):
    """Compare unique measurements only, holding every non-selected dimension fixed."""
    if factor is not None and factor not in COMPARISON_FACTORS:
        raise ValueError("unsupported comparison factor: {}".format(factor))

    def is_sha(value):
        return isinstance(value, str) and len(value) == 64 and all(
            c in "0123456789abcdef" for c in value)

    def backend_names(value, *, empty_ok=False):
        return (isinstance(value, (list, tuple)) and (empty_ok or bool(value))
                and all(isinstance(name, str) and bool(name) for name in value))

    def positive_int(value):
        return type(value) is int and value > 0

    def index(report):
        entries = {}
        identities = []
        actual_measurement = {key: report.get(key) for key in BENCHMARK_MEASUREMENT}
        environment = report.get("comparison_environment")
        complete_environment = (
            isinstance(environment, dict) and
            all(environment.get(key) not in (None, "", {}, []) for key in
                ("platform", "cpu", "host_memory_limit_bytes", "gpu", "physical_gpu",
                 "driver", "torch", "cuda", "python", "runtime_features", "dependencies"))
        )
        for item in report.get("results", []):
            case = item.get("case", {})
            evidence = item.get("comparison_identity") or {}
            group = exact = factor_value = None
            reason = None
            if item.get("status") != "ok" or item.get("median") is None:
                reason = "case_not_successful"
            elif (report.get("schema_version") != BENCHMARK_REPORT_SCHEMA_VERSION
                  or actual_measurement != BENCHMARK_MEASUREMENT or not complete_environment):
                reason = "insufficient_measurement_or_environment_evidence"
            elif (not all(is_sha(case.get(key)) for key in
                          ("checkpoint_weights_sha256", "model_config_sha256"))
                  or not all(key in case and case[key] is not None for key in
                             BenchmarkCase.__dataclass_fields__ if key != "checkpoint")
                  or not all(key in evidence and evidence[key] is not None for key in (
                      "kv_block_size", "vocab_chunk_bytes", "policy",
                      "attention_execution", "backend_phase_plan", "placement",
                      "measurement", "synthetic", "provider", "source_sha256"))
                  or not isinstance(evidence["policy"], dict)
                  or not isinstance(evidence["placement"], dict)
                  or not isinstance(evidence["attention_execution"], dict)
                  or not positive_int(evidence["attention_execution"].get("total_calls"))
                  or not evidence["attention_execution"].get("decisions")
                  or not isinstance(evidence["measurement"], dict)
                  or evidence["measurement"].get("batch") != 1
                  or not isinstance(evidence["synthetic"], bool)
                  or not backend_names(item.get("actual_backends"))
                  or not backend_names(item.get("fallback_backends"), empty_ok=True)
                  or not positive_int(evidence["kv_block_size"])
                  or not positive_int(evidence["vocab_chunk_bytes"])
                  or evidence["policy"].get("vocab_chunk_bytes") != evidence["vocab_chunk_bytes"]
                  or type(case["gpu_resident_weight_budget_bytes"]) is not int
                  or case["gpu_resident_weight_budget_bytes"] < 0
                  or not is_sha(evidence["source_sha256"])):
                reason = "insufficient_case_evidence"
            else:
                dimensions = {name: case[name] for name in BenchmarkCase.__dataclass_fields__
                              if name != "checkpoint"}
                execution = dict(evidence)
                exact_record = {"case": dimensions, "execution": execution,
                                "environment": environment,
                                "actual_backends": sorted(item["actual_backends"]),
                                "fallback_backends": sorted(item["fallback_backends"])}
                try:
                    exact = comparison_fingerprint(exact_record)
                    if factor == "gpu_resident_weight_budget_bytes":
                        factor_value = dimensions.pop(factor)
                        # Residency is the measured consequence of this factor.
                        execution.pop("placement")
                    elif factor == "kv_block_size":
                        factor_value = execution.pop(factor)
                    elif factor == "vocab_chunk_bytes":
                        factor_value = execution.pop(factor)
                        execution["policy"] = dict(execution["policy"])
                        execution["policy"].pop(factor, None)
                    group = comparison_fingerprint(exact_record)
                except (TypeError, ValueError):
                    group = exact = None
                    reason = "invalid_case_evidence"
            record = (item, group, exact, factor_value, reason)
            identities.append(record)
            if group is not None:
                entries.setdefault(group, []).append(record)
        return identities, entries

    current_rows, current_index = index(current)
    baseline_rows, baseline_index = index(baseline)
    metrics_names = ("ttft_ms", "decode_ms_per_token",
                     "transformer_weight_h2d_bytes_per_forward",
                     "lm_head_h2d_bytes_per_forward", "gpu_peak_allocated_bytes")
    comparisons = []
    for item, group, exact, factor_value, reason in current_rows:
        row = {"case_id": item.get("case", {}).get("case_id"),
               "case_identity": exact, "status": "incomparable"}
        if factor is not None:
            row["factor"] = factor
        if reason is not None:
            row["reason"] = reason
        elif len(current_index[group]) != 1:
            row["reason"] = "duplicate_or_ambiguous_current_key"
        else:
            candidates = baseline_index.get(group, [])
            if len(candidates) > 1:
                row["reason"] = "duplicate_or_ambiguous_baseline_key"
            elif not candidates:
                row["reason"] = ("insufficient_baseline_evidence"
                                 if baseline_rows and not baseline_index
                                 else "no_compatible_baseline")
            else:
                previous, _, base_exact, base_factor, _ = candidates[0]
                if factor is not None and base_factor == factor_value:
                    row["reason"] = "requested_factor_did_not_change"
                else:
                    metrics = {}
                    try:
                        for name in metrics_names:
                            old = float(previous["median"][name])
                            new = float(item["median"][name])
                            if (not math.isfinite(old) or not math.isfinite(new)
                                or min(old, new) < 0 or (name in metrics_names[:2] and min(old, new) == 0)):
                                raise ValueError("invalid metric")
                            ratio = None if old == 0 else new / old - 1.0
                            if ratio is not None and not math.isfinite(ratio):
                                raise ValueError("invalid ratio")
                            metrics[name] = {"baseline": old, "current": new,
                                             "change_ratio": ratio}
                    except (KeyError, TypeError, ValueError, OverflowError):
                        row["reason"] = "invalid_metric_evidence"
                    else:
                        row.update(status="comparable", metrics=metrics,
                                   baseline_case_id=previous["case"].get("case_id"),
                                   baseline_case_identity=base_exact)
                        if factor is not None:
                            row["factor_values"] = {"baseline": base_factor, "current": factor_value}
        comparisons.append(row)
    return tuple(comparisons)
