"""Monotonic outer-wall timing for complete sampled generation."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from time import perf_counter


def config_fingerprint(config):
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"),
                         default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resource_config(checkpoint, config, policy, device, **resources):
    """Bind each initialization record to the effective resource placement."""
    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_revision": getattr(config, "_commit_hash", None),
        "model_type": getattr(config, "model_type", None),
        "device": str(device),
        "policy": asdict(policy),
        **resources,
    }


class GenerationTiming:
    def __init__(self, resource_config, *, clock=perf_counter,
                 synchronize=None, scope="engine", init_scope="resources_after_preflight"):
        self.resource_config = dict(resource_config)
        self.fingerprint = config_fingerprint(self.resource_config)
        self.clock = clock
        self.synchronize = synchronize or (lambda: None)
        self.scope = scope
        self.init_scope = init_scope
        self.init_start = clock()
        self.ready_at = None
        self._cold_recorded = False
        self._first_token_lock = Lock()

    def ready(self):
        if self.ready_at is not None:
            raise RuntimeError("initialization was already marked ready")
        self.synchronize()
        self.ready_at = self.clock()
        return self.initialization()

    def initialization(self):
        return {
            "config_fingerprint": self.fingerprint,
            "resource_config": dict(self.resource_config),
            "initialization_scope": self.init_scope,
            "clock_domain": "process_monotonic_perf_counter",
            "timestamps_seconds": {"init_start": self.init_start,
                                   "ready": self.ready_at},
            "initialization_seconds": (None if self.ready_at is None else
                                       self.ready_at - self.init_start),
            "reconfiguration": "unsupported",
        }

    def request(self, *, start_at=None, scope=None):
        if self.ready_at is None:
            raise RuntimeError("request timing requires ready resources")
        if start_at is None:
            self.synchronize()
            start_at = self.clock()
        return RequestTiming(self, start_at, scope or self.scope)


class RequestTiming:
    def __init__(self, initialization, start_at, scope):
        self.initialization = initialization
        self.start_at = float(start_at)
        self.scope = scope
        self.first_at = None
        self.last_at = None
        self.end_at = None
        self.actual_new_tokens = None
        self.cold_first_token_seconds = None

    def first_token(self):
        if self.first_at is not None:
            return
        self.initialization.synchronize()
        # Capture time and claim the initialization-wide first emission together;
        # request completion order does not define cold start.
        with self.initialization._first_token_lock:
            if self.first_at is not None:
                return
            self.first_at = self.initialization.clock()
            self.last_at = self.first_at
            if not self.initialization._cold_recorded:
                self.cold_first_token_seconds = self.first_at - self.initialization.init_start
                self.initialization._cold_recorded = True

    def next_token(self):
        if self.first_at is None:
            return self.first_token()
        self.initialization.synchronize()
        self.last_at = self.initialization.clock()

    def end(self, actual_new_tokens):
        if self.end_at is not None:
            raise RuntimeError("request was already ended")
        self.initialization.synchronize()
        self.end_at = self.initialization.clock()
        self.actual_new_tokens = int(actual_new_tokens)
        if self.actual_new_tokens < 0:
            raise ValueError("actual new token count must be nonnegative")
        return self.as_dict()

    def as_dict(self):
        ready = self.initialization.ready_at
        first = self.first_at
        elapsed = (None if self.end_at is None else self.end_at - self.start_at)
        return {
            "measurement_kind": "complete_generate",
            "scope": self.scope,
            "config_fingerprint": self.initialization.fingerprint,
            "clock_domain": "process_monotonic_perf_counter",
            "timestamps_seconds": {"request_start": self.start_at,
                                   "first_token": first,
                                   "last_token": self.last_at,
                                   "request_end": self.end_at},
            "request_ttft_seconds": (None if first is None else first - self.start_at),
            "warm_ttft_seconds": (None if first is None or self.start_at < ready
                                  else first - self.start_at),
            "cold_first_token_seconds": self.cold_first_token_seconds,
            "generation_seconds": elapsed,
            "actual_new_tokens": self.actual_new_tokens,
            "output_tokens_per_second": (
                None if elapsed is None or elapsed <= 0 or self.actual_new_tokens is None
                else self.actual_new_tokens / elapsed),
            "decode_tokens_per_second": (
                (self.actual_new_tokens - 1) / (self.last_at - first)
                if (self.actual_new_tokens is not None and self.actual_new_tokens > 1
                    and self.last_at is not None and self.last_at > first) else None),
        }


def measure_complete_generation(generate, count_new_tokens, timing, workload):
    """Use for either engine after ready; generate may mark first-token delivery."""
    request = timing.request()
    result = generate(request.first_token)
    record = request.end(count_new_tokens(result))
    record["workload"] = dict(workload)
    return result, record


def compare_complete_generations(cascade, airllm):
    """Compare equal full-generation workloads; never infer timing from microbenchmarks."""
    if cascade.get("measurement_kind") != "complete_generate" or airllm.get("measurement_kind") != "complete_generate":
        raise ValueError("comparison requires complete sampled generation on both sides")
    if cascade.get("scope") != airllm.get("scope") or not cascade.get("scope"):
        raise ValueError("comparison requires the same outer timing scope")
    if cascade.get("workload") != airllm.get("workload") or not cascade.get("workload"):
        raise ValueError("comparison requires identical checkpoint, inputs and sampling workload")
    required = {"checkpoint_revision", "input_ids", "max_new_tokens", "sampling",
                "batch", "dtype", "gpu_budget_bytes", "devices"}
    if not required <= cascade["workload"].keys() or not cascade["workload"].get("checkpoint_revision"):
        raise ValueError("comparison requires an immutable checkpoint revision and complete workload")
    count = cascade.get("actual_new_tokens")
    if count is None or count < 1 or count != airllm.get("actual_new_tokens"):
        raise ValueError("comparison requires the same positive actual new token count")
    left, right = cascade.get("generation_seconds"), airllm.get("generation_seconds")
    if left is None or right is None or min(left, right) <= 0:
        raise ValueError("comparison requires positive complete generation wall times")
    return {
        "actual_new_tokens": count,
        "cascade_output_tokens_per_second": count / left,
        "airllm_output_tokens_per_second": count / right,
        "airllm_over_cascade_generation_speedup": right / left,
        "ttft_comparable": (cascade.get("request_ttft_seconds") is not None
                            and airllm.get("request_ttft_seconds") is not None),
        "decode_comparable": (count > 1
                              and cascade.get("decode_tokens_per_second") is not None
                              and airllm.get("decode_tokens_per_second") is not None),
    }
