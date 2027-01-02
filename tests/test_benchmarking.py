import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

from layer_streaming import (
    BENCHMARK_REPORT_SCHEMA_VERSION,
    BenchmarkCase,
    BenchmarkMetrics,
    BenchmarkResult,
    BenchmarkSuiteReport,
    median_metrics,
    metric_variability,
)


def metrics(value):
    values = {
        name: value
        for name in BenchmarkMetrics.__dataclass_fields__
    }
    for name in (
        "weight_h2d_bytes",
        "scale_h2d_bytes",
        "gpu_peak_allocated_bytes",
        "gpu_peak_reserved_bytes",
        "source_queue_max_depth",
        "ready_queue_max_depth",
    ):
        values[name] = int(value)
    return BenchmarkMetrics(**values)


class BenchmarkingTest(unittest.TestCase):
    def test_median_and_schema_round_trip(self):
        case = BenchmarkCase(
            checkpoint="/tmp/model",
            weight_format="bf16",
            backend_requested="bf16_linear",
            granularity="matrix_group",
            weight_store="pinned_staging",
            vocab_mode="streamed",
            slot_count=2,
            prefetch_depth=2,
            prefill_tokens=8,
            decode_tokens=16,
        )
        samples = (metrics(1), metrics(3), metrics(2))
        result = BenchmarkResult(
            case=case,
            status="ok",
            skip_reason=None,
            actual_backends=("bf16_linear",),
            fallback_backends=(),
            samples=samples,
            median=median_metrics(samples),
        )
        self.assertEqual(result.median.ttft_ms, 2.0)
        report = BenchmarkSuiteReport(
            schema_version=BENCHMARK_REPORT_SCHEMA_VERSION,
            synthetic_only=True,
            hardware={"gpu": "test"},
            software={"torch": "test"},
            results=(result,),
        )
        self.assertEqual(report.as_dict()["measurement_kind"],
                         "preset_token_forward_microbenchmark")
        self.assertEqual(report.as_dict()["ttft_ms_scope"],
                         "prefill_forward_return_without_sampling")
        self.assertIsNone(report.as_dict()["complete_generation_seconds"])
        restored = BenchmarkSuiteReport.from_dict(
            json.loads(report.to_json())
        )
        self.assertEqual(restored.as_dict(), report.as_dict())

    def test_unknown_schema_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            BenchmarkSuiteReport.from_dict(
                {
                    "schema_version": 999,
                    "synthetic_only": True,
                    "hardware": {},
                    "software": {},
                    "results": [],
                }
            )

    def test_schema_v1_is_read_with_m6_defaults(self):
        case = BenchmarkCase(
            checkpoint="/tmp/model",
            weight_format="bf16",
            backend_requested="bf16_linear",
            granularity="matrix_group",
            weight_store="pinned_staging",
            vocab_mode="streamed",
            slot_count=2,
            prefetch_depth=2,
            prefill_tokens=8,
            decode_tokens=16,
        )
        payload = BenchmarkSuiteReport(
            schema_version=BENCHMARK_REPORT_SCHEMA_VERSION,
            synthetic_only=True,
            hardware={},
            software={},
            results=(
                BenchmarkResult(
                    case=case,
                    status="ok",
                    skip_reason=None,
                    actual_backends=("bf16_linear",),
                    fallback_backends=(),
                    samples=(metrics(1),),
                    median=metrics(1),
                ),
            ),
        ).as_dict()
        payload["schema_version"] = 1
        for item in payload["results"]:
            item["case"].pop("embedding_placement")
            item["case"].pop("lm_head_placement")
            item["case"].pop("gpu_resident_weight_budget_bytes")
            item.pop("variability")
            for sample in item["samples"] + [item["median"]]:
                for name in (
                    "transformer_weight_h2d_bytes_per_forward",
                    "lm_head_h2d_bytes_per_forward",
                    "effective_pageable_to_pinned_gbps",
                    "effective_h2d_gbps",
                    "source_stall_ratio",
                    "compute_stall_ratio",
                    "overlap_ratio",
                    "resident_weight_bytes",
                    "streamed_weight_bytes",
                    "resident_hit_ratio",
                    "transformer_compute_ms",
                ):
                    sample.pop(name)
        restored = BenchmarkSuiteReport.from_dict(payload)
        self.assertEqual(restored.schema_version, BENCHMARK_REPORT_SCHEMA_VERSION)
        self.assertEqual(restored.results[0].median.resident_weight_bytes, 0)

    def test_variability_reports_cv(self):
        result = metric_variability((metrics(10), metrics(10), metrics(10)))
        self.assertEqual(result["ttft_ms"]["stddev"], 0.0)
        self.assertEqual(
            result["decode_ms_per_token"]["coefficient_of_variation"],
            0.0,
        )


class AlphaBenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.case = BenchmarkCase(
            checkpoint="/models/local", checkpoint_weights_sha256="a" * 64,
            model_config_sha256="b" * 64, weight_format="bf16",
            backend_requested="bf16_linear", granularity="matrix_group",
            weight_store="pinned_staging", vocab_mode="streamed", slot_count=2,
            prefetch_depth=2, prefill_tokens=8, decode_tokens=16)
        self.identity = {
            "kv_block_size": 16, "vocab_chunk_bytes": 4 << 20,
            "policy": {"vocab_chunk_bytes": 4 << 20}, "placement": {"resident": 0},
            "attention_execution": {"total_calls": 1, "decisions": ["native"]},
            "backend_phase_plan": {"decode": "bf16_linear"},
            "measurement": {"batch": 1, "warmup": 2, "repeats": 2}, "synthetic": False,
            "provider": {"name": "none"}, "source_sha256": "c" * 64,
        }
        self.environment = {name: "fixture" for name in (
            "platform", "cpu", "host_memory_limit_bytes", "gpu", "physical_gpu", "driver",
            "torch", "cuda", "python", "runtime_features", "dependencies")}

    def result(self, value=100, case=None, **identity_changes):
        return BenchmarkResult(
            case or self.case, "ok", None, ("bf16_linear",), (),
            (metrics(value), metrics(value)), metrics(value),
            comparison_identity={**self.identity, **identity_changes})

    def report(self, *rows):
        return BenchmarkSuiteReport(BENCHMARK_REPORT_SCHEMA_VERSION, False, {}, {},
                                    rows, comparison_environment=self.environment).as_dict()

    def compare(self, current, baseline, **kwargs):
        from layer_streaming.benchmarking import compare_benchmark_reports
        return compare_benchmark_reports(current, baseline, **kwargs)

    def test_checkpoint_order_and_same_name_different_weights(self):
        first = self.result()
        other = self.result(200, case=replace(self.case, checkpoint_weights_sha256="e" * 64))
        self.assertNotEqual(first.case.case_id, other.case.case_id)
        payload = self.report(first)
        rows = [self.compare(payload, self.report(*order))[0]
                for order in ((first, other), (other, first))]
        self.assertEqual(*rows)
        self.assertEqual(rows[0]["metrics"]["ttft_ms"]["change_ratio"], 0.0)
        relocated = self.result(case=replace(self.case, checkpoint="/other/root"))
        self.assertEqual(self.compare(self.report(relocated), payload)[0]["status"], "comparable")

    def test_duplicate_current_or_baseline_never_publishes_ratio(self):
        a, b = self.result(100), self.result(200)
        for left, right, reason in (
            ((a,), (a, b), "duplicate_or_ambiguous_baseline_key"),
            ((a,), (b, a), "duplicate_or_ambiguous_baseline_key"),
            ((a, b), (a,), "duplicate_or_ambiguous_current_key"),
        ):
            with self.subTest(reason=reason):
                for row in self.compare(self.report(*left), self.report(*right)):
                    self.assertEqual(row["reason"], reason)
                    self.assertNotIn("metrics", row)

    def test_only_the_explicit_single_factor_may_vary(self):
        base = self.report(self.result())
        case = replace(self.case, gpu_resident_weight_budget_bytes=4 << 30)
        current = self.report(self.result(75, case, placement={"resident": 4 << 30}))
        self.assertEqual(self.compare(current, base)[0]["status"], "incomparable")
        factor = "gpu_resident_weight_budget_bytes"
        row = self.compare(current, base, factor=factor)[0]
        self.assertEqual(row["metrics"]["ttft_ms"]["change_ratio"], -0.25)
        self.assertEqual(row["factor_values"], {"baseline": 0, "current": 4 << 30})
        self.assertEqual(self.compare(base, base, factor=factor)[0]["reason"],
                         "requested_factor_did_not_change")
        for different in (
            self.result(case=replace(case, decode_tokens=32)),
            self.result(case=case, kv_block_size=32),
            self.result(case=case, attention_execution={"total_calls": 1, "decisions": ["other"]}),
            replace(self.result(case=case), actual_backends=("other",)),
        ):
            self.assertEqual(self.compare(self.report(different), base, factor=factor)[0]["status"],
                             "incomparable")

    def test_missing_evidence_and_hardware_or_timing_mismatch(self):
        good = self.report(self.result())
        for key, value in (("schema_version", 2), ("ttft_ms_scope", "http_request")):
            baseline = deepcopy(good)
            baseline[key] = value
            self.assertEqual(self.compare(good, baseline)[0]["reason"], "insufficient_baseline_evidence")
        baseline = deepcopy(good)
        baseline["comparison_environment"]["gpu"] = "other"
        self.assertEqual(self.compare(good, baseline)[0]["reason"], "no_compatible_baseline")
        baseline = deepcopy(good)
        del baseline["results"][0]["case"]["checkpoint_weights_sha256"]
        self.assertEqual(self.compare(good, baseline)[0]["reason"], "insufficient_baseline_evidence")

    def test_checkpoint_digest_reads_content_and_detects_replacement(self):
        from layer_streaming.benchmarking import BenchmarkCheckpointIdentity
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            path = root / "model.safetensors"
            path.write_bytes(b"same length x")
            before = BenchmarkCheckpointIdentity.capture(root)
            before.verify_unchanged()
            (root / "new").write_bytes(b"same length y")
            (root / "new").replace(path)
            after = BenchmarkCheckpointIdentity.capture(root)
            self.assertNotEqual(before.weights_sha256, after.weights_sha256)
            self.assertEqual(before.model_config_sha256, after.model_config_sha256)
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                before.verify_unchanged()

    def test_checkpoint_identity_binds_shards_index_and_config(self):
        from layer_streaming.benchmarking import BenchmarkCheckpointIdentity
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = root / "config.json"
            cfg.write_text("{}")
            for shard, payload in (("one.safetensors", b"x"), ("two.safetensors", b"y")):
                (root / shard).write_bytes(payload)
            idx = root / "model.safetensors.index.json"
            idx.write_text('{"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}')
            first = BenchmarkCheckpointIdentity.capture(root)
            idx.write_text('{"weight_map":{"b":"two.safetensors","a":"one.safetensors"}}')
            same = BenchmarkCheckpointIdentity.capture(root)
            self.assertEqual(first.weights_sha256, same.weights_sha256)
            idx.write_text('{"weight_map":{"a":"two.safetensors","b":"one.safetensors"}}')
            cfg.write_text('{"changed":true}')
            other = BenchmarkCheckpointIdentity.capture(root)
            self.assertNotEqual(first.weights_sha256, other.weights_sha256)
            self.assertNotEqual(first.model_config_sha256, other.model_config_sha256)

    def test_benchmark_case_emits_comparable_observed_execution(self):
        from tools import benchmark

        args = SimpleNamespace(
            vocab_chunk_mib=4, _option_sources={}, device="cuda:0",
            prefill_tokens=8, decode_tokens=16, kv_block_size=16,
            ignore_memlock_limit=False, warmup=0, repeats=2,
            _synthetic_checkpoint=False, _provider_identity={"name": "none"},
            _source_sha256="c" * 64)
        config = SimpleNamespace(model_type="llama", vocab_size=128, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1)
        adapter = Mock()
        adapter.validate_checkpoint.return_value.ok = True
        adapter.build_geometry.return_value.head_dim = 8
        manager = Mock(page_size=16)
        observed = {"total_calls": 2, "decisions": [{"selected": "generic_cuda", "count": 2}]}
        manager.dispatcher.routing_summary.return_value = observed
        peak = metrics(10)
        with patch.multiple(
            benchmark, build_static_transformer_placement=Mock(),
            MemoryPlanner=Mock(),
            open_dense_streaming_resources=Mock(),
            PagedKVRuntime=Mock(return_value=nullcontext(manager)), compute_dtype=Mock(),
            execute_request=Mock(return_value=([{"backends": ["bf16_linear"]}], [], 10, [10])),
            make_metrics=Mock(return_value=peak),
        ), patch("layer_streaming.backend_capability.build_backend_phase_plan") as build_backend_phase_plan, patch.object(benchmark, "effective_policy_report",
                        return_value={"values": {"vocab_chunk_bytes": 4 << 20}}), patch.object(
            benchmark, "resource_config", return_value={},
        ), patch("layer_streaming.policy_resolution.resolve_execution_policy",
                 return_value=SimpleNamespace(vocab_chunk_bytes=4 << 20)) as resolve_policy, patch.object(
            benchmark.torch.cuda, "synchronize",
        ), patch.object(benchmark.torch.cuda, "reset_peak_memory_stats"):
            build_backend_phase_plan.return_value.as_dict.return_value = {"decode": "bf16_linear"}
            benchmark.build_static_transformer_placement.return_value.as_dict.return_value = {"budget_bytes": 0}
            result = benchmark.benchmark_case(self.case, config, adapter, args)
        resolve_policy.assert_called_once()
        self.assertIs(resolve_policy.call_args.args[0], config)
        self.assertEqual(resolve_policy.call_args.kwargs["vocab_chunk_bytes"], 4 << 20)
        self.assertEqual(result.status, "ok", result.skip_reason)
        self.assertEqual(result.comparison_identity["attention_execution"], observed)
        self.assertEqual(result.comparison_identity["kv_block_size"], 16)
        self.assertEqual(self.compare(self.report(result), self.report(result))[0]["status"], "comparable")

    def test_latency_stability_requires_multiple_measurements(self):
        from layer_streaming.benchmarking import summarize_variability
        for observations in ((), (metrics(10),)):
            summary = summarize_variability(observations)
            self.assertEqual(summary["status"], "insufficient_samples")
            self.assertIsNone(summary["stable"])
            self.assertIsNone(summary["max_latency_cv"])
            self.assertIsNone(summary["metrics"]["ttft_ms"]["stddev"])
        self.assertIs(summarize_variability((metrics(10), metrics(10)))["stable"], True)
        self.assertIs(summarize_variability((metrics(10), metrics(20)))["stable"], False)


if __name__ == "__main__":
    unittest.main()
