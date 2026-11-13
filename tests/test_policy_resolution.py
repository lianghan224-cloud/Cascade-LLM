"""Shared policy inputs used by validate and run."""

import unittest
import json

from layer_streaming import ExecutionPolicy, LlamaModelAdapter, WeightFormat
from layer_streaming.policy_resolution import (
    effective_policy_report,
    resolve_execution_policy,
)
from test_plan import tiny_config


class PolicyResolutionTest(unittest.TestCase):
    def test_matching_inputs_make_matching_plan(self):
        config = tiny_config(torch_dtype="bfloat16")
        options = dict(
            granularity="matrix_group",
            weight_store="pinned_staging",
            vocab_mode="streamed",
            slots=2,
            prefetch_depth=2,
        )
        validate_policy = resolve_execution_policy(config, **options)
        run_policy = resolve_execution_policy(config, **options)
        adapter = LlamaModelAdapter()
        self.assertEqual(validate_policy, run_policy)
        self.assertEqual(
            adapter.build_execution_plan(config, validate_policy).as_dict(),
            adapter.build_execution_plan(config, run_policy).as_dict(),
        )

    def test_zero_prefetch_and_legacy_vocab_alias_are_explicit(self):
        policy = resolve_execution_policy(
            tiny_config(),
            slots=3,
            prefetch_depth=0,
            vocab_mode="resident",
            embedding_mode="streamed",
        )
        self.assertEqual(policy.prefetch_depth, 0)
        self.assertEqual(policy.embedding_mode.value, "resident")
        self.assertEqual(policy.lm_head_mode.value, "resident")

    def test_checkpoint_quantization_and_explicit_format(self):
        config = tiny_config(
            torch_dtype="bfloat16",
            quantization_config={"bits": 8, "granularity": "per_channel"},
        )
        policy = resolve_execution_policy(config)
        self.assertEqual(policy.weight_format, WeightFormat.INT8_DEQUANT_BF16_FALLBACK)
        self.assertEqual(policy.quantization, ExecutionPolicy.from_config(config).quantization)
        dense = resolve_execution_policy(config, weight_format="bf16")
        self.assertEqual(dense.weight_format, WeightFormat.BF16)
        self.assertIsNone(dense.quantization)

    def test_effective_policy_values_and_sources_are_json_serializable(self):
        policy = resolve_execution_policy(tiny_config(), prefetch_depth=0)
        report = effective_policy_report(policy, {"prefetch_depth": "cli"})
        self.assertEqual(report["values"]["prefetch_depth"], 0)
        self.assertEqual(report["option_sources"]["prefetch_depth"], "cli")
        json.dumps(report)


if __name__ == "__main__":
    unittest.main()
