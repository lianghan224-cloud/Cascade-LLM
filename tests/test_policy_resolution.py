"""Shared policy inputs used by validate and run."""

import unittest
import json
from pathlib import Path
import sys
import tempfile
from unittest import mock

from layer_streaming import ExecutionPolicy, LlamaModelAdapter, WeightFormat
from layer_streaming.policy_resolution import (
    effective_policy_report,
    resolve_execution_policy,
)
from tests.test_plan import tiny_config
from tools import run_llama31

TOOLS_PATH = str(Path(__file__).resolve().parents[1] / "tools")
sys.path.insert(0, TOOLS_PATH)
from tools import accept_checkpoint
sys.path.remove(TOOLS_PATH)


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
            embedding_mode="resident",
        )
        self.assertEqual(policy.prefetch_depth, 0)
        self.assertEqual(policy.embedding_mode.value, "resident")
        self.assertEqual(policy.lm_head_mode.value, "resident")
        with self.assertRaisesRegex(ValueError, "vocab_mode conflicts with explicit embedding_mode"):
            resolve_execution_policy(tiny_config(), vocab_mode="resident",
                                     embedding_mode="streamed")

    def test_checkpoint_quantization_and_explicit_format(self):
        config = tiny_config(
            torch_dtype="bfloat16",
            quantization_config={"bits": 8, "granularity": "per_channel"},
        )
        policy = resolve_execution_policy(config)
        self.assertEqual(policy.weight_format, WeightFormat.INT8_DEQUANT_BF16_FALLBACK)
        self.assertEqual(policy.quantization, ExecutionPolicy.from_config(config).quantization)
        with self.assertRaisesRegex(ValueError, "conflicts with checkpoint metadata"):
            resolve_execution_policy(config, weight_format="bf16")

    def test_dense_quantization_flags_fail_before_plan_allocation(self):
        for option in (
            {"quant_granularity": "per_channel"},
            {"group_size": 64},
            {"scale_dtype": "fp16"},
        ):
            with self.subTest(option=option), self.assertRaisesRegex(
                ValueError, "quantization options require"
            ):
                resolve_execution_policy(tiny_config(), **option)

    def test_effective_policy_values_and_sources_are_json_serializable(self):
        policy = resolve_execution_policy(tiny_config(), prefetch_depth=0)
        report = effective_policy_report(policy, {"prefetch_depth": "cli"})
        self.assertEqual(report["values"]["prefetch_depth"], 0)
        self.assertEqual(report["option_sources"]["prefetch_depth"], "cli")
        json.dumps(report)

    def test_validate_and_run_config_make_same_effective_plan(self):
        config = tiny_config()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "options.json"
            path.write_text(json.dumps({
                "checkpoint": "/not-loaded",
                "granularity": "matrix_group",
                "weight_store": "pinned_staging",
                "slots": 2,
                "prefetch_depth": 0,
                "embedding_mode": "resident",
                "lm_head_mode": "streamed",
                "vocab_chunk_mib": 1,
            }))
            with mock.patch("sys.argv", ["run", "--config", str(path)]):
                run_args = run_llama31.parse_args()
            with mock.patch("sys.argv", [
                "validate", "--config", str(path), "--output", str(path.parent / "result.json")
            ]):
                validate_args = accept_checkpoint.parse_args()
        def resolved(args):
            return resolve_execution_policy(
                config, granularity=args.granularity, weight_store=args.weight_store,
                slots=args.slots, prefetch_depth=args.prefetch_depth,
                vocab_mode=args.vocab_mode, embedding_mode=args.embedding_mode,
                lm_head_mode=args.lm_head_mode,
                vocab_chunk_bytes=int(args.vocab_chunk_mib * 1024 ** 2),
            )
        self.assertEqual(resolved(run_args), resolved(validate_args))
        self.assertEqual(resolved(run_args).prefetch_depth, 0)


if __name__ == "__main__":
    unittest.main()
