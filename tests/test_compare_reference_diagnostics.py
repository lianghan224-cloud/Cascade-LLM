"""Comparator must reject shape drift and non-finite values before tolerance checks."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

from tools import compare_reference
from tools.compare_reference import compare


class AcceptanceArgumentTests(unittest.TestCase):
    fields = (
        "kv_prefill_backend", "kv_attention_backend", "allow_kv_reference",
        "diagnostic_reinject_layer0_attention", "diagnostic_reinject_all_attention",
    )

    def transmitted(self, *options):
        # The console dispatcher normally adds tools/ to sys.path.
        with patch.dict(sys.modules, {"compare_reference": compare_reference}):
            from tools import accept_checkpoint as accept

        argv = ["accept_checkpoint", "--checkpoint", "model", "--output", "unused"]
        with patch.object(sys, "argv", argv + list(options)):
            args = accept.parse_args()
        policy = Mock(prefetch_depth=2, vocab_chunk_bytes=4194304)
        policy.embedding_mode.value = policy.lm_head_mode.value = "streamed"
        calls = Mock()
        with patch.object(accept, "reference_outputs", calls.reference), patch.object(
            accept, "streaming_outputs", calls.candidate
        ):
            reference, candidate = accept._comparison_outputs(
                args, policy, "config", "cpu", "prefill", "decode", "inferred"
            )
        self.assertEqual([c[0] for c in calls.mock_calls], ["reference", "candidate"])
        self.assertIs(reference, calls.reference.return_value)
        self.assertIs(candidate, calls.candidate.return_value)
        self.assertEqual(calls.reference.call_args.kwargs["capture_all_attention_inputs"],
                         args.diagnostic_reinject_all_attention)
        supplied = calls.candidate.call_args.args[0]
        self.assertEqual(calls.candidate.call_args.args[1:], ("config", "cpu", "prefill", "decode"))
        for field in self.fields:
            self.assertEqual(getattr(supplied, field), getattr(args, field), field)
        if args.diagnostic_reinject_layer0_attention or args.diagnostic_reinject_all_attention:
            self.assertIs(supplied.reinjection_reference, reference)
        else:
            self.assertFalse(hasattr(supplied, "reinjection_reference"))
        return tuple(getattr(supplied, field) for field in self.fields)

    def test_reference_parser_defaults(self):
        with patch.object(sys, "argv", ["compare_reference", "--checkpoint", "model"]):
            baseline = compare_reference.parse_args()
        defaults = self.transmitted()
        self.assertEqual(defaults, tuple(getattr(baseline, k) for k in self.fields))
        self.assertEqual(defaults, ("reference_paged_exact", "generic_cuda", False, False, False))

    def test_explicit_options_and_layer0(self):
        result = self.transmitted(
            "--kv-prefill-backend", "gather_sdpa_prefill",
            "--kv-attention-backend", "sm86", "--allow-kv-reference",
            "--diagnostic-reinject-layer0-attention",
        )
        self.assertEqual(result, ("gather_sdpa_prefill", "sm86", True, True, False))

    def test_config_precedence_and_all_layers(self):
        config = json.dumps({"kv_attention_backend": "sm80", "allow_kv_reference": True,
                             "diagnostic_reinject_all_attention": True})
        with patch.object(Path, "read_text", return_value=config):
            result = self.transmitted("--config", "in-memory.json", "--kv-attention-backend", "sm86")
        self.assertEqual(result, ("reference_paged_exact", "sm86", True, False, True))

    def test_explicit_all_layers(self):
        self.assertEqual(self.transmitted("--diagnostic-reinject-all-attention"),
                         ("reference_paged_exact", "generic_cuda", False, False, True))


class ReferenceComparisonDiagnosticsTest(unittest.TestCase):
    def test_alignment_dtype_and_failure_location(self):
        reference = {"prefill/hidden/0": torch.tensor([[[1., 2.]]], dtype=torch.bfloat16)}
        ok, results = compare(reference, {"prefill/hidden/0": torch.tensor([[[1.2, 2.]]])},
                              0.05, 0.05, 1)
        self.assertFalse(ok)
        item = results["prefill/hidden/0"]
        self.assertEqual(item["failed_elements"], 1)
        self.assertEqual(item["first_failure_index"], [0, 0, 0])
        self.assertEqual(item["reference_dtype"], "torch.bfloat16")
        self.assertEqual(item["candidate_dtype"], "torch.float32")
        ok, results = compare(reference, {"prefill/hidden/0": torch.ones(2, 1)},
                              0.05, 0.05, 1)
        self.assertFalse(ok)
        self.assertEqual(results["prefill/hidden/0"]["reason"], "shape mismatch")

    def test_non_finite_rejected(self):
        reference = {"prefill/hidden/0": torch.tensor([1.])}
        ok, results = compare(reference, {"prefill/hidden/0": torch.tensor([float("nan")])},
                              0.05, 0.05, 1)
        self.assertFalse(ok)
        self.assertFalse(results["prefill/hidden/0"]["finite"])

    def test_integer_ids_never_use_float_tolerance(self):
        ok, results = compare({"expert_ids": torch.tensor([[1, 2]])},
                              {"expert_ids": torch.tensor([[1, 3]])},
                              10, 10, 1)
        self.assertFalse(ok)
        self.assertEqual(results["expert_ids"]["failed_elements"], 1)


if __name__ == "__main__":
    unittest.main()
