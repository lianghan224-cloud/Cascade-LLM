"""Comparator must reject shape drift and non-finite values before tolerance checks."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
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
        self.assertEqual(defaults, ("gather_sdpa_prefill", "generic_cuda", False, False, False))

    def test_explicit_reference_keeps_permission_boundary(self):
        cases = (("--kv-prefill-backend", "reference_paged_exact"),
                 ("--device", "cpu"), ("--allow-kv-reference",))
        for argv in cases:
            with self.subTest(argv=argv):
                with patch.object(sys, "argv", ["compare_reference", "--checkpoint", "model", *argv]):
                    args = compare_reference.parse_args()
                self.assertEqual(args.kv_prefill_backend, "reference_paged_exact")
                self.assertEqual(args.allow_kv_reference, "--allow-kv-reference" in argv)
                self.assertEqual(self.transmitted(*argv), tuple(getattr(args, key) for key in self.fields))
        config = json.dumps({"kv_prefill_backend": "reference_paged_exact"})
        with patch.object(Path, "read_text", return_value=config):
            result = self.transmitted("--config", "in-memory.json")
        self.assertEqual(result, ("reference_paged_exact", "generic_cuda", False, False, False))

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
                         ("gather_sdpa_prefill", "generic_cuda", False, False, True))


class StreamingCandidateTests(unittest.TestCase):
    @staticmethod
    def options(*extra):
        with patch.object(sys, "argv", ["compare_reference", "--checkpoint", "unused", *extra]):
            return compare_reference.parse_args()

    @staticmethod
    def config(family="qwen3", **extra):
        from transformers import AutoConfig

        config = AutoConfig.for_model(
            family, hidden_size=64 if family == "llama" else 48,
            head_dim=16, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, vocab_size=128, intermediate_size=128,
            max_position_embeddings=256, torch_dtype="bfloat16",
            tie_word_embeddings=True, sliding_window=None,
        )
        for key, value in extra.items():
            setattr(config, key, value)
        return config

    def test_standalone_factories_and_preflight(self):
        from layer_streaming.llama31 import Llama31DecodeExecutor
        from layer_streaming.qwen3 import Qwen3DecodeExecutor

        for family, cls in (("llama", Llama31DecodeExecutor), ("qwen3", Qwen3DecodeExecutor)):
            with self.subTest(family=family):
                args, config = self.options(), self.config(family)
                decision, policy = compare_reference._candidate_decision(args, config, "cuda:0")
                self.assertIs(decision.factory(), cls)
                plan = decision.spec.adapter().build_execution_plan(config, policy)
                self.assertEqual(plan.geometry.hidden_size, config.hidden_size)
                with patch.object(compare_reference, "MemoryPlanner") as planner:
                    kv, dtype = compare_reference._candidate_preflight(
                        args, plan, policy, None, "cuda:0", 15, 18,
                    )
                    self.assertIs(dtype, torch.bfloat16)
                    options = planner.call_args.kwargs
                    self.assertIs(options["kv_policy"], kv)
                    self.assertEqual(options["max_context"], 18)
                    self.assertEqual(options["embedding_staging_rows"], 18)
                    self.assertEqual(options["max_prefill_tokens"], 15)
                    self.assertTrue(options["return_full_logits"])
                    self.assertGreater(args.dense_decode_bytes, 0)
                    self.assertGreaterEqual(options["temporary_workspace_bytes"], args.dense_decode_bytes)
                    planner.return_value.preflight.assert_called_once_with(device="cuda:0")
                    planner.return_value.preflight.side_effect = RuntimeError("RLIMIT_MEMLOCK")
                    with self.assertRaisesRegex(RuntimeError, "RLIMIT_MEMLOCK"):
                        compare_reference._candidate_preflight(
                            args, plan, policy, None, "cuda:0", 15, 18,
                        )

    def test_attention_evidence_requires_completion(self):
        cache = Mock()
        actual = dict(total_calls=3, pending_calls=0, failed_calls=0, unresolved_error_calls=0,
                      executions=[dict(status="completed", count=3)])
        profile = dict(actual_attention_execution_summary=actual,
                       provider_routing_summary=dict(total_calls=3), provider_decision={"selected": "x"})
        cache.profile_stats.return_value = profile
        with patch.object(torch.cuda, "synchronize") as sync:
            found = compare_reference._completed_attention(cache, "cuda:0", 3)
            sync.assert_called_once_with("cuda:0")
            cache.runtime.confirm_attention_execution.assert_called_once()
            self.assertEqual(found, profile)
            with self.assertRaises(RuntimeError):
                compare_reference._completed_attention(cache, "cuda:0", 4)
            for field in ("pending_calls", "failed_calls", "unresolved_error_calls"):
                with patch.dict(actual, {field: 1}), self.assertRaises(RuntimeError):
                    compare_reference._completed_attention(cache, "cuda:0", 3)
            actual["executions"][0]["status"] = "submitted"
            with self.assertRaises(RuntimeError):
                compare_reference._completed_attention(cache, "cuda:0", 3)

    def test_no_qwen3_hf_comparison_permit(self):
        config = self.config()
        with patch.object(compare_reference.AutoModelForCausalLM, "from_pretrained") as hf:
            for layout in ("single", "balanced"):
                with self.assertRaisesRegex(ValueError, "reference_compare"):
                    compare_reference.reference_outputs(
                        "unused", config, "cpu", None, [], None, device_map=layout,
                    )
            with patch.object(compare_reference, "parse_args", return_value=self.options()), \
                    patch.object(compare_reference, "resolve_model",
                                 return_value=compare_reference.resolve_model(config)), \
                    patch.object(torch.cuda, "is_available") as probe:
                with self.assertRaisesRegex(ValueError, "reference_compare"):
                    compare_reference.main()
                probe.assert_not_called()
            hf.assert_not_called()

    def test_unsupported_candidates_fail_before_weights(self):
        for cfg, extra in (
            (self.config(torch_dtype=torch.float16), ()),
            (self.config(quantization_config={"quant_method": "awq"}), ()),
            (self.config(), ("--diagnostic-reinject-all-attention",)),
            (SimpleNamespace(model_type="qwen3_moe"), ()),
        ):
            with self.subTest(model=cfg.model_type, extra=extra), \
                    patch.object(compare_reference, "MultiDtypeWeightStore") as store:
                with self.assertRaises(ValueError):
                    compare_reference.streaming_outputs(self.options(*extra), cfg, "cuda:0", None, [])
                store.assert_not_called()

    def test_mapping_cannot_hide_packed_checkpoint(self):
        cfg = self.config().to_dict()
        cfg["quantization_config"] = {"quant_method": "gptq"}
        with self.assertRaisesRegex(ValueError, "requires dense BF16"):
            compare_reference._candidate_decision(self.options(), cfg, "cuda:0")

    def test_llama_local_hf_round_trip(self):
        from transformers import LlamaForCausalLM

        cfg = self.config("llama")
        with TemporaryDirectory() as root:
            model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
            model.save_pretrained(root, safe_serialization=True)
            policy = compare_reference.ExecutionPolicy.from_config(cfg)
            loaded = compare_reference.explicit_reference_model(root, cfg, policy)
            self.assertIsInstance(loaded, LlamaForCausalLM)
            self.assertTrue(torch.equal(model.model.embed_tokens.weight, loaded.model.embed_tokens.weight))
            self.assertEqual(loaded.model.rotary_emb.inv_freq.dtype, torch.float32)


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
