"""Offline admission only. No CUDA discovery, tensors, or qualification."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import native_varlen_research as native
from layer_streaming.attention.paged.bucketed_kv import bucketed_breakdown, bucketed_workspace
from layer_streaming.attention.paged.reference import (
    GatherSDPAPrefillBackend, LegacyGatherSDPAReferenceBackend,
)
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.pipeline_rank import plan_pipeline_rank
from tests.test_bucketed_kv import grouped
from tests.test_native_varlen_research import plan, request
from tests.test_t08_rank_budget import geometry, options


class NestedDecodeAdmission(TestCase):
    def test_explicit_rank_binding_and_default_compatibility(self):
        with TemporaryDirectory() as directory, patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError), \
                patch.object(torch.cuda, "current_device", side_effect=AssertionError):
            root = Path(directory)
            cfg = geometry("qwen8")
            (root / "config.json").write_text(json.dumps(cfg))
            layout = (("cuda:0", cfg["num_hidden_layers"]),)

            def stage(**kw):
                return plan_pipeline_rank(root, layout, 0, **dict(options(), **kw))

            old = stage()
            candidate = stage(nested_decode=True)
            prior = old.capability.execution
            enabled = candidate.capability.execution
            self.assertIs(prior.nested_decode, False)
            self.assertNotIn("nested_decode", prior.report())
            self.assertEqual(prior.report(), stage(nested_decode=False).capability.execution.report())
            self.assertIs(enabled.nested_decode, True)
            self.assertIs(enabled.report()["nested_decode"], True)
            self.assertIs(enabled, candidate.backend_plan.service.capability.execution)
            self.assertTrue(candidate.backend_plan.plan_only)
            self.assertEqual(enabled.prefill_required_bytes, prior.prefill_required_bytes)
            self.assertGreater(enabled.decode_required_bytes, prior.decode_required_bytes)
            self.assertEqual(enabled.total_reserved_bytes, prior.total_reserved_bytes)
            self.assertEqual(candidate.budget, old.budget)
            for kw in (dict(nested_decode=True, device="cpu"), dict(nested_decode=1),
                       dict(nested_decode=True, attention_mode="requestwise", fusions=())):
                with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "nested Decode|nested_decode"):
                    stage(**kw)

    def test_q1_workspace_counts_gather_expansion_compaction_and_metadata(self):
        args = (3, 133, 1, 3, 32, 8, 128, 2, 16)
        prior = bucketed_breakdown(*args)
        self.assertEqual(prior["total_bytes"], 10631199)
        self.assertEqual(prior, bucketed_breakdown(*args, nested_decode=False))
        parts = bucketed_breakdown(*args, nested_decode=True)
        self.assertEqual(parts["gather_kv_bytes"], 3 * 133 * 8 * 128 * 4)
        expanded = 3 * 133 * 32 * 128 * 4
        self.assertEqual(parts["gqa_expanded_kv_bytes"], expanded)
        self.assertEqual(parts["nested_kv_bytes"], expanded)
        self.assertGreaterEqual(parts["nested_query_output_bytes"], 4 * 3 * 32 * 128 * 2)
        self.assertGreaterEqual(parts["nested_metadata_bytes"], 4 * 3 * 7 * 8 + 2 * 4 * 4)
        total = parts.pop("total_bytes")
        self.assertEqual(sum(parts.values()), total)
        self.assertEqual(bucketed_workspace(*args, nested_decode=True), total)
        kwargs = dict(geometry=(32, 8, 128), max_visible_length=133, nested_decode=True)
        for delta in (0, 1):
            live = grouped(**kwargs, workspace_bytes=total + delta)
            self.assertEqual(live.execution.decode_required_bytes, total)
            self.assertEqual(live.execution.decode_reserved_bytes, total + delta)
        with self.assertRaisesRegex(ValueError, "workspace budget"):
            grouped(**kwargs, workspace_bytes=total - 1)

    def test_no_prefill_or_unbounded_offsets(self):
        for args in ((3, 133, 2, 6, 32, 8, 128, 2, 16), (1, 1, 1, 1, 4, 2, 64, 2, 16),
                     (2, 128, 1, 2, 4, 2, 64, 4, 16), (2, 128, 1, 2, 4, 2, 264, 2, 16),
                     (2, 128, 1, 2, 4, 2, 60, 2, 16), (2, 128, 1, 2, 65536, 2, 8, 2, 16),
                     (8, 65536, 1, 8, 32, 8, 128, 2, 16)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bucketed_workspace(*args, nested_decode=True)
        for flag in (1, None, "false"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                bucketed_workspace(3, 133, 1, 3, 32, 8, 128, 2, 16, nested_decode=flag)

    def test_profile_scope_and_sealed_binding(self):
        for kw in (dict(nested_decode=1), dict(nested_decode=None), dict(nested_decode=True, provider=native.NAME),
                   dict(nested_decode=True, attention_mode="requestwise")):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                grouped(**kw)
        with self.assertRaises(ValueError):
            replace(plan(provider=native.SDPA).execution, nested_decode=True)
        p = grouped(nested_decode=True)
        registry = p.registry()
        p.verify_registry(registry, native.SDPA, native.PREFILL)
        object.__setattr__(p.execution, "nested_decode", False)
        with self.assertRaises(KVUnsupportedError):
            p.verify_registry(registry, native.SDPA, native.PREFILL)

    def test_both_cpu_entries_reject_nested_before_gather(self):
        req = request((17, 18))
        execution = grouped(nested_decode=True).execution
        legacy = LegacyGatherSDPAReferenceBackend()
        legacy._pipeline_cpu_buckets = SimpleNamespace(
            capability=SimpleNamespace(execution=execution), kv_runtime=None, verify_cpu_attention=lambda _: None)
        with patch("layer_streaming.attention.paged.bucketed_kv.bucketed_rows", side_effect=AssertionError):
            for phase in ("prefill", "decode"):
                with self.subTest(phase=phase), self.assertRaisesRegex(KVUnsupportedError, "nested Decode"):
                    GatherSDPAPrefillBackend().prepare_budgeted_dense(
                        req, execution.decode_reserved_bytes, phase=phase, execution=execution)
                with self.subTest(phase=phase), self.assertRaisesRegex(KVUnsupportedError, "nested Decode"):
                    legacy._execute(req, phase)
