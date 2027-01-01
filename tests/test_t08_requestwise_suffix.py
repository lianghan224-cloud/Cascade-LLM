"""Offline requestwise suffix contracts. Do not open a CUDA context."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import native_varlen_research as native
from layer_streaming.attention.paged import reference as ref
from layer_streaming.attention_target import AttentionTarget
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.pipeline_rank import plan_pipeline_rank
from tests.test_bucketed_kv import grouped
from tests.test_native_varlen_research import request
from tests.test_t08_rank_budget import options, geometry


def requestwise(**kwargs):
    return grouped(**dict(dict(attention_mode="requestwise", requestwise_suffix_flash=True), **kwargs))


class RequestwiseSuffix(TestCase):
    def test_policy_and_unchanged_reservations(self):
        with patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            baseline = requestwise(requestwise_suffix_flash=False)
            active = requestwise()
            self.assertEqual(active.execution, replace(baseline.execution, requestwise_suffix_flash=True))
            self.assertNotIn("requestwise_suffix_flash", baseline.execution.report())
            self.assertEqual(active.execution.report(), dict(baseline.execution.report(), requestwise_suffix_flash=True))
            self.assertEqual(active.execution.operator_shape("prefill", 3), (1, 3))
            for invalid in (dict(attention_mode="bucketed_sdpa"), dict(provider=native.NAME),
                            dict(geometry=(4, 2, 60)), dict(geometry=(65536, 1, 64)),
                            dict(nested_decode=True), dict(lower_right_prefill=True),
                            dict(max_prefill_batch_tokens=None),
                            dict(requestwise_suffix_flash=1), dict(requestwise_suffix_flash=None)):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    requestwise(**invalid)
            with self.assertRaises(ValueError):
                replace(active, target=AttentionTarget("sm86"))
            for invalid in (dict(requestwise_decode=False), dict(compact_output=False),
                            dict(requestwise_suffix_flash="on"), dict(requestwise_suffix_flash=0)):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    replace(active.execution, **invalid)

    def test_cpu_and_changed_binding_refused(self):
        active = requestwise()
        registry = active.registry()
        with patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            with self.assertRaisesRegex(KVUnsupportedError, "requestwise suffix"):
                ref.GatherSDPAPrefillBackend().prepare_budgeted_dense(
                    request((17, 18)), active.execution.prefill_required_bytes,
                    phase="prefill", execution=active.execution)
        object.__setattr__(active.execution, "requestwise_suffix_flash", False)
        with self.assertRaises(KVUnsupportedError):
            active.verify_registry(registry, active.provider, "gather_sdpa_prefill")

    def test_only_contiguous_right_aligned_suffix(self):
        for start, length, expected in ((0, 1, False), (0, 37, False), (19, 1, False),
                                        (37, 2, True), (43, 31, True)):
            end = start+length
            row = ref._GatherSDPARow(0, length, tuple(range(start, end)), end, (),
                                     start == 0 and length > 1, expected, expected)
            self.assertIs(ref._requestwise_suffix(row, "prefill"), expected)
            if not expected:
                continue
            for bad in (dict(left=1), dict(right=2), dict(kv_pad=1), dict(sdpa_mask=False),
                        dict(positions=(start-1, *row.positions[1:])), dict(implicit_causal=True)):
                with self.subTest(bad=bad), self.assertRaises(KVUnsupportedError):
                    ref._requestwise_suffix(replace(row, **bad), "prefill")
            with self.assertRaises(KVUnsupportedError):
                ref._requestwise_suffix(row, "decode")

    def test_pipeline_scope(self):
        with TemporaryDirectory() as folder, patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            cfg = geometry("qwen8")
            (Path(folder)/"config.json").write_text(json.dumps(cfg))
            opts = dict(options(), fusions=(), attention_mode="requestwise", sm="sm89")
            def stage(**kwargs):
                return plan_pipeline_rank(Path(folder), (("cuda:0", cfg["num_hidden_layers"]),),
                                          0, **dict(opts, **kwargs))
            old = stage()
            self.assertIs(old.capability.execution.requestwise_suffix_flash, False)
            current = stage(requestwise_suffix_flash=True)
            self.assertIs(current.capability.execution.requestwise_suffix_flash, True)
            self.assertEqual(current.budget, old.budget)
            for invalid in (dict(attention_mode="bucketed_sdpa"), dict(device="cpu"),
                            dict(requestwise_linear=True, dense_compute_mode=None), dict(sm="sm86")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    stage(requestwise_suffix_flash=True, **invalid)
