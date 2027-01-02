"""Offline resource limits, operation ownership and admission for the fixed Down reduction."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.down_warp import DownWarp, SOURCE, SOURCE_SHA256
from layer_streaming.dense_compute import output_projection
from layer_streaming.pipeline_rank import plan_pipeline_rank, plan_recorded_rank
from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
from tests.test_t08_rank_budget import geometry, options


class DownWarpPolicy(TestCase):
    def test_shape_limits_before_compilation(self):
        self.assertEqual(sha256(SOURCE.encode("ascii")).hexdigest(), SOURCE_SHA256)
        device = torch.device("cuda:0")
        with patch.object(torch.cuda, "device", side_effect=AssertionError):
            for n, k, widths in ((0, 50, range(1, 3)), (1, 2**31, range(1, 3)),
                                 (10, 20, range(1, 65535*4 + 2)), (10, 20, (1, 2))):
                with self.assertRaises(ValueError):
                    DownWarp(device, SimpleNamespace(hidden_size=n, intermediate_size=k), widths)
            with self.assertRaises(ValueError):
                DownWarp(torch.device("cpu"), SimpleNamespace(hidden_size=8, intermediate_size=17), range(1, 4))

    def test_per_owner_lengths_and_binding(self):
        meta = SimpleNamespace(phase="decode", width=2, query_lengths=(1, 1))
        spec = SimpleNamespace(decode_output_bmm=True, decode_down_warp=True)
        handle = object.__new__(DownWarp)
        binding = SimpleNamespace(spec=spec, down_warp=handle)
        ex = SimpleNamespace(_pipeline_binding=binding, dense_compute_mode="packed_live_rows",
                             kv_cache=SimpleNamespace(work_item_meta=meta))
        self.assertIs(output_projection(ex, "down_proj"), handle)
        self.assertIsNone(output_projection(ex, "o_proj"))
        for bad in (None, object()):
            binding.down_warp = bad
            with self.assertRaises(ValueError):
                output_projection(ex, "down_proj")
        binding.down_warp = handle
        for m, lengths in ((0, ()), (-1, ()), (1, (2,)), (2, (1,)), (2, (2, 0)), (2, (True, 1))):
            meta.width, meta.query_lengths = m, lengths
            with self.assertRaisesRegex(ValueError, "one Decode row"):
                output_projection(ex, "down_proj")
        meta.width, meta.query_lengths = 1, (1,)
        self.assertIsNone(output_projection(ex, "down_proj"))
        meta.phase, meta.width, meta.query_lengths = "prefill", 2, (1, 2)
        self.assertIsNone(output_projection(ex, "down_proj"))

    def test_explicit_graph_workspace_and_no_implicit_route(self):
        with TemporaryDirectory() as d, patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            cfg = geometry("qwen8")
            (Path(d)/"config.json").write_text(json.dumps(cfg))

            def stage(planner=plan_pipeline_rank, **kwargs):
                opts = dict(options(), decode_output_bmm=True, fusions=())
                return planner(Path(d), (("cuda:0", cfg["num_hidden_layers"]),),
                                          0, **dict(opts, **kwargs))

            for mode in ("requestwise", "bucketed_sdpa"):
                old = stage(attention_mode=mode)
                active = stage(attention_mode=mode, decode_down_warp=True)
                self.assertIs(old.decode_down_warp, False)
                self.assertIs(active.decode_down_warp, True)
                self.assertIs(active.decode_o_lt, False)
                recorded = stage(plan_recorded_rank, attention_mode=mode, decode_down_warp=True)
                self.assertEqual(old.budget, recorded.budget)
                self.assertIsNone(recorded.math_policy)
                self.assertIsNone(recorded.preparation)
                workspace = active.preparation.streams * WORKSPACE_PER_STREAM
                self.assertGreater(workspace, 0)
                self.assertEqual(active.budget, replace(old.budget,
                                  gpu_activation_bytes=old.budget.gpu_activation_bytes + workspace,
                                  gpu_total_bytes=old.budget.gpu_total_bytes + workspace))
            for bad in ("false", 0, None, 1):
                with self.assertRaises(ValueError):
                    stage(decode_down_warp=bad)
            for bad in (dict(decode_output_bmm=False), dict(device="cpu"), dict(sm="sm80")):
                with self.assertRaises(ValueError):
                    stage(decode_down_warp=True, **bad)
