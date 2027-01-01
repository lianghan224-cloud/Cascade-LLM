"""No CUDA queries. A separate descriptor is valid for Decode O only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.dense_compute import output_projection, use_output_bmm
from layer_streaming.input_bmm import InputBMM, OutputBMM
from layer_streaming.pipeline_rank import plan_pipeline_rank
from tests.test_t08_rank_budget import geometry, options


class OutputLtPolicy(TestCase):
    def test_non_square_and_separate_width(self):
        g = SimpleNamespace(hidden_size=384, num_attention_heads=8, head_dim=64)
        device = torch.device("cuda:0")
        widths = range(1, 6)
        with patch.object(OutputBMM, "_setup") as setup:
            handle = OutputBMM(device, g, widths)
            setup.assert_called_once_with(device, g, (), widths, single_widths=(384,), input_size=512)
        a, w = torch.zeros(1, 3, 512), torch.zeros(384, 512)
        y = torch.zeros(1, 3, 384)
        with patch.object(InputBMM, "project", return_value=(y, {"input_bmm": {"member_widths": [384]}})) as call:
            result, detail = handle.project(a, w)
            call.assert_called_once_with(384, a, w)
        self.assertIs(result, y)
        self.assertEqual(detail, dict(implementation="output_lt", output_lt=dict(member_widths=[384])))
        with self.assertRaises(ValueError):
            OutputBMM(torch.device("cpu"), g, widths)
        for bad in (0, False, 2**30, -4):
            with self.assertRaises(ValueError):
                OutputBMM(device, SimpleNamespace(hidden_size=384, num_attention_heads=8, head_dim=bad), widths)

    def test_no_transfer_or_silent_fallback(self):
        meta = SimpleNamespace(phase="decode", width=3, query_lengths=(1, 1, 1))
        spec = SimpleNamespace(decode_output_bmm=True)
        handle = object.__new__(OutputBMM)
        binding = SimpleNamespace(spec=spec, output_lt=handle)
        ex = SimpleNamespace(_pipeline_binding=binding, dense_compute_mode="packed_live_rows",
                             kv_cache=SimpleNamespace(work_item_meta=meta))
        self.assertIsNone(output_projection(ex, "o_proj"))
        spec.decode_o_lt = True
        self.assertIs(output_projection(ex, "o_proj"), handle)
        for op in ("down_proj", "lm_head", "q_proj"):
            self.assertIsNone(output_projection(ex, op))
        self.assertTrue(use_output_bmm(ex, "down_proj"))
        for bad in (None, object.__new__(InputBMM)):
            binding.output_lt = bad
            with self.assertRaises(ValueError):
                output_projection(ex, "o_proj")
        binding.output_lt = handle
        spec.decode_output_bmm = False
        with self.assertRaises(ValueError):
            output_projection(ex, "o_proj")
        spec.decode_output_bmm = True
        meta.width, meta.query_lengths = 1, (1,)
        self.assertIsNone(output_projection(ex, "o_proj"))
        meta.phase, meta.width = "prefill", 3
        self.assertIsNone(output_projection(ex, "o_proj"))

    def test_constructor_default_and_scope(self):
        with TemporaryDirectory() as d, patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            cfg = geometry("qwen8")
            (Path(d)/"config.json").write_text(json.dumps(cfg))

            def plan(**kwargs):
                opts = dict(options(), decode_output_bmm=True, fusions=())
                return plan_pipeline_rank(Path(d), (("cuda:0", cfg["num_hidden_layers"]),),
                                          0, **dict(opts, **kwargs))

            for mode in ("bucketed_sdpa", "requestwise"):
                base = plan(attention_mode=mode)
                self.assertIs(base.decode_o_lt, False)
                active = plan(decode_o_lt=True, attention_mode=mode)
                self.assertTrue(active.decode_o_lt)
                self.assertEqual(base.budget, active.budget)
            for val in (0, "False", 1, None):
                with self.assertRaises(ValueError):
                    plan(decode_o_lt=val)
            for bad in (dict(sm="sm80"), dict(device="cpu"), dict(decode_output_bmm=False)):
                with self.assertRaises(ValueError):
                    plan(decode_o_lt=True, **bad)
