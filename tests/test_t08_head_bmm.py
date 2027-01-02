"""Offline admission and tile geometry for non-cooperative Decode logits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from layer_streaming.input_bmm import HeadBMM, InputBMM
from layer_streaming.mixed_vocab import project_by_request
from layer_streaming.pipeline_rank import plan_pipeline_rank
from tests.test_t08_rank_budget import geometry, options


def local(vocab=65, stream=True, *, slot=32, chunk=8):
    return SimpleNamespace(geometry=SimpleNamespace(hidden_size=96, vocab_size=vocab),
                           vocab=SimpleNamespace(stream_lm_head=stream, chunk_rows=chunk),
                           slot_bytes=2 * 96 * slot)


class DecodeHeadPolicy(TestCase):
    def test_static_admission_without_cuda(self):
        with TemporaryDirectory() as d, patch.object(torch.cuda, "is_available", side_effect=AssertionError), \
                patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
            cfg = geometry("qwen8")
            (Path(d) / "config.json").write_text(json.dumps(cfg))

            def stage(**kwargs):
                opts = dict(options(), fusions=())
                return plan_pipeline_rank(Path(d), (("cuda:0", cfg["num_hidden_layers"]),),
                                          0, **dict(opts, **kwargs))

            baseline, active = stage(), stage(decode_head_bmm=True)
            self.assertIs(baseline.decode_head_bmm, False)
            self.assertIs(active.decode_head_bmm, True)
            self.assertEqual(active.budget, baseline.budget)
            for bad in (0, 1, "false", None):
                with self.assertRaises(ValueError):
                    stage(decode_head_bmm=bad)
            for bad in (dict(fusions=("final_head",)), dict(sm="sm80"), dict(device="cpu"),
                        dict(requestwise_linear=True, dense_compute_mode=None)):
                with self.assertRaises(ValueError):
                    stage(decode_head_bmm=True, **bad)

    def test_preflight_widths_are_exact_and_bounded(self):
        with patch.object(HeadBMM, "_setup") as setup:
            for plan, tiles in ((local(65), (32, 1)), (local(64), (32,)),
                                (local(31), (31,)), (local(997), (32, 5)),
                                (local(3073, stream=False), (3073,))):
                HeadBMM(torch.device("cuda:0"), plan, range(1, 6))
                setup.assert_called_with(torch.device("cuda:0"), plan.geometry, (), range(1, 6),
                                         single_widths=tiles)
            for bad in (local(0), local(chunk=0), local(slot=7)):
                with self.assertRaises(ValueError):
                    HeadBMM(torch.device("cuda:0"), bad, range(1, 3))

    def test_rejects_before_submit(self):
        with self.assertRaises(ValueError):
            HeadBMM(torch.device("cpu"), local(), range(1, 5))
        with patch.object(HeadBMM, "_setup"):
            head = HeadBMM(torch.device("cuda:0"), local(), range(1, 5))
        x, w = torch.zeros(3, 96), torch.zeros(32, 96)
        with patch.object(InputBMM, "project", side_effect=AssertionError):
            for start, n in ((True, 32), (-32, 32), (1, 32), (64, 32), (0, 1), (96, 1)):
                with self.assertRaises(ValueError):
                    head.project(x, w[:n], storage="streamed", start=start)
            with self.assertRaises(ValueError):
                head.project(x[:1], w, storage="streamed", start=0)
            with self.assertRaises(ValueError):
                head.project(x, w, storage="resident", start=0)
            with self.assertRaises(ValueError):
                project_by_request(x[None], w, ((1, 1),)*3, "streamed", 0, 32, None,
                                   packed_rows=True, head_bmm=head)

    def test_tail_layout_and_operation_are_single_logical_head(self):
        with patch.object(HeadBMM, "_setup"):
            head = HeadBMM(torch.device("cuda:0"), local(), range(1, 5))
        x, w = torch.zeros(3, 96), torch.zeros(1, 96)
        result = (torch.ones(1, 3, 1), {"implementation": "input_bmm", "input_bmm": {"member_widths": [1]}})
        with patch.object(InputBMM, "project", return_value=result) as submit:
            y, detail = head.project(x, w, storage="streamed", start=64)
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(submit.call_args.args[0], 1)
        self.assertEqual(tuple(submit.call_args.args[1].shape), (1, 3, 96))
        self.assertEqual(tuple(y.shape), (3, 1))
        self.assertEqual(detail, {"implementation": "head_bmm", "head_bmm": {"member_widths": [1]}})
