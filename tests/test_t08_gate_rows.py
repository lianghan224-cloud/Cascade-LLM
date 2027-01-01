"""CPU checks of packed Gate row tiling. No CUDA qualification is inferred."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.dense_compute import (PACKED_LIVE_ROWS, _row_bmm, _column_bmm,
                                           gate_tiles, column_tile_count, row_tile_height)


class GateRows(unittest.TestCase):
    def test_geometry_all_live_rows(self):
        for m in range(1, 2049):
            valid = [i for i in range(16, 129) if m > 128 and m % i == 0]
            self.assertEqual(row_tile_height(m), max(valid, default=None))
        self.assertEqual([row_tile_height(m) for m in (128, 191, 192, 255, 384)],
                         [None, None, 96, 85, 128])

    def test_request_requires_explicit_packed_cuda_prefill(self):
        p = SimpleNamespace(gate_row_tiles=False)
        meta = SimpleNamespace(phase="prefill")
        ex = SimpleNamespace(_pipeline_binding=SimpleNamespace(spec=p),
                             dense_compute_mode=PACKED_LIVE_ROWS,
                             kv_cache=SimpleNamespace(work_item_meta=meta))
        x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(1, 192, 4))
        self.assertIsNone(gate_tiles(ex, "gate_up", x, 96))
        p.gate_row_tiles = True
        for op in ("gate_proj", "up_proj", "gate_up"):
            self.assertEqual(gate_tiles(ex, op, x, 96), ("row", 96))
        for op in ("qkv", "down_proj", "o_proj"):
            self.assertIsNone(gate_tiles(ex, op, x, 96))
        for target, name, value in ((ex, "dense_compute_mode", None), (meta, "phase", "decode"),
                                    (x, "dtype", torch.float16), (x, "is_cuda", False)):
            with patch.object(target, name, value):
                self.assertIsNone(gate_tiles(ex, "up_proj", x, 96))
        x.shape = (1, 191, 4)
        self.assertEqual(gate_tiles(ex, "gate_up", x, 96), ("column", 3))
        self.assertEqual(gate_tiles(ex, "gate_proj", x, 160), ("column", 5))
        self.assertIsNone(gate_tiles(ex, "up_proj", x, 128))

    def test_full_columns_and_one_output_buffer(self):
        for m in (128, 191, 192, 263):
            for n in range(16, 400):
                sizes = [b for b in range(3, n//16+1, 2) if n % b == 0]
                eligible = m > 128 and row_tile_height(m) is None
                self.assertEqual(column_tile_count(m, n), min(sizes, default=None) if eligible else None)
        for n, b in ((96, 3), (160, 5), (224, 7)):
            x = (torch.arange(191 * 8).reshape(1, 191, 8) % 7).to(torch.bfloat16)
            w = (torch.arange((n + 1) * 8).reshape(n + 1, 8) % 3).to(torch.bfloat16)[1:]
            with patch.object(torch, "bmm", wraps=torch.bmm) as op:
                y, data = _column_bmm(x, w, b)
                op.assert_called_once()
                a, z = op.call_args.args
                self.assertEqual((a.data_ptr(), z.data_ptr()), (x.data_ptr(), w.data_ptr()))
                self.assertEqual(op.call_args.kwargs["out"].data_ptr(), y.data_ptr())
            self.assertTrue(y.is_contiguous() and torch.equal(y, torch.nn.functional.linear(x, w)))
            h = n//b
            self.assertEqual(data, dict(implementation="column_bmm", column_bmm=dict(
                input_shape=[b,191,8], input_stride=[0,8,1],
                weight_shape=[b,8,h], weight_stride=[h*8,1,8],
                output_shape=[b,191,h], output_stride=[h,n,1])))
            for invalid in (0, 1, 2, b+1):
                with self.assertRaises(ValueError):
                    _column_bmm(x, w, invalid)

    def test_one_call_joined_or_separate_nonzero_offsets(self):
        for m in (192, 255, 384):
            for n in (16, 32):
                x = (torch.arange(m * 8).reshape(1, m, 8) % 7).to(torch.bfloat16)
                w = (torch.arange((n + 1) * 8).reshape(n + 1, 8) % 3).to(torch.bfloat16)[1:]
                h = row_tile_height(m)
                b = m // h
                with patch.object(torch, "bmm", wraps=torch.bmm) as op:
                    y, receipt = _row_bmm(x, w, h)
                    op.assert_called_once()
                    a, z = op.call_args.args
                    self.assertEqual((a.data_ptr(), z.data_ptr()), (x.data_ptr(), w.data_ptr()))
                self.assertTrue(torch.equal(y, torch.nn.functional.linear(x, w)))
                self.assertEqual(receipt, dict(implementation="row_bmm", row_bmm=dict(
                    input_shape=[b, h, 8], input_stride=[h*8, 8, 1],
                    weight_shape=[b, 8, n], weight_stride=[0, 1, 8],
                    output_shape=[b, h, n], output_stride=[h*n, n, 1])))
                for invalid in (1, 0, m, h + 1):
                    with self.assertRaises(ValueError):
                        _row_bmm(x, w, invalid)
