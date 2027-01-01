"""Explicit multi-owner Decode Down projection with a fixed FP32 warp reduction.

One warp consumes four live rows for a single output column. Terms are
partitioned into contiguous groups of ceil(K/32) across the warp, then
merged in the order 16, 8, 4, 2, 1. No assumption about GEMV arithmetic.
"""
import ctypes as ct
from hashlib import sha256
from threading import RLock

import torch

from .dense_compute import _check_tiles, _tile_receipt
from .providers.generic_cuda.nvrtc import CUDAKernelModule, context_identity

SOURCE = r"""
using BF = unsigned short;
using Index = long long;
__device__ float read_bf16(BF value) {
    return __uint_as_float(((unsigned)value) << 16);
}
extern "C" __global__ void decode_down_warp(
    const BF *x, const BF *weight, BF *out, Index m, Index n, Index k) {
    Index column = Index(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (column >= n) return;
    Index first_row = Index(blockIdx.y) * 4;
    int lane = threadIdx.x & 31;
    Index span = (k + 31) / 32;
    Index begin = lane * span;
    float dot[4] = {};
    for (Index i = begin; i < k && i < begin + span; ++i) {
        float w = read_bf16(weight[column*k+i]);
        for (int r = 0; r < 4; ++r) {
            if (first_row+r < m)
                dot[r] = __fmaf_rn(read_bf16(x[(first_row+r)*k+i]), w, dot[r]);
        }
    }
    for (int r = 0; r < 4; ++r) {
        if (first_row+r >= m) break;
        for (int hop = 16; hop; hop /= 2)
            dot[r] = __fadd_rn(dot[r], __shfl_down_sync(0xffffffff, dot[r], hop));
        if (!lane) {
            BF word;
            asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(word) : "f"(dot[r]));
            out[(first_row+r)*n+column] = word;
        }
    }
}
"""
SOURCE_SHA256 = sha256(SOURCE.encode("ascii")).hexdigest()


def validate_geometry(geometry, widths):
    """The packed kernel issues four rows per grid.y coordinate, including the tail."""
    n, k = geometry.hidden_size, geometry.intermediate_size
    if (any(type(v) is not int or not 0 < v < 2**31 for v in (n, k))
            or type(widths) is not range or widths.start != 1 or widths.step != 1
            or not 1 < widths.stop <= 4 * 65535 + 1):
        raise ValueError("invalid Decode Down warp geometry or widths")


class DownWarp:
    """Own one checked module, no tensor references and no scratch space."""

    def __init__(self, device, geometry, widths):
        n, k = geometry.hidden_size, geometry.intermediate_size
        validate_geometry(geometry, widths)
        if device.type != "cuda" or device.index is None:
            raise ValueError("invalid Decode Down warp device")
        self.device, self._m, self._n, self._k = device, widths[1:], n, k
        self._lock = RLock()
        with torch.cuda.device(device):
            if torch.cuda.get_device_capability(device) != (8, 9):
                raise RuntimeError("Decode Down warp requires sm89")
            self._kernel = CUDAKernelModule(SOURCE, "sm89", ("decode_down_warp",),
                                            context_identity(device.index))

    def project(self, x, matrix):
        _check_tiles(x, matrix)
        m, n, k = x.size(1), self._n, self._k
        if (x.device != self.device or m not in self._m or tuple(matrix.shape) != (n, k)
                or x.stride() != (m*k, k, 1) or matrix.stride() != (k, 1)
                or any(t.requires_grad or t.is_neg() or t.layout != torch.strided for t in (x, matrix))):
            raise ValueError("invalid packed BF16 operands for Decode Down warp")
        grid, block = ((n+7)//8, (m+3)//4, 1), (256, 1, 1)
        with self._lock, torch.cuda.device(self.device):
            if self._kernel is None:
                raise RuntimeError("Decode Down warp is closed")
            y = x.new_empty((1, m, n))
            args = [(ct.c_void_p, t.data_ptr()) for t in (x, matrix, y)]
            args.extend((ct.c_int64, size) for size in (m, n, k))
            stream = torch.cuda.current_stream(self.device)
            self._kernel.launch("decode_down_warp", grid, block, stream.cuda_stream, args)
            receipt = _tile_receipt("down_warp", x, matrix, y)
            receipt["down_warp"].update(
                weight_offset=matrix.storage_offset(), grid=list(grid), block=list(block),
                workspace_bytes=0, lanes=32, group_width=(k+31)//32, rows_per_warp=4,
                source_sha256=SOURCE_SHA256, kernel="decode_down_warp",
                accumulator="fp32", rounding="rn_bf16")
            return y, receipt

    def close(self):
        with self._lock, torch.cuda.device(self.device):
            if self._kernel is not None:
                self._kernel.close()
                self._kernel = None
