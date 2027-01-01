"""Opt-in SM89 cooperative final RMS + vocabulary head, without auxiliary storage.

The caller owns position selection and the normalized rows. A streamed head
uses the first tile here, then reuses those rows for all its remaining tiles.
"""
import ctypes
import hashlib
import math
from pathlib import Path

import torch

from . import dense_fusion
from .providers.generic_cuda.nvrtc import CUDAKernelModule, NVRTCError, compile_options


HEAD_SYMBOLS = ("cascade_cooperative_rms_head_bf16",)
_THREADS = 256
# SM89 resident thread limit (48 full warps per SM). This is an upper
# bound, not an estimate of register or shared-memory occupancy. The real
# launch must additionally query the driver for this exact function.
_SM89_RESIDENT_THREADS = 48 * 32
_INCLUDE = b"--include-path={nvidia.cuda_runtime}/include"
VECTOR_SYMBOLS = ("measured_warp_head",)
HEAD_SOURCE = r'''
#include <cooperative_groups.h>
typedef unsigned short B;
typedef long long I;
__device__ __forceinline__ float f(B x) {
    return __uint_as_float(((unsigned int)x) << 16);
}
__device__ __forceinline__ B b(float x) {
    B out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

extern "C" __global__ void cascade_cooperative_rms_head_bf16(
    const B* hidden, const I* positions, const B* scale,
    B* normalized, const B* weight, B* scores,
    int tokens, int selected, int cols, int vocab, float epsilon)
{
    __shared__ float sm[256];
    const int t = threadIdx.x;
    // The entire CTA cooperates on a live row. Grid-stride iteration also
    // covers M larger than the number of simultaneously resident blocks.
    for (I row = blockIdx.x; row < selected; row += gridDim.x) {
        I source = positions ? positions[row] : row;
        if (source < 0 || source >= tokens) asm volatile("trap;");
        const B* x = hidden + source * cols;
        float sum = 0.f;
        for (I i = t; i < cols; i += 256) {
            float a = f(x[i]);
            sum = __fadd_rn(sum, __fmul_rn(a, a));
        }
        sm[t] = sum;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (t < stride) sm[t] = __fadd_rn(sm[t], sm[t+stride]);
            __syncthreads();
        }
        float inv = rsqrtf(__fadd_rn(__fdiv_rn(sm[0], (float)cols), epsilon));
        for (I i = t; i < cols; i += 256) {
            // Round before learned scaling, matching the model's BF16 RMS.
            B unit = b(__fmul_rn(f(x[i]), inv));
            normalized[row * cols + i] = b(__fmul_rn(f(scale[i]), f(unit)));
        }
        __syncthreads();
    }
    // All participating threads, including CTAs with no selected row, arrive.
    cooperative_groups::this_grid().sync();

    const int lane = t & 31;
    const int warp = t >> 5;
    // Eight vocabulary entries per CTA. Share each weight across up to four
    // active rows in registers. Remaining rows reuse the published RMS result.
    for (I word = (I)blockIdx.x * 8 + warp; word < vocab; word += (I)gridDim.x * 8) {
        const B* w = weight + word * cols;
        for (I base = 0; base < selected; base += 4) {
            float sum[4] = {0.f, 0.f, 0.f, 0.f};
            for (I i = lane; i < cols; i += 32) {
                float a = f(w[i]);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (base+r < selected)
                        sum[r] = __fmaf_rn(a, f(normalized[(base+r)*cols+i]), sum[r]);
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (base+r < selected) {
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1)
                        sum[r] = __fadd_rn(sum[r], __shfl_down_sync(0xffffffffu, sum[r], d));
                    if (lane == 0) scores[(base+r) * vocab + word] = b(sum[r]);
                }
            }
        }
    }
}
'''

_SUBGROUP_DOT = r'''
    // Divide a warp over live owners. Each subgroup reads
    // its own input but shares a vocabulary row with its sibling groups.

    const int local = lane & (width - 1);
    const I length = ((I)cols + width - 1)/width;
    const I start = k_stride == 1 ? local*length : local;
    for(I word=(I)blockIdx.x*8 + warp; word<vocab; word+=(I)gridDim.x*8) {
        for(I first=0; first<selected; first+=32/width) {
            I row=first+lane/width;
            float dot=0;
            if(row<selected) {
                if(k_tile) {
                    for(I base=0; base<cols; base+=k_tile) {
                        float partial=0;
                        for(I k=base+local; k<cols && k<base+k_tile; k+=k_stride)
                            partial=__fmaf_rn(f(weight[word*cols+k]),f(normalized[row*cols+k]),partial);
                        dot=__fadd_rn(dot,partial);
                    }
                } else {
                    I k=start;
                    for(I i=0; i<length && k<cols; ++i,k+=k_stride)
                        dot=__fmaf_rn(f(weight[word*cols+k]),f(normalized[row*cols+k]),dot);
                }
            }
            if(k_tile) {
                float total=0;
                for(int peer=0; peer<width; ++peer)
                    total=__fadd_rn(total,__shfl_sync(0xffffffffu,dot,peer,width));
                dot=total;
            } else {
                for(int hop=width/2;hop;hop>>=1)
                    dot=__fadd_rn(dot,__shfl_down_sync(0xffffffffu,dot,hop,width));
            }
            if(local==0 && row<selected)scores[row*vocab+word]=b(dot);
        }
    }
}
'''


def _vector_source():
    # The independent R6 reader hashes the original literal without importing
    # this module. Keep that unit intact and reuse its exact normalization.
    boundary = "    const int warp = t >> 5;\n"
    signature = "float epsilon)"
    if any(HEAD_SOURCE.count(field) != 1 for field in (boundary, signature, HEAD_SYMBOLS[0])):
        raise NVRTCError("ambiguous cooperative source boundary")
    prefix = HEAD_SOURCE.partition(boundary)[0] + boundary
    return (prefix.replace(HEAD_SYMBOLS[0], VECTOR_SYMBOLS[0])
            .replace(signature, "float epsilon, int width, int k_stride, int k_tile)") + _SUBGROUP_DOT)


VECTOR_SOURCE = _vector_source()

def _ordered_program(source, symbol):
    """Reuse the exact cooperative grid, positional lookup and projection."""
    from .rms_layout import REDUCE
    kernel = 'extern "C" __global__ void '
    before, mark, body = source.partition(kernel)
    start = "        float sum = 0.f;"
    end = "        for (I i = t; i < cols; i += 256) {\n            // Round before"
    if not mark or body.count(end) != 1 or body.count(symbol+"(") != 1:
        raise NVRTCError("ambiguous cooperative RMS source")
    name = "logical_" + symbol
    declaration, close, loop = body.partition(")\n{")
    if not close or loop.count(start) != 1:
        raise NVRTCError("missing cooperative RMS boundary")
    # Keep the existing final __syncthreads before reusing shared memory
    # for another actual row in the grid-stride loop.
    declaration = declaration.replace(symbol+"(", name+"(")
    unit = """        float mean = replay_mean(x, cols, int(row), packs, sx, active, sm);
        float inv = rsqrtf(__fadd_rn(mean,epsilon));
"""
    loop = loop[:loop.index(start)] + unit + loop[loop.index(end):]
    return (before + REDUCE + kernel + declaration + ", int packs, int sx, int active" + close + loop,
            (name,))


_ORDERED = _ordered_program(HEAD_SOURCE, HEAD_SYMBOLS[0])
_ORDERED_VECTOR = _ordered_program(VECTOR_SOURCE, VECTOR_SYMBOLS[0])


def _mma_program():
    from .staged_projection import STAGED_SYMBOLS, staged_source
    return _ordered_program(staged_source(HEAD_SOURCE, HEAD_SYMBOLS[0]), STAGED_SYMBOLS[0])


def _partitioned_program():
    from .staged_projection import PARTITIONED_SYMBOLS, partitioned_source
    return partitioned_source(HEAD_SOURCE, _ORDERED[0], _ORDERED[1][0]), PARTITIONED_SYMBOLS


_ORDERED_MMA = _mma_program()
_PARTITIONED = _partitioned_program()


def _program(vector, ordered=False, staged=False, partitioned=False):
    if (type(vector) is not bool or type(ordered) is not bool or type(staged) is not bool
            or type(partitioned) is not bool or partitioned and (vector or staged)
            or staged and (not ordered or vector)):
        raise ValueError("invalid cooperative kernel variant")
    if partitioned:
        return _PARTITIONED
    if staged:
        return _ORDERED_MMA
    if ordered:
        return _ORDERED_VECTOR if vector else _ORDERED
    return (VECTOR_SOURCE, VECTOR_SYMBOLS) if vector else (HEAD_SOURCE, HEAD_SYMBOLS)


def identity(*, vector=False, ordered=False, staged=False, partitioned=False):
    """Normalize the system-dependent prefix. CUDA headers are pinned by deployment."""
    source, symbols = _program(vector, ordered, staged, partitioned)
    options = (*compile_options("sm89"), _INCLUDE)
    return dict(architecture="sm89", symbols=list(symbols),
                source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                options_sha256=hashlib.sha256(b"\0".join(options)).hexdigest(),
                launch="cuLaunchCooperativeKernel", threads=_THREADS)


def _options():
    import nvidia.cuda_runtime as runtime
    includes = {p.resolve() for root in runtime.__path__ if
                ((p := Path(root) / "include") / "cooperative_groups.h").is_file()}
    if len(includes) != 1:
        raise NVRTCError("one pinned CUDA runtime cooperative_groups.h is required")
    return (b"--include-path=" + str(includes.pop()).encode(),)


def compile_only():
    """Return PTX via the same compiler configuration as the live module."""
    from .fusion_math import compile_ptx
    ptx = compile_ptx(HEAD_SOURCE, architecture="sm89", options=_options())
    if b".entry " + HEAD_SYMBOLS[0].encode() + b"(" not in ptx:
        raise NVRTCError("cooperative RMS head entry missing")
    return ptx


_SEALED = identity()
_VECTOR_SEALED = identity(vector=True)
_STAGED_SEALED = identity(ordered=True, staged=True)
_PARTITIONED_SEALED = identity(partitioned=True)
_ORDERED_SEALS = tuple(identity(vector=v, ordered=True) for v in (False, True))


def _grid(selected, vocab, processors, occupancy):
    """Bound the cooperative grid by the occupancy of this exact function."""
    if any(type(x) is not int or not 0 < x < 2**31 for x in (selected, vocab, processors, occupancy)):
        raise ValueError("invalid cooperative head width, SM count or occupancy")
    if occupancy * _THREADS > _SM89_RESIDENT_THREADS:
        raise ValueError("cooperative blocks exceed the SM89 resident thread limit")
    return min(processors * occupancy, max(selected, (vocab + 7) // 8))


class _CooperativeHead(CUDAKernelModule):
    """Retain the common compiler, original context checks and close/submit lock."""
    _MULTIPROCESSOR_COUNT = 16
    _COOPERATIVE_LAUNCH = 95

    def _configure_apis(self):
        super()._configure_apis()
        driver = self._cuda
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        out = ctypes.POINTER(integer)
        driver.cuDeviceGetAttribute.argtypes = [out, integer, integer]
        driver.cuDeviceGetAttribute.restype = integer
        driver.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [out, ptr, integer, ctypes.c_size_t]
        driver.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = integer
        driver.cuLaunchCooperativeKernel.argtypes = [ptr] + [ctypes.c_uint]*7 + [ptr, ctypes.POINTER(ptr)]
        driver.cuLaunchCooperativeKernel.restype = integer

    def _attribute(self, name):
        result = ctypes.c_int()
        self._check_cuda(self._cuda.cuDeviceGetAttribute(ctypes.byref(result), name, self._owner[1]),
                         "cooperative head device attribute " + str(name))
        return result.value

    def submit_head(self, stream, selected, vocab, arguments, *, vector=False, ordered=False,
                    staged=False, partitioned=False):
        source, symbols = _program(vector, ordered, staged, partitioned)
        if partitioned and len(arguments) != 17:
            raise ValueError("wrong partitioned cooperative ABI")
        receipt = {}

        def submit():
            self._check_owner()
            if (not self._module or self.architecture != "sm89" or self.source != source
                    or self.function_names != symbols or self._attribute(self._COOPERATIVE_LAUNCH) != 1):
                raise NVRTCError("cooperative launch unsupported or module changed")
            function = self._functions[symbols[0]]
            processors = self._attribute(self._MULTIPROCESSOR_COUNT)
            occupancy = ctypes.c_int()
            self._check_cuda(self._cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(occupancy), function, _THREADS, 0), "cooperative head occupancy")
            blocks = _grid(selected, vocab, processors, occupancy.value)
            values = [kind(value) for kind, value in arguments]
            params = (ctypes.c_void_p * len(values))(*(ctypes.addressof(x) for x in values))
            self._check_cuda(self._cuda.cuLaunchCooperativeKernel(
                function, blocks, 1, 1, _THREADS, 1, 1, 0, ctypes.c_void_p(int(stream)), params),
                "cuLaunchCooperativeKernel(" + symbols[0] + ")")

            receipt.update(stream=int(stream), blocks=blocks, processors=processors,
                           occupancy=occupancy.value, status=0)

        self._lifecycle.submit(submit)
        return receipt


def _check_inputs(hidden, positions, norm_weight, epsilon, normalized, weight):
    if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.size(0) != 1
            or not isinstance(weight, torch.Tensor) or weight.ndim != 2
            or any(not isinstance(x, torch.Tensor) or x.layout != torch.strided
                   or not x.is_contiguous() or x.dtype != torch.bfloat16 or x.requires_grad
                   or x.device != hidden.device or x.is_neg()
                   for x in (hidden, norm_weight, normalized, weight))):
        raise ValueError("cooperative head requires contiguous BF16 inference matrices")
    tokens, cols = hidden.shape[1:]
    vocab = weight.size(0)
    if (not all(0 < x < 2**31 for x in (tokens, cols, vocab))
            or weight.size(1) != cols or norm_weight.shape != (cols,)
            or type(epsilon) not in (float, int) or not 0 < epsilon < math.inf
            or not 0 < ctypes.c_float(epsilon).value < math.inf):
        raise ValueError("cooperative head geometry or normalization scale is invalid")
    if positions is not None:
        if (not isinstance(positions, torch.Tensor) or positions.ndim != 1
                or positions.device != hidden.device or positions.dtype != torch.long
                or positions.layout != torch.strided or not positions.is_contiguous()
                or positions.is_neg() or not 0 < positions.numel() <= tokens):
            raise ValueError("invalid cooperative head row selection")
        if positions.device.type == "cpu" and any(not 0 <= i < tokens for i in positions.tolist()):
            raise ValueError("cooperative head position out of range")
    selected = tokens if positions is None else positions.numel()
    if normalized.shape != (1, selected, cols):
        raise ValueError("cooperative head normalized output has wrong shape")
    begin = normalized.data_ptr()
    end = begin + normalized.numel() * normalized.element_size()
    for source in (hidden, norm_weight, positions, weight):
        if source is not None:
            a = source.data_ptr()
            if begin < a + source.numel() * source.element_size() and a < end:
                raise ValueError("cooperative head normalized output aliases an input")
    return tokens, selected, cols, vocab


def launch(hidden, positions, norm_weight, epsilon, normalized, weight, *, query=None, detail=None,
           order=None, rms_detail=None, prefill=None, selection=None):
    """Write BF16 normalized[1,M,H] and return BF16 scores[M,N] on the caller stream."""
    geometry = _check_inputs(hidden, positions, norm_weight, epsilon, normalized, weight)
    _, selected, cols, vocab = geometry
    from .rms_layout import Order
    if (order is None) != (rms_detail is None) or (order is not None and (
            type(order) is not Order or (order.rows,order.cols) != (selected,cols)
            or type(rms_detail) is not dict or rms_detail)):
        raise ValueError("unbound cooperative RMS geometry")
    ordered = order is not None and order.eligible
    order_args = order.arguments(selected, cols) if ordered else ()
    device = hidden.device
    if (not dense_fusion.enabled("final_head") or device.type != "cuda" or device.index != 0
            or torch.cuda.current_device() != device.index
            or torch.cuda.get_device_capability(device) != (8, 9) or torch.cuda.is_current_stream_capturing()
            or identity() != _SEALED):
        raise ValueError("cooperative head requires an opted-in SM89 execution stream")
    stream = torch.cuda.current_stream(device)
    scope = dense_fusion.current()
    if (query is None) != (detail is None) or detail is not None and (type(detail) is not dict or detail):
        raise ValueError("cooperative layout recording is not bound")
    if prefill is not None and (query is not None or order is None):
        raise ValueError("ambiguous cooperative projection scope")
    scores = hidden.new_empty((selected, vocab))
    width = 0
    staged = partitioned = False
    if selection is not None and prefill is None:
        raise ValueError("unbound partitioned selection")
    if query is not None:
        from .vector_layout import measure
        plan = measure(query, normalized, weight, scores, stream.cuda_stream)
        width = plan["lanes"]
    if prefill is not None:
        from .vector_layout import measure
        handle, shape = prefill
        if (shape.interior is None) != (selection is None):
            raise ValueError("missing or unexpected partitioned selection")
        if selection is not None:
            from .final_fusion import EndpointRows
            if (type(selection) is not EndpointRows or selected != geometry[0]
                    or selected != sum(shape.lengths)):
                raise ValueError("partitioned projection requires every physical row")
            selection.bind(shape, order, device)
        determination = measure(handle, normalized, weight, scores, stream.cuda_stream, scope=shape,
                                ordered=ordered)
        staged = determination["eligible"] and selection is None
        partitioned = determination["eligible"] and selection is not None
        if partitioned:
            order_args = shape.interior.arguments(selected, cols)
        rms_detail.update(stage_plan=determination)
    vector = bool(width)
    sealed = _VECTOR_SEALED if vector else _SEALED
    if ordered:
        sealed = _STAGED_SEALED if staged else _ORDERED_SEALS[int(vector)]
    if partitioned:
        sealed = _PARTITIONED_SEALED
    if identity(vector=vector, ordered=ordered, staged=staged, partitioned=partitioned) != sealed:
        raise NVRTCError("cooperative program changed")
    source, symbols = _program(vector, ordered, staged, partitioned)
    key = ("cooperative_rms_head", sealed["source_sha256"], sealed["options_sha256"])
    module = scope.modules.get(device.index, key, lambda owner: _CooperativeHead(
        source, "sm89", symbols, owner, options=_options()))
    scope.devices.add(device.index)
    if type(module) is not _CooperativeHead or stream != torch.cuda.current_stream(device):
        raise NVRTCError("cooperative head module or caller stream changed")
    tensors = (hidden, positions, norm_weight, normalized, weight, scores)
    for tensor in tensors:
        if tensor is not None:
            tensor.record_stream(stream)
    args = tuple((ctypes.c_void_p, 0 if t is None else t.data_ptr()) for t in tensors)
    args += tuple((ctypes.c_int, n) for n in geometry)
    args += ((ctypes.c_float, epsilon),)
    if vector:
        args += ((ctypes.c_int, width), (ctypes.c_int, plan["k_stride"]), (ctypes.c_int, plan["k_tile"]))
    args += tuple((ctypes.c_int, n) for n in order_args)
    if partitioned:
        take = selection.claim(stream, tensors)
        args += ((ctypes.c_void_p, take.data_ptr()), (ctypes.c_int, len(take)), (ctypes.c_int, int(not ordered)))
    actual = module.submit_head(stream.cuda_stream, selected, vocab, args, vector=vector, ordered=ordered,
                                staged=staged, partitioned=partitioned)
    if selection is not None:
        selection.finish(device, partitioned)
    if order is not None:
        rms_detail.update(rms_plan=order.fields(), rms_launch=actual, shared_bytes=1024)
    if query is not None:
        detail.update(plan, launch=actual)
    return scores
