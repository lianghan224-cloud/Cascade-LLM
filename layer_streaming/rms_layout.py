"""Reproduce a single-CTA FP32 square-mean order in the SM89 fusion kernels.

This models a contiguous intermediate produced by torch 2.4.1 cu121,
ATen/native/cuda/Reduce.cuh (ReduceConfig and input_vectorized_thread_reduce_impl)
and SharedReduceOps.h (MeanOps). The input to the mean is fresh float storage,
even when the BF16 source was gathered. No per-request payload is allocated.
"""
from dataclasses import asdict, dataclass

# Pinned FP32 reduction ABI, independent of model dimensions.
_VECTOR = 4
_VECTOR_THRESHOLD = 128
_REDUCE_THREADS = 512
_WARP = 32
_MIN_VALUES = 16
_MAX_VALUES = 256
_F32_MANTISSA = 24


def _power_floor(n):
    return 1 << (n.bit_length()-1)


def _exact(n):
    return n % (1 << max(0, n.bit_length()-_F32_MANTISSA)) == 0


def _ceil(n, d):
    return (n+d-1)//d


@dataclass(frozen=True)
class Order:
    rows: int
    cols: int
    packs: int
    sx: int
    sy: int
    reduce_y: bool
    active: int
    reason: str

    def __post_init__(self):
        if (any(type(n) is not int for n in (self.rows, self.cols, self.packs, self.sx, self.sy, self.active))
                or type(self.reduce_y) is not bool or type(self.reason) is not str):
            raise ValueError("invalid RMS plan types")

    @property
    def eligible(self):
        return self.reason == "compatible"

    def fields(self):
        return dict(asdict(self), eligible=self.eligible)

    def arguments(self, rows, cols):
        if not self.eligible or self != layout(rows, cols):
            raise ValueError("wrong RMS shape for the measured reduction")
        return self.packs, self.sx, self.active

    def matches(self, other, here, there):
        # Y then X first pair distant halves, stopping at one warp. A final
        # warp instead pairs adjacent elements first. The split into X/Y is
        # immaterial if both the total and final group match. A partial last
        # FP32 vector goes to lane zero's accumulator in each of up to three
        # participating lanes. Account for the *FP32* origin of both rows.
        return (self.eligible and other.eligible and self.cols == other.cols
                and self.packs == other.packs and self.active == other.active
                and min(self.sx, _WARP) == min(other.sx, _WARP)
                and (here-there)*self.cols % self.packs == 0)


def layout(rows, cols):
    if any(type(n) is not int or n < 1 or n >= 2**31 for n in (rows, cols)):
        raise ValueError("invalid RMS dimensions")
    packs = _VECTOR if cols > _VECTOR_THRESHOLD else 1
    bound = min(_power_floor(cols//packs), _REDUCE_THREADS)
    sy = min(_power_floor(rows), _REDUCE_THREADS//min(bound, _WARP))
    sx = min(bound, _REDUCE_THREADS//sy)
    via_y = _ceil(cols, sx) >= min(_MIN_VALUES*sy, _MAX_VALUES)
    active = sx*sy if via_y else sx
    elements = rows*cols
    reason = "compatible"
    if (elements-1)*4 >= 2**31:
        reason = "iterator_split"
    elif not all(_exact(q) for q in (rows, cols, elements)):
        reason = "inexact_factor"
    elif _ceil(cols, active) >= _MAX_VALUES:
        reason = "global_reduction"
    return Order(rows, cols, packs, sx, sy, via_y, active, reason)


def owner_intervals(lengths, starts, prompts):
    """Original physical and logical origins, including finished owners."""
    cursor = 0
    for q, start, prompt in zip(lengths, starts, prompts, strict=True):
        yield cursor, q, start, prompt
        cursor += q


def interior_intervals(lengths, starts, prompts):
    """Restrict a validated Prefill ticket to owners with a live interior.

    A finishing owner contributes exactly its last row to the delivery set.
    Keep its *original* width and row origin if any other row participates.
    """
    for offset, q, start, prompt in owner_intervals(lengths, starts, prompts):
        if q - int(start + q == prompt) > 0:
            yield offset, q, start, prompt


def _mismatch(full, intervals, decode=False):
    for offset, q, start, prompt in intervals:
        if not full.matches(layout(q, full.cols), offset, 0):
            return "owner_order"
        if not decode and not full.matches(layout(prompt, full.cols), offset, start):
            return "prompt_order"
    return None


def interior_order(lengths, starts, prompts, cols):
    """The packed result and every contributing original shape must agree."""
    full = layout(sum(lengths), cols)
    if not full.eligible:
        return None
    if any(prompt > full.rows for _, _, _, prompt in interior_intervals(lengths, starts, prompts)):
        return None
    if _mismatch(full, interior_intervals(lengths, starts, prompts)):
        return None
    return full


def plan(phase, cols, lengths, starts, prompts, valid_rows, *, head_rows=None):
    """Check each possible comparison before reading any operand or output.

    All partitions refer to the same packed rows in scheduler order.
    Matching the affine origin of a partition checks all its rows. The
    compact-role endpoint check also runs in a full-row diagnostic.
    """
    from dataclasses import replace
    if (phase not in ("prefill", "decode") or type(cols) is not int or cols <= 0
            or any(type(a) is not tuple or any(type(n) is not int for n in a)
                   for a in (lengths, starts, prompts, valid_rows))
            or not lengths or len(lengths) != len(starts) or len(starts) != len(prompts)):
        raise ValueError("invalid RMS owner binding")
    total = sum(lengths)
    ends = []
    cursor = 0
    decode = phase == "decode"
    for q, start, prompt in zip(lengths, starts, prompts, strict=True):
        if (q <= 0 or start < 0 or prompt < 1 or (decode and (q != 1 or start < prompt))
                or (not decode and start+q > prompt)):
            raise ValueError("invalid RMS owner range")
        cursor += q
        if decode or start + q == prompt:
            ends.append(cursor-1)
    if tuple(ends) != valid_rows:
        raise ValueError("inconsistent RMS endpoints")
    if head_rows is not None and (
            type(head_rows) is not tuple or not head_rows or any(type(q) is not int for q in head_rows)
            or (head_rows != valid_rows and (len(head_rows) != total
                or any(i != row for i, row in enumerate(head_rows))))):
        raise ValueError("wrong RMS output selection")

    full = layout(total, cols)
    actual = layout(len(head_rows), cols) if head_rows is not None else full
    if not actual.eligible:
        return actual
    if not full.eligible:
        return replace(actual, reason=full.reason)
    reason = _mismatch(full, owner_intervals(lengths, starts, prompts), decode)
    if reason is not None:
        return replace(actual, reason=reason)
    if head_rows is not None and valid_rows:
        compact = layout(len(valid_rows), cols)
        single = layout(1, cols)
        for i, end in enumerate(valid_rows):
            if not full.matches(compact, end, i) or not full.matches(single, end, 0):
                return replace(actual, reason="endpoint_order")
    return actual


# One physical CTA uses the existing shared array. The first pairing in a
# 512-lane logical reduction is entirely local to each of 256 threads.
REDUCE = r'''
// Dense BF16 inputs. The reduction order belongs to the float-square intermediate.
// src is the BF16 row. packed_row belongs to the FP32 mean call.
__device__ __forceinline__ float term(B input) {
    float a=f(input);
    return __fmul_rn(a,a);
}
__device__ __forceinline__ float lane_sum(
        const B* src,int cols,int packed_row,int packs,int sx,int active,int tid) {
    float a=0.f,b=0.f,c=0.f,d=0.f;
    if (packs==4) {
        // For a contiguous FP32 temporary, row zero begins on a vector boundary.
        const int skew=int((I(packed_row)*cols)&3);
        const int boundary=(4-skew)&3;
        if(skew && tid>=skew && tid<4) a=term(src[tid-skew]);
        const int end=cols-((cols-boundary)&3);
        for(I i=boundary+4*tid;i<end;i+=4*active){
            a=__fadd_rn(a,term(src[i+0])); b=__fadd_rn(b,term(src[i+1]));
            c=__fadd_rn(c,term(src[i+2])); d=__fadd_rn(d,term(src[i+3]));
        }
        if(tid<sx && end+tid<cols) a=__fadd_rn(a,term(src[end+tid]));
    } else {
        for(I i=tid;i<cols;i+=4*active) {
            a=__fadd_rn(a,term(src[i]));
            if(i+active<cols)b=__fadd_rn(b,term(src[i+active]));
            if(i+2*active<cols)c=__fadd_rn(c,term(src[i+2*active]));
            if(i+3*active<cols)d=__fadd_rn(d,term(src[i+3*active]));
        }
    }
    return __fadd_rn(__fadd_rn(__fadd_rn(a,b),c),d);
}
__device__ __forceinline__ float replay_mean(
        const B* src,int cols,int packed_row,int packs,int sx,int active,float* sm){
    int t=threadIdx.x;
    if(t<active){
        float a=lane_sum(src,cols,packed_row,packs,sx,active,t);
        if(active>blockDim.x) {
            float b=lane_sum(src,cols,packed_row,packs,sx,active,t+blockDim.x);
            a=__fadd_rn(a,b);
        }
        sm[t]=a;
    }
    __syncthreads();
    int stop=sx<32?sx:32;
    int top=active>blockDim.x ? blockDim.x : active;
    for(int step=top>>1;step>=stop;step>>=1){
        if(t<step)sm[t]=__fadd_rn(sm[t],sm[t+step]);
        __syncthreads();
    }
    for(int step=1; step<stop;step<<=1) {
        if(t<stop && (t&(2*step-1))==0)sm[t]=__fadd_rn(sm[t],sm[t+step]);
        __syncthreads();
    }
    float factor=__fdiv_rn(1.f,float(cols));
    return __fmul_rn(sm[0],factor);
}
'''
