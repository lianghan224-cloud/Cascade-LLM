"""SM89 split-half BF16 RoPE and HND append. No driver access during planning."""

from hashlib import sha256

from ..providers.generic_cuda.nvrtc import compile_options


ROPE_KV_SYMBOLS = ("rope_kv_bf16_sm89",)
ROPE_KV_ABI = "rope_kv:bf16-rne:split-half:thd-strided:hnd:i32:v1"

# Each product rounds once to BF16, exactly as in the unfused Torch expression.
# In particular a single FP32 FMA changes some BF16 results. Use the model's
# actual samples for both halves, without assuming the two columns are equal.
ROPE_KV_SOURCE = r'''
typedef unsigned short u16;

__device__ __forceinline__ float fp32(u16 b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ u16 bf16(float f) {
    u16 b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
}

__device__ __forceinline__ u16 rotate(float x, float r, u16 c, u16 s) {
    float a = fp32(bf16(__fmul_rn(x, fp32(c))));
    float b = fp32(bf16(__fmul_rn(r, fp32(s))));
    return bf16(__fadd_rn(a, b));
}

extern "C" __global__ void rope_kv_bf16_sm89(
    u16 const* q, u16 const* k, u16 const* v,
    u16 const* cosines, u16 const* sines,
    int const* pages, int const* offsets,
    u16* q_out, u16* k_pool, u16* v_pool, u16* k_mirror,
    long long q_stride, long long k_stride, long long v_stride,
    int tokens, int q_heads, int kv_heads, int page_size, int dim)
{
    int token = (int)blockIdx.x;
    int head = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    int half_dim = dim / 2;
    if (token >= tokens || head >= q_heads + kv_heads || i >= half_dim) return;
    int j = i + half_dim;
    bool is_query = head < q_heads;
    if (!is_query) head -= q_heads;
    long long t = token;
    long long h = (long long)head * dim;
    long long pos = t * dim;
    u16 const* src = is_query ? q + t * q_stride + h : k + t * k_stride + h;
    float x = fp32(src[i]);
    float y = fp32(src[j]);
    u16 lo = rotate(x, -y, cosines[pos+i], sines[pos+i]);
    u16 hi = rotate(y,  x, cosines[pos+j], sines[pos+j]);
    if (is_query) {
        long long out = t * q_heads * dim + h;
        q_out[out+i] = lo;
        q_out[out+j] = hi;
    } else {
        long long dst = (((long long)pages[token] * kv_heads + head)
                         * page_size + offsets[token]) * dim;
        long long val = t * v_stride + h;
        k_pool[dst+i] = lo;
        k_pool[dst+j] = hi;
        v_pool[dst+i] = v[val+i];
        v_pool[dst+j] = v[val+j];
        if (k_mirror) {
            long long mirror = t * kv_heads * dim + h;
            k_mirror[mirror+i] = lo;
            k_mirror[mirror+j] = hi;
        }
    }
}
'''


def rope_kv_identity(architecture="sm89"):
    if architecture != "sm89":
        raise ValueError("RoPE KV fusion requires SM89")
    return dict(name=ROPE_KV_SYMBOLS[0], abi=ROPE_KV_ABI, architecture=architecture,
                source_sha256=sha256(ROPE_KV_SOURCE.encode()).hexdigest(),
                options_sha256=sha256(b"\0".join(compile_options(architecture))).hexdigest())


def rope_kv_workspace(tokens, q_heads, kv_heads, head_dim, *, mirror=False):
    """Live logical tensors at submission, excluding the permanent HND store.

    Only Q output and the optional diagnostic K mirror are allocated by the
    writer. The existing transaction owns the private int32 slot vectors.
    """
    if (any(type(x) is not int or not 0 < x < 2**31 for x in (tokens, q_heads, kv_heads, head_dim))
            or q_heads + kv_heads > 65535 or q_heads % kv_heads
            or head_dim % 8 or head_dim > 256 or type(mirror) is not bool):
        raise ValueError("unsupported RoPE KV geometry")
    row = 2 * tokens * head_dim
    parts = dict(qkv_bytes=row * (q_heads + 2 * kv_heads), rotary_bytes=2 * row,
                 positions_bytes=8 * tokens, slots_bytes=8 * tokens,
                 query_output_bytes=row * q_heads, key_mirror_bytes=row * kv_heads if mirror else 0)
    return dict(parts, total_bytes=sum(parts.values()))


def compile_only():
    """Validate the standalone translation unit using NVRTC, without loading PTX."""
    from ..fusion_math import compile_ptx
    ptx = compile_ptx(ROPE_KV_SOURCE, architecture="sm89")
    if not ptx or any((b".entry " + symbol.encode() + b"(") not in ptx for symbol in ROPE_KV_SYMBOLS):
        raise ValueError("missing RoPE KV PTX entry")
    return dict(rope_kv_identity(), ptx_sha256=sha256(ptx).hexdigest(), ptx_bytes=len(ptx))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", required=True, action="store_true")
    parser.parse_args()
    print(json.dumps(compile_only(), sort_keys=True))
