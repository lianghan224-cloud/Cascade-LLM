"""Build the BF16 cooperative RMS + ordered K16 MMA source, without a CUDA dependency."""

STAGED_SYMBOLS = ("staged_mma_head",)

_PAIR = r'''
__device__ __forceinline__ unsigned pair_bf16(const B* x,I row,int cols,I limit,I i){
    return row<limit ? ((unsigned)x[row*cols+i] | ((unsigned)x[row*cols+i+1]<<16)) : 0;
}

'''

_STAGED_DOT = r'''
    // Divide the true row/column rectangle over warps. Lanes in a partial
    // fragment contribute zero registers, without reading or writing extra rows.
    const I blocks = ((I)vocab + 7) / 8;
    const I tiles = blocks * (((I)selected + 15) / 16);
    for (I tile = (I)blockIdx.x * 8 + warp; tile < tiles; tile += (I)gridDim.x * 8) {
        I row = tile / blocks * 16 + lane / 4;
        I col = tile % blocks * 8;
        int slot = (lane & 3) * 2;
        float z[4] = {};
        for (I j = slot; j < cols; j += 16) {
            unsigned x0 = pair_bf16(normalized, row,     cols, selected, j);
            unsigned x1 = pair_bf16(normalized, row + 8, cols, selected, j);
            unsigned x2 = pair_bf16(normalized, row,     cols, selected, j + 8);
            unsigned x3 = pair_bf16(normalized, row + 8, cols, selected, j + 8);
            unsigned y0 = pair_bf16(weight, col + lane/4, cols, vocab, j);
            unsigned y1 = pair_bf16(weight, col + lane/4, cols, vocab, j + 8);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                         : "r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
        }
        for (int u = 0; u < 4; ++u) {
            I r = row + 8 * (u / 2), c = col + slot + (u & 1);
            if (r < selected && c < vocab)
                scores[r * vocab + c] = b(z[u]);
        }
    }
}
'''


def staged_source(source, symbol):
    """Specialize just the projection of the existing cooperative program.

    The caller independently verifies the real SM89 layout and the common
    K order. Reject a missing or duplicated source boundary before compilation.
    The six pointers and five geometry/epsilon arguments are unchanged.
    """
    kernel = 'extern "C" __global__ void '
    boundary = "    const int warp = t >> 5;\n"
    if (not isinstance(source, str) or not isinstance(symbol, str) or not symbol.isidentifier()
            or source.count(kernel) != 1 or source.count(kernel + symbol + "(") != 1
            or source.count(boundary) != 1 or source.count("float epsilon)\n{") != 1
            or "pair_bf16" in source or STAGED_SYMBOLS[0] in source):
        raise ValueError("invalid cooperative source for staged projection")
    prefix = source.partition(boundary)[0] + boundary
    if prefix.count("cooperative_groups::this_grid().sync();") != 1 or kernel + symbol not in prefix:
        raise ValueError("missing cooperative projection barrier")
    # K must be a whole fragment. An out-of-contract launch cannot issue
    # the final pair loads. The host disallows N tails for the staged policy.
    prefix = prefix.replace("float epsilon)\n{",
                            'float epsilon)\n{\n    if ((cols & 15) || (vocab & 7)) asm volatile("trap;");')
    return prefix.replace(kernel + symbol, _PAIR + kernel + STAGED_SYMBOLS[0]) + _STAGED_DOT


_MAP = r'''
// endpoints[j] - j is the number of non-endpoint rows strictly before
// endpoint j. Equal keys are legal for consecutive endpoint rows.
__device__ __forceinline__ I uncompact_row(
        I ordinal, I rows, const long long* endpoints, int endpoint_count) {
    if (ordinal >= rows - endpoint_count) return rows;
    int lo = 0, hi = endpoint_count;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if ((I)endpoints[mid] - mid <= ordinal) lo = mid + 1;
        else hi = mid;
    }
    return ordinal + lo;
}

'''

_GUARD = r'''
    if (selected != tokens || !endpoints || endpoint_count <= 0 ||
        endpoint_count >= selected || (cols & 15) || (vocab & 7)) asm volatile("trap;");
    // The enclosing RMS grid barrier precedes both disjoint output loops.
    for (I j = (I)blockIdx.x * blockDim.x + threadIdx.x;
            j < endpoint_count; j += (I)gridDim.x * blockDim.x) {
        const I p = endpoints[j];
        if (p < 0 || p >= selected || (j > 0 && p <= endpoints[j - 1])) asm volatile("trap;");
    }
'''

PARTITIONED_SYMBOLS = ("partitioned_mma_head",)


def _once(source, target, replacement):
    if source.count(target) != 1:
        raise ValueError("ambiguous cooperative partition boundary")
    return source.replace(target, replacement)


def partitioned_source(ordinary, ordered, symbol):
    """One live grid, two disjoint consumers of the normalized matrix.

    Keep the original endpoint warp and, when necessary, its original
    reduction. Only the complement runs MMA. No second matrix, gather of
    activations, or pass that rewrites the selected scores.
    """
    kernel = 'extern "C" __global__ void '
    marker = "    const int warp = t >> 5;\n"
    split = "        for (I i = t; i < cols; i += 256) {\n            // Round before"
    if (ordered.count(marker) != 1 or ordered.count(kernel) != 1
            or ordered.count(split) != 1 or ordinary.count(split) != 1
            or ordered.count("cooperative_groups::this_grid().sync();") != 1):
        raise ValueError("invalid cooperative partition input")
    pre, _, fma = ordered.partition(marker)
    prefix = _once(pre + marker, kernel + symbol + "(", _PAIR[1:] + _MAP + kernel + PARTITIONED_SYMBOLS[0] + "(")
    prefix = _once(prefix, "int active)\n{",
                   "int active, const long long* endpoints, int endpoint_count, int separate)\n{" + _GUARD)
    prefix = _once(prefix, "if (source < 0 || source >= tokens)",
                   "if (source != row || source < 0 || source >= tokens)")
    scalar = ordinary[ordinary.index("        float sum = 0.f;"):ordinary.index(split)]
    adaptive = prefix[prefix.index("        float mean = replay_mean("):prefix.index(split)]

    def branch(section):
        body = _once(section, "float inv = ", "inv = ")
        return "".join("    " + line + "\n" for line in body.splitlines())

    choice = """        // The row is shared by the entire CTA. Every barrier on the
        // selected path is reached uniformly by every participating thread.
        int lo = 0, hi = endpoint_count;
        if (separate) {
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (endpoints[mid] < row) lo = mid + 1;
                else hi = mid;
            }
        }
        float inv;
        if (separate && lo < endpoint_count && endpoints[lo] == row) {
""" + branch(scalar) + "        } else {\n" + branch(adaptive) + "        }\n"
    prefix = _once(prefix, adaptive, choice)
    if not _STAGED_DOT.rstrip().endswith("}") or not fma.rstrip().endswith("}"):
        raise ValueError("incomplete projection body")
    mma = _once(_STAGED_DOT.rstrip()[:-1], "((I)selected + 15)", "((I)selected - endpoint_count + 15)")
    mma = _once(mma, "I row = tile / blocks * 16 + lane / 4;",
                """I ordinal = tile / blocks * 16 + lane / 4;
        I row = uncompact_row(ordinal, selected, endpoints, endpoint_count);
        I next = uncompact_row(ordinal + 8, selected, endpoints, endpoint_count);""")
    if mma.count("row + 8, cols, selected") != 2 or fma.count("base+r < selected") != 2:
        raise ValueError("unrecognized endpoint warp or second MMA row")
    mma = mma.replace("row + 8, cols, selected", "next, cols, selected")
    mma = _once(mma, "I r = row + 8 * (u / 2),", "I r = u < 2 ? row : next,")
    fma = _once(fma, "base < selected;", "base < endpoint_count;")
    fma = fma.replace("base+r < selected", "base+r < endpoint_count")
    fma = _once(fma, "normalized[(base+r)*cols+i]", "normalized[(I)endpoints[base+r]*cols+i]")
    fma = _once(fma, "scores[(base+r) * vocab + word]", "scores[(I)endpoints[base+r] * vocab + word]")
    return prefix + mma + "\n" + fma
