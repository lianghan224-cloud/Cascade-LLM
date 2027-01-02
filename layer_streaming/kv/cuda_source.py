"""Shared HND writer source, independent of Attention kernels."""


APPEND_KERNEL = r'''extern "C" __global__ void append_kv_u16(
    ushort const* key,
    ushort const* value,
    ushort* key_pool,
    ushort* value_pool,
    int const* slot_pages,
    int const* slot_offsets,
    int total_tokens,
    int num_kv_heads,
    int page_size,
    int head_dim)
{
    int token = (int)blockIdx.x;
    int head = (int)blockIdx.y;
    int dim = (int)threadIdx.x;
    if (token >= total_tokens || head >= num_kv_heads || dim >= head_dim) {
        return;
    }
    int page = slot_pages[token];
    int offset = slot_offsets[token];
    long long source = ((long long)token * num_kv_heads + head) * head_dim + dim;
    long long target = (
        (((long long)page * num_kv_heads + head) * page_size + offset)
        * head_dim + dim);
    key_pool[target] = key[source];
    value_pool[target] = value[source];
}

'''
APPEND_CUDA_SOURCE = 'typedef unsigned short ushort;\n\n' + APPEND_KERNEL
