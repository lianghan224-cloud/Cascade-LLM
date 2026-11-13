"""CPU reference decode for narrowly specified AWQ/GPTQ 4-bit layouts."""

import torch


_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def decode_packed_int4(qweight, qzeros, scales, *, layout, group_size,
                       g_idx=None):
    """Return [out, in] dense weights for AWQ GEMM or unpermuted GPTQ."""
    if layout not in {"awq_gemm", "gptq"}:
        raise ValueError("unsupported packed INT4 layout {!r}".format(layout))
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("packed INT4 qweight and qzeros must be int32")
    if any(tensor.device.type != "cpu" for tensor in (qweight, qzeros, scales)):
        raise ValueError("packed INT4 reference decode requires CPU tensors")
    if scales.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
        raise ValueError("packed INT4 scales must be FP16, BF16, or FP32")
    if qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2:
        raise ValueError("packed INT4 tensors must be rank 2")
    group_size = int(group_size)
    if group_size not in {32, 64, 128}:
        raise ValueError("packed INT4 group_size must be 32, 64, or 128")
    groups, out_features = scales.shape
    in_features = groups * group_size
    if out_features % 8:
        raise ValueError("packed INT4 output width must be divisible by 8")
    expected_weight = ((in_features, out_features // 8) if layout == "awq_gemm"
                       else (in_features // 8, out_features))
    if tuple(qweight.shape) != expected_weight:
        raise ValueError("qweight shape {} != expected {}".format(
            tuple(qweight.shape), expected_weight))
    expected_zeros = (groups, out_features // 8)
    if tuple(qzeros.shape) != expected_zeros:
        raise ValueError("qzeros shape {} != expected {}".format(
            tuple(qzeros.shape), expected_zeros))
    if g_idx is not None:
        expected = torch.arange(in_features, device=g_idx.device) // group_size
        if g_idx.dtype not in {torch.int32, torch.int64} or not torch.equal(g_idx, expected):
            raise ValueError("GPTQ act-order g_idx is not supported")

    shifts = torch.arange(8, device=qweight.device, dtype=torch.int64) * 4
    codes = (qweight.to(torch.int64).unsqueeze(-1) >> shifts) & 15
    zeros = (qzeros.to(torch.int64).unsqueeze(-1) >> shifts) & 15
    if layout == "awq_gemm":
        logical = torch.empty_like(codes)
        logical[..., list(_AWQ_ORDER)] = codes
        codes = logical.reshape(in_features, out_features)
        logical_zeros = torch.empty_like(zeros)
        logical_zeros[..., list(_AWQ_ORDER)] = zeros
        zeros = logical_zeros.reshape(groups, out_features)
    else:
        codes = codes.permute(0, 2, 1).reshape(in_features, out_features)
        zeros = zeros.reshape(groups, out_features) + 1
    dense = (codes - zeros.repeat_interleave(group_size, dim=0)).to(scales.dtype)
    dense *= scales.repeat_interleave(group_size, dim=0)
    return dense.t().contiguous()
