"""CPU reference decode for narrowly specified AWQ/GPTQ 4-bit layouts."""

import torch
from safetensors import safe_open

from .checkpoint import CheckpointManifest, ManifestValidation, ManifestMismatch
from .specs import normalize_dtype


_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def packed_int4_layout(quant_config):
    """Accept only AWQ GEMM and contiguous GPTQ four-bit group layouts."""
    method = quant_config.get("quant_method")
    if method == "awq":
        bits = quant_config.get("bits", quant_config.get("w_bit"))
        group_size = quant_config.get("group_size", quant_config.get("q_group_size"))
        if (bits != 4 or quant_config.get("zero_point") is not True
                or str(quant_config.get("version", "gemm")).lower() != "gemm"):
            raise ValueError("unsupported AWQ layout: require 4-bit GEMM with zero_point")
        layout = "awq_gemm"
    elif method == "gptq":
        bits = quant_config.get("bits")
        group_size = quant_config.get("group_size")
        if bits != 4 or quant_config.get("desc_act", False):
            raise ValueError("unsupported GPTQ layout: require 4-bit without desc_act")
        layout = quant_config.get("format", quant_config.get("checkpoint_format", "gptq"))
        if (layout not in ("gptq", "gptq_v2")
                or quant_config.get("checkpoint_format", layout) != layout):
            raise ValueError("unsupported or conflicting GPTQ format and checkpoint_format")
    else:
        raise ValueError("unsupported packed INT4 quant_method {!r}".format(method))
    if group_size not in {32, 64, 128}:
        raise ValueError("unsupported packed INT4 group_size {!r}".format(group_size))
    return layout, group_size


def validate_packed_int4_checkpoint(checkpoint, dense_plan, layout, group_size):
    """Inspect safetensors headers before any tensor allocation or decode."""
    if layout not in {"awq_gemm", "gptq", "gptq_v2"}:
        raise ValueError("unsupported packed INT4 layout {!r}".format(layout))
    if any(spec.quantization is not None for spec in dense_plan.weights.values()):
        raise ValueError("packed INT4 source requires a dense fallback execution plan")
    manifest = CheckpointManifest.from_path(checkpoint, aliases=dense_plan.aliases)
    expected = {}
    for spec in dense_plan.weights.values():
        if spec.alias_of is not None:
            continue
        if spec.role in {
            "attention_q", "attention_k", "attention_v", "attention_o",
            "mlp_gate", "mlp_up", "mlp_down",
        }:
            out_features, in_features = spec.logical_shape
            if in_features % group_size or out_features % 8:
                raise ValueError("{} is not aligned to packed INT4 group".format(spec.name))
            prefix = spec.name.removesuffix(".weight")
            expected[prefix + ".qweight"] = (
                (in_features, out_features // 8) if layout == "awq_gemm"
                else (in_features // 8, out_features), "int32",
            )
            expected[prefix + ".qzeros"] = (
                (in_features // group_size, out_features // 8), "int32",
            )
            expected[prefix + ".scales"] = (
                (in_features // group_size, out_features), None,
            )
            if layout in ("gptq", "gptq_v2"):
                name = prefix + ".g_idx"
                if name in manifest.tensors:
                    expected[name] = ((in_features,), "int32")
        else:
            expected[spec.name] = (spec.storage_shape, spec.storage_dtype)
    missing = tuple(sorted(set(expected) - set(manifest.tensors)))
    unexpected = tuple(sorted(set(manifest.tensors) - set(expected)))
    shapes = []
    dtypes = []
    for name in set(expected) & set(manifest.tensors):
        shape, dtype = expected[name]
        actual = manifest.tensors[name]
        if tuple(actual.shape) != tuple(shape):
            shapes.append(ManifestMismatch(name, actual.shape, shape))
        if dtype is None:
            if normalize_dtype(actual.dtype) not in {"float16", "bfloat16", "float32"}:
                dtypes.append(ManifestMismatch(name, actual.dtype, "FP16/BF16/FP32"))
        elif actual.dtype != dtype:
            dtypes.append(ManifestMismatch(name, actual.dtype, dtype))
    result = ManifestValidation(
        checkpoint=str(checkpoint), missing=missing, unexpected=unexpected,
        shape_mismatches=tuple(shapes), dtype_mismatches=tuple(dtypes),
        errors=manifest.errors,
    )
    result.raise_for_error()
    if layout in ("gptq", "gptq_v2"):
        for name in expected:
            if not name.endswith(".g_idx"):
                continue
            item = manifest.tensors[name]
            with safe_open(item.file, framework="pt", device="cpu") as source:
                indices = source.get_tensor(name)
            canonical = torch.arange(indices.numel(), dtype=indices.dtype) // group_size
            if not torch.equal(indices, canonical):
                raise ValueError("{} uses unsupported GPTQ act-order indices".format(name))
    return manifest


def decode_packed_int4(qweight, qzeros, scales, *, layout, group_size,
                       g_idx=None):
    """Return [out, in] dense weights for AWQ GEMM or unpermuted GPTQ."""
    if layout not in {"awq_gemm", "gptq", "gptq_v2"}:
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
        zeros = zeros.reshape(groups, out_features)
        if layout == "gptq":
            # Only the original serialization stores zero minus one.
            zeros = zeros + 1
    dense = (codes - zeros.repeat_interleave(group_size, dim=0)).to(scales.dtype)
    dense *= scales.repeat_interleave(group_size, dim=0)
    return dense.t().contiguous()
