"""Metadata preflight and tiny CPU fallback for DeepSeek V3 block FP8."""

import math

import torch

from .advanced_preflight import _value, advanced_model_requirements


def _block(config):
    if _value(config, "model_type") != "deepseek_v3":
        raise ValueError("block FP8 preflight requires DeepSeek V3")
    advanced_model_requirements(config)
    quant = _value(config, "quantization_config") or {}
    if quant.get("quant_method") != "fp8" or quant.get("fmt") != "e4m3":
        raise ValueError("DeepSeek V3 block preflight requires e4m3 FP8")
    return tuple(int(size) for size in quant["weight_block_size"])


def validate_fp8_block_manifest(config, manifest):
    """Validate all FP8 weight/scale pairs from headers before tensor reads."""
    rows_per_block, cols_per_block = _block(config)
    if manifest.errors:
        raise ValueError("checkpoint index or shard error: {}".format(
            "; ".join(manifest.errors)
        ))
    fp8_names = [name for name, tensor in manifest.tensors.items()
                  if tensor.dtype == "float8_e4m3fn"]
    if not fp8_names:
        raise ValueError("checkpoint has no E4M3 FP8 weights")
    used_scales = set()
    fp8_bytes = 0
    fallback_bytes = 0
    for name in fp8_names:
        tensor = manifest.tensors[name]
        scale_name = name + "_scale_inv"
        scale = manifest.tensors.get(scale_name)
        if not name.endswith(".weight") or len(tensor.shape) != 2:
            raise ValueError("FP8 tensor {} must be a matrix weight".format(name))
        expected = (
            math.ceil(tensor.shape[0] / rows_per_block),
            math.ceil(tensor.shape[1] / cols_per_block),
        )
        if scale is None or scale.dtype != "float32" or scale.shape != expected:
            raise ValueError("{} requires FP32 scale shape {}".format(name, expected))
        used_scales.add(scale_name)
        fp8_bytes += tensor.nbytes + scale.nbytes
        fallback_bytes += tensor.shape[0] * tensor.shape[1] * 2
    orphan_scales = sorted(name for name in manifest.tensors
                           if name.endswith(".weight_scale_inv") and name not in used_scales)
    if orphan_scales:
        raise ValueError("orphan FP8 scales: {}".format(", ".join(orphan_scales)))
    return {
        "fp8_weight_count": len(fp8_names),
        "fp8_weight_and_scale_bytes": fp8_bytes,
        "dense_bf16_fallback_bytes": fallback_bytes,
    }


def dequantize_fp8_block_cpu(weight, scale_inv, block_size):
    """Small reference fallback; each padded edge block uses one scale."""
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        raise ValueError("FP8 fallback requires an E4M3 matrix")
    if (scale_inv.dtype != torch.float32 or scale_inv.ndim != 2
            or not isinstance(block_size, (tuple, list)) or len(block_size) != 2
            or any(type(n) is not int or n < 1 for n in block_size)):
        raise ValueError("FP8 fallback scale or block size is invalid")
    rows, cols = (int(size) for size in block_size)
    expected = (math.ceil(weight.shape[0] / rows), math.ceil(weight.shape[1] / cols))
    if tuple(scale_inv.shape) != expected:
        raise ValueError("FP8 fallback scale shape mismatch")
    expanded = scale_inv.repeat_interleave(rows, 0).repeat_interleave(cols, 1)
    return (weight.float() * expanded[:weight.shape[0], :weight.shape[1]]).bfloat16()
