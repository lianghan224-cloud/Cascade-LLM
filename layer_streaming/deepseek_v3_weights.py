"""Metadata-only DeepSeek V3 text tensor map for block FP8 checkpoints."""

import math

import torch

from .advanced_preflight import _value, advanced_model_requirements
from .checkpoint import CheckpointManifest
from .deepseek_v2_weights import deepseek_v2_lite_weight_shapes
from .deepseek_fp8 import dequantize_fp8_block_cpu
from .specs import normalize_dtype


def deepseek_v3_weight_shapes(config):
    if _value(config, "model_type") != "deepseek_v3":
        raise ValueError("DeepSeek V3 tensor map requires deepseek_v3")
    advanced_model_requirements(config)
    quant = _value(config, "quantization_config") or {}
    if quant.get("quant_method") != "fp8" or quant.get("fmt") != "e4m3":
        raise ValueError("DeepSeek V3 tensor map requires e4m3 block FP8")
    if not isinstance(config, dict):
        raise ValueError("DeepSeek V3 tensor map requires a config mapping")
    rank = _value(config, "q_lora_rank")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
        raise ValueError("DeepSeek V3 requires positive q_lora_rank")
    if _value(config, "topk_method") != "noaux_tc":
        raise ValueError("DeepSeek V3 tensor map requires noaux_tc routing")
    base = dict(config, model_type="deepseek_v2", q_lora_rank=None)
    shapes = deepseek_v2_lite_weight_shapes(base)
    layers = _value(config, "num_hidden_layers")
    heads = _value(config, "num_attention_heads")
    q_width = _value(config, "qk_nope_head_dim") + _value(config, "qk_rope_head_dim")
    for layer in range(layers):
        prefix = "model.layers.{}.self_attn.".format(layer)
        del shapes[prefix + "q_proj.weight"]
        shapes[prefix + "q_a_proj.weight"] = (rank, _value(config, "hidden_size"))
        shapes[prefix + "q_a_layernorm.weight"] = (rank,)
        shapes[prefix + "q_b_proj.weight"] = (heads * q_width, rank)
        if (layer >= _value(config, "first_k_dense_replace", 0)
                and layer % _value(config, "moe_layer_freq") == 0):
            shapes["model.layers.{}.mlp.gate.e_score_correction_bias".format(layer)] = (
                _value(config, "n_routed_experts"),
            )
    rows, cols = quant["weight_block_size"]
    for name, shape in list(shapes.items()):
        if (name.endswith(".weight") and len(shape) == 2
                and name not in {"lm_head.weight", "model.embed_tokens.weight"}
                and not name.endswith("mlp.gate.weight")):
            shapes[name + "_scale_inv"] = (
                math.ceil(shape[0] / rows), math.ceil(shape[1] / cols),
            )
    return shapes


def preflight_deepseek_v3_checkpoint(checkpoint, config):
    """Check text tensor headers before loading; MTP extras are allowed."""
    shapes = deepseek_v3_weight_shapes(config)
    manifest = CheckpointManifest.from_path(checkpoint)
    base_dtype = normalize_dtype(_value(config, "torch_dtype", "bfloat16"))
    errors = list(manifest.errors)
    for name, shape in shapes.items():
        tensor = manifest.tensors.get(name)
        if tensor is None:
            errors.append("missing {}".format(name))
            continue
        if tensor.shape != shape:
            errors.append("{} shape {} != {}".format(name, tensor.shape, shape))
        if name.endswith("_scale_inv"):
            allowed = {"float32"}
        elif name + "_scale_inv" in shapes:
            allowed = {"float8_e4m3fn"}
        elif name.endswith("e_score_correction_bias"):
            allowed = {base_dtype, "float32"}
        else:
            allowed = {base_dtype}
        if tensor.dtype not in allowed:
            errors.append("{} dtype {} not in {}".format(name, tensor.dtype, sorted(allowed)))
    if errors:
        raise ValueError("DeepSeek V3 metadata: " + "; ".join(errors))
    return {"tensor_count": len(shapes), "text_weight_bytes": sum(
        manifest.tensors[name].nbytes for name in shapes
    )}


def deepseek_v3_layer_weights(tensors, config, layer):
    """Select and dequantize one text layer for the tiny CPU reference."""
    count = _value(config, "num_hidden_layers")
    if not isinstance(layer, int) or not 0 <= layer < count:
        raise ValueError("DeepSeek V3 layer index is invalid")
    prefix = "model.layers.{}.".format(layer)
    expected = deepseek_v3_weight_shapes(config)
    block = _value(config, "quantization_config")["weight_block_size"]
    result = {}
    for name, shape in expected.items():
        if not name.startswith(prefix) or name.endswith("_scale_inv"):
            continue
        tensor = tensors.get(name)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape:
            raise ValueError("DeepSeek V3 {} missing or wrong shape".format(name))
        scale_name = name + "_scale_inv"
        if scale_name in expected:
            scale = tensors.get(scale_name)
            if (tensor.dtype != torch.float8_e4m3fn or not torch.is_tensor(scale)
                    or scale.dtype != torch.float32
                    or tuple(scale.shape) != expected[scale_name]):
                raise ValueError("DeepSeek V3 {} FP8 scale missing or wrong".format(scale_name))
            tensor = dequantize_fp8_block_cpu(tensor, scale, block)
        elif tensor.dtype not in {torch.bfloat16, torch.float32}:
            raise ValueError("DeepSeek V3 {} dtype is invalid".format(name))
        result[name[len(prefix):]] = tensor
    return result
