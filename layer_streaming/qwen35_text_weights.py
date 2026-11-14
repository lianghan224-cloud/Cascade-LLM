"""Metadata-only Qwen3.5 text tensor maps; execution remains gated."""

import torch

from .advanced_preflight import _value, advanced_model_requirements
from .checkpoint import CheckpointManifest
from .specs import normalize_dtype


def qwen35_text_weight_shapes(config):
    """Map dense or packed MoE text safetensors keys to shapes."""
    model_type = _value(config, "model_type")
    if model_type not in {"qwen3_5", "qwen3_5_moe"}:
        raise ValueError("Qwen3.5 text mapping requires qwen3_5 or qwen3_5_moe")
    advanced_model_requirements(config)
    text = _value(config, "text_config") or config

    def positive(name):
        value = _value(text, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("Qwen3.5 text requires positive {}".format(name))
        return value

    hidden = positive("hidden_size")
    intermediate = positive("intermediate_size") if model_type == "qwen3_5" else None
    vocab = positive("vocab_size")
    shapes = {
        "model.language_model.embed_tokens.weight": (vocab, hidden),
        "model.language_model.norm.weight": (hidden,),
    }
    if not _value(config, "tie_word_embeddings", False):
        shapes["lm_head.weight"] = (vocab, hidden)
    for layer, kind in enumerate(_value(text, "layer_types")):
        prefix = "model.language_model.layers.{}.".format(layer)
        shapes.update({
            prefix + "input_layernorm.weight": (hidden,),
            prefix + "post_attention_layernorm.weight": (hidden,),
        })
        if model_type == "qwen3_5":
            shapes.update({
                prefix + "mlp.gate_proj.weight": (intermediate, hidden),
                prefix + "mlp.up_proj.weight": (intermediate, hidden),
                prefix + "mlp.down_proj.weight": (hidden, intermediate),
            })
        else:
            experts = positive("num_experts")
            width = positive("moe_intermediate_size")
            shared = positive("shared_expert_intermediate_size")
            top_k = positive("num_experts_per_tok")
            if top_k > experts:
                raise ValueError("Qwen3.5 MoE top-k exceeds expert count")
            shapes.update({
                prefix + "mlp.gate.weight": (experts, hidden),
                prefix + "mlp.experts.gate_up_proj": (experts, 2 * width, hidden),
                prefix + "mlp.experts.down_proj": (experts, hidden, width),
                prefix + "mlp.shared_expert.gate_proj.weight": (shared, hidden),
                prefix + "mlp.shared_expert.up_proj.weight": (shared, hidden),
                prefix + "mlp.shared_expert.down_proj.weight": (hidden, shared),
                prefix + "mlp.shared_expert_gate.weight": (1, hidden),
            })
        if kind == "linear_attention":
            key_heads = positive("linear_num_key_heads")
            key_width = positive("linear_key_head_dim")
            value_heads = positive("linear_num_value_heads")
            value_width = positive("linear_value_head_dim")
            kernel = positive("linear_conv_kernel_dim")
            key_size = key_heads * key_width
            value_size = value_heads * value_width
            prefix += "linear_attn."
            shapes.update({
                prefix + "in_proj_qkv.weight": (2 * key_size + value_size, hidden),
                prefix + "in_proj_z.weight": (value_size, hidden),
                prefix + "in_proj_a.weight": (value_heads, hidden),
                prefix + "in_proj_b.weight": (value_heads, hidden),
                prefix + "conv1d.weight": (2 * key_size + value_size, 1, kernel),
                prefix + "A_log": (value_heads,),
                prefix + "dt_bias": (value_heads,),
                prefix + "norm.weight": (value_width,),
                prefix + "out_proj.weight": (hidden, value_size),
            })
        else:
            query_heads = positive("num_attention_heads")
            kv_heads = positive("num_key_value_heads")
            head_width = positive("head_dim")
            if query_heads % kv_heads:
                raise ValueError("Qwen3.5 full attention needs divisible KV heads")
            prefix += "self_attn."
            shapes.update({
                prefix + "q_proj.weight": (2 * query_heads * head_width, hidden),
                prefix + "k_proj.weight": (kv_heads * head_width, hidden),
                prefix + "v_proj.weight": (kv_heads * head_width, hidden),
                prefix + "o_proj.weight": (hidden, query_heads * head_width),
                prefix + "q_norm.weight": (head_width,),
                prefix + "k_norm.weight": (head_width,),
            })
    return shapes


def preflight_qwen35_text_checkpoint(checkpoint, config):
    """Check every text tensor header before any model allocation."""
    shapes = qwen35_text_weight_shapes(config)
    manifest = CheckpointManifest.from_path(checkpoint)
    text = _value(config, "text_config") or config
    dtype = normalize_dtype(_value(text, "dtype", "bfloat16"))
    errors = list(manifest.errors)
    for name, shape in shapes.items():
        tensor = manifest.tensors.get(name)
        if tensor is None:
            errors.append("missing {}".format(name))
            continue
        if tensor.shape != shape:
            errors.append("{} shape {} != {}".format(name, tensor.shape, shape))
        allowed = {dtype, "float32"} if name.endswith((".A_log", ".dt_bias")) else {dtype}
        if tensor.dtype not in allowed:
            errors.append("{} dtype {} not in {}".format(name, tensor.dtype, sorted(allowed)))
    if errors:
        raise ValueError("Qwen3.5 text metadata: " + "; ".join(errors))
    return {"tensor_count": len(shapes), "text_weight_bytes": sum(
        manifest.tensors[name].nbytes for name in shapes
    )}


def qwen35_text_layer_weights(tensors, config, layer):
    """Select one layer's pretrained keys for the tiny CPU decoder reference."""
    text = _value(config, "text_config") or config
    kinds = _value(text, "layer_types")
    if not isinstance(layer, int) or not 0 <= layer < len(kinds):
        raise ValueError("Qwen3.5 layer index is invalid")
    prefix = "model.language_model.layers.{}.".format(layer)
    expected = qwen35_text_weight_shapes(config)
    result = {}
    for name, shape in expected.items():
        if not name.startswith(prefix):
            continue
        tensor = tensors.get(name)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape:
            raise ValueError("Qwen3.5 {} missing or wrong shape".format(name))
        local = name[len(prefix):]
        if local.startswith("linear_attn."):
            local = local[len("linear_attn."):]
        elif local.startswith("self_attn."):
            local = local[len("self_attn."):]
        result[local] = tensor.float()
    return result
