"""Metadata-only DeepSeek V2-Lite tensor map for direct-Q MLA and MoE."""

import torch

from .advanced_preflight import _value, advanced_model_requirements
from .checkpoint import CheckpointManifest
from .specs import normalize_dtype


def deepseek_v2_lite_weight_shapes(config):
    if _value(config, "model_type") != "deepseek_v2":
        raise ValueError("V2-Lite tensor map requires deepseek_v2")
    advanced_model_requirements(config)
    if _value(config, "q_lora_rank") is not None:
        raise ValueError("V2-Lite tensor map requires direct Q projection")

    def positive(name):
        value = _value(config, name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError("DeepSeek V2-Lite requires positive {}".format(name))
        return value

    hidden = positive("hidden_size")
    intermediate = positive("intermediate_size")
    moe_width = positive("moe_intermediate_size")
    layers = positive("num_hidden_layers")
    heads = positive("num_attention_heads")
    vocab = positive("vocab_size")
    rank = positive("kv_lora_rank")
    nope = positive("qk_nope_head_dim")
    rope = positive("qk_rope_head_dim")
    value_width = positive("v_head_dim")
    experts = positive("n_routed_experts")
    shared = _value(config, "n_shared_experts", 0)
    first_dense = _value(config, "first_k_dense_replace", 0)
    frequency = positive("moe_layer_freq")
    if (not isinstance(shared, int) or isinstance(shared, bool) or shared < 0
            or not isinstance(first_dense, int) or isinstance(first_dense, bool)
            or first_dense < 0):
        raise ValueError("DeepSeek V2-Lite shared/dense layer counts are invalid")
    shapes = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
    }
    if not _value(config, "tie_word_embeddings", False):
        shapes["lm_head.weight"] = (vocab, hidden)
    for layer in range(layers):
        prefix = "model.layers.{}.".format(layer)
        attention = prefix + "self_attn."
        shapes.update({
            prefix + "input_layernorm.weight": (hidden,),
            prefix + "post_attention_layernorm.weight": (hidden,),
            attention + "q_proj.weight": (heads * (nope + rope), hidden),
            attention + "kv_a_proj_with_mqa.weight": (rank + rope, hidden),
            attention + "kv_a_layernorm.weight": (rank,),
            attention + "kv_b_proj.weight": (heads * (nope + value_width), rank),
            attention + "o_proj.weight": (hidden, heads * value_width),
        })
        mlp = prefix + "mlp."
        if layer < first_dense or layer % frequency:
            shapes.update({
                mlp + "gate_proj.weight": (intermediate, hidden),
                mlp + "up_proj.weight": (intermediate, hidden),
                mlp + "down_proj.weight": (hidden, intermediate),
            })
        else:
            shapes[mlp + "gate.weight"] = (experts, hidden)
            for expert in range(experts):
                expert_prefix = mlp + "experts.{}.".format(expert)
                shapes.update({
                    expert_prefix + "gate_proj.weight": (moe_width, hidden),
                    expert_prefix + "up_proj.weight": (moe_width, hidden),
                    expert_prefix + "down_proj.weight": (hidden, moe_width),
                })
            if shared:
                shared_prefix = mlp + "shared_experts."
                shapes.update({
                    shared_prefix + "gate_proj.weight": (shared * moe_width, hidden),
                    shared_prefix + "up_proj.weight": (shared * moe_width, hidden),
                    shared_prefix + "down_proj.weight": (hidden, shared * moe_width),
                })
    return shapes


def preflight_deepseek_v2_lite_checkpoint(checkpoint, config):
    shapes = deepseek_v2_lite_weight_shapes(config)
    manifest = CheckpointManifest.from_path(checkpoint)
    dtype = normalize_dtype(_value(config, "torch_dtype", "bfloat16"))
    errors = list(manifest.errors)
    for name, shape in shapes.items():
        tensor = manifest.tensors.get(name)
        if tensor is None:
            errors.append("missing {}".format(name))
        elif tensor.shape != shape:
            errors.append("{} shape {} != {}".format(name, tensor.shape, shape))
        elif tensor.dtype != dtype:
            errors.append("{} dtype {} != {}".format(name, tensor.dtype, dtype))
    if errors:
        raise ValueError("DeepSeek V2-Lite metadata: " + "; ".join(errors))
    return {"tensor_count": len(shapes), "weight_bytes": sum(
        manifest.tensors[name].nbytes for name in shapes
    )}


def deepseek_v2_lite_layer_weights(tensors, config, layer):
    """Select one layer's pretrained keys for the CPU MLA/MoE reference."""
    count = _value(config, "num_hidden_layers")
    if not isinstance(layer, int) or not 0 <= layer < count:
        raise ValueError("DeepSeek V2-Lite layer index is invalid")
    prefix = "model.layers.{}.".format(layer)
    expected = deepseek_v2_lite_weight_shapes(config)
    result = {}
    for name, shape in expected.items():
        if not name.startswith(prefix):
            continue
        tensor = tensors.get(name)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape:
            raise ValueError("DeepSeek V2-Lite {} missing or wrong shape".format(name))
        result[name[len(prefix):]] = tensor
    return result
