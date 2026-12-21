"""Metadata-only capability gate for advanced model families."""

from typing import Mapping


def _value(config, name, default=None):
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def advanced_model_requirements(config):
    """Return missing runtime capabilities, or None for other model families.

    This function reads config metadata only; it never opens checkpoint shards.
    """
    model_type = str(_value(config, "model_type", ""))
    if model_type in {"qwen4_moe", "qwen4_moe_text"}:
        return ("Gated DeltaNet and sparse indexer request state", "per-layer n-gram embeddings",
                "hyper-connections", "routed and shared MoE experts")
    if model_type in {"deepseek_v2", "deepseek_v3"}:
        for name in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
                     "v_head_dim", "n_routed_experts", "num_experts_per_tok"):
            value = _value(config, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError("{} requires positive {}".format(model_type, name))
        requirements = ["MLA state", "routed experts"]
        if _value(config, "n_shared_experts", 0):
            requirements.append("shared experts")
        if model_type == "deepseek_v3":
            for name in ("n_group", "topk_group"):
                value = _value(config, name)
                if not isinstance(value, int) or value <= 0:
                    raise ValueError("deepseek_v3 requires positive {}".format(name))
            requirements.append("grouped routing")
            quant = _value(config, "quantization_config") or {}
            if not isinstance(quant, Mapping):
                raise ValueError("deepseek_v3 quantization_config must be a mapping")
            if quant.get("quant_method") == "fp8":
                block = quant.get("weight_block_size")
                if not isinstance(block, (list, tuple)) or len(block) != 2 or any(
                    not isinstance(size, int) or size <= 0 for size in block
                ):
                    raise ValueError("deepseek_v3 FP8 requires a two-dimensional positive weight_block_size")
                requirements.append("block FP8")
        return tuple(requirements)
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        text = _value(config, "text_config")
        if text is None:
            text = config
        layer_types = _value(text, "layer_types")
        layers = _value(text, "num_hidden_layers")
        if not isinstance(layer_types, (list, tuple)) or not layer_types:
            raise ValueError("{} requires text_config.layer_types".format(model_type))
        if not isinstance(layers, int) or layers <= 0 or len(layer_types) != layers:
            raise ValueError("{} layer_types must match num_hidden_layers".format(model_type))
        if any(item not in {"linear_attention", "full_attention"} for item in layer_types):
            raise ValueError("{} has unknown text_config.layer_types".format(model_type))
        requirements = ["linear attention recurrent state", "full attention KV state"]
        if model_type == "qwen3_5_moe":
            requirements.append("MoE experts")
        return tuple(requirements)
    return None
