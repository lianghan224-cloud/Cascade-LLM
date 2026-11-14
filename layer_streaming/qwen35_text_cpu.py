"""CPU-only Qwen3.5 dense text tower reference with atomic hybrid state."""

from .advanced_preflight import _value
from .qwen35_decoder_cpu import decoder_block_cpu
from .qwen35_text_weights import qwen35_text_layer_weights


def run_qwen35_text_tower_cpu(hidden, config, tensors, state, *, cos, sin):
    """Execute text layers and publish all recurrent/KV updates together."""
    text = _value(config, "text_config") or config
    kinds = tuple(_value(text, "layer_types"))
    if state.closed:
        raise RuntimeError("Qwen3.5 hybrid request is closed")
    if not kinds or len(state.owners) != len(kinds) or any(
        owner.layer_id != index or owner.state_kind != (
            "recurrent" if kind == "linear_attention" else "kv"
        ) for index, (owner, kind) in enumerate(zip(state.owners, kinds))
    ):
        raise ValueError("Qwen3.5 hybrid state does not match text layers")
    updates = {}
    for layer, kind in enumerate(kinds):
        weights = qwen35_text_layer_weights(tensors, config, layer)
        if kind == "linear_attention":
            args = dict(
                key_heads=_value(text, "linear_num_key_heads"),
                key_width=_value(text, "linear_key_head_dim"),
                value_heads=_value(text, "linear_num_value_heads"),
                value_width=_value(text, "linear_value_head_dim"),
            )
        else:
            args = dict(
                query_heads=_value(text, "num_attention_heads"),
                kv_heads=_value(text, "num_key_value_heads"),
                head_width=_value(text, "head_dim"),
            )
        hidden, updates[layer] = decoder_block_cpu(
            hidden, weights, kind=kind, attention_args=args,
            cos=cos, sin=sin, state=state.values.get(layer),
            norm_eps=float(_value(text, "rms_norm_eps", 1e-6)),
            moe_top_k=(_value(text, "num_experts_per_tok")
                       if _value(config, "model_type") == "qwen3_5_moe" else None),
        )
    state.commit(state.step, updates)
    return hidden
