"""CPU-only Qwen3.5 dense text tower reference with atomic hybrid state."""

import torch
import torch.nn.functional as F

from .advanced_preflight import _value
from .qwen35_decoder_cpu import decoder_block_cpu
from .qwen35_text_weights import qwen35_text_layer_weights


def run_qwen35_text_tower_cpu(hidden, config, tensors, state, *, cos, sin):
    """Execute text layers and publish all recurrent/KV updates together."""
    hidden = hidden.float()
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


def run_qwen35_text_tokens_cpu(token_ids, config, tensors, state, *, cos, sin):
    """Run tiny dense or MoE text tokens through embedding, tower and head."""
    text = _value(config, "text_config") or config
    hidden_size = _value(text, "hidden_size")
    vocab = _value(text, "vocab_size")
    if (type(hidden_size) is not int or hidden_size < 1
            or type(vocab) is not int or vocab < 1
            or not torch.is_tensor(token_ids) or token_ids.device.type != "cpu"
            or token_ids.ndim != 2 or token_ids.shape[0] < 1
            or token_ids.dtype != torch.long or token_ids.shape[1] < 1
            or bool(((token_ids < 0) | (token_ids >= vocab)).any())):
        raise ValueError("Qwen3.5 token IDs are invalid")
    embed = tensors.get("model.language_model.embed_tokens.weight")
    norm = tensors.get("model.language_model.norm.weight")
    head = (embed if _value(config, "tie_word_embeddings", False)
            else tensors.get("lm_head.weight"))
    for name, tensor, shape in (
        ("embed_tokens.weight", embed, (vocab, hidden_size)),
        ("norm.weight", norm, (hidden_size,)),
        ("lm_head.weight", head, (vocab, hidden_size)),
    ):
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape:
            raise ValueError("Qwen3.5 {} missing or wrong shape".format(name))
    hidden = F.embedding(token_ids, embed)
    hidden = run_qwen35_text_tower_cpu(
        hidden, config, tensors, state, cos=cos, sin=sin,
    )
    hidden = hidden.float()
    hidden = hidden * torch.rsqrt(
        hidden.square().mean(dim=-1, keepdim=True)
        + float(_value(text, "rms_norm_eps", 1e-6))
    ) * (1 + norm.float())
    return F.linear(hidden, head.float())
