"""CPU-only DeepSeek V2-Lite text layers using compressed MLA state."""

import torch
import torch.nn.functional as F

from .advanced_preflight import _value
from .deepseek_mla import MLAState, mla_v2_cpu
from .deepseek_moe import compose_deepseek_moe_cpu
from .deepseek_routing import route_deepseek_cpu
from .deepseek_v2_weights import deepseek_v2_lite_layer_weights


def _norm(hidden, weight, eps):
    values = hidden.float()
    return values * torch.rsqrt(
        values.square().mean(dim=-1, keepdim=True) + eps,
    ) * weight.float()


def _run_deepseek_cpu(hidden, config, tensors, states, select_weights, mla, model_name):
    layers = _value(config, "num_hidden_layers")
    if (not isinstance(layers, int) or isinstance(layers, bool) or layers < 1
            or hidden.ndim != 3 or hidden.shape[1] < 1
            or hidden.shape[-1] != _value(config, "hidden_size")):
        raise ValueError("{} hidden shape is invalid".format(model_name))
    if states is None:
        states = (None,) * layers
    if len(states) != layers or any(not isinstance(item, (MLAState, type(None)))
                                    for item in states):
        raise ValueError("{} needs one MLA state per layer".format(model_name))
    eps = float(_value(config, "rms_norm_eps", 1e-6))
    next_states = []
    for layer in range(layers):
        weights = select_weights(tensors, config, layer)
        source = _norm(hidden, weights["input_layernorm.weight"], eps)
        names = (("q_a_proj", "q_a_layernorm", "q_b_proj")
                 if _value(config, "model_type") == "deepseek_v3" else ("q_proj",))
        attention = {
            name: weights["self_attn.{}.weight".format(name)]
            for name in (*names, "kv_a_proj_with_mqa", "kv_a_layernorm",
                         "kv_b_proj", "o_proj")
        }
        mixed, next_state = mla(source, attention, config, states[layer])
        hidden = hidden + mixed
        source = _norm(hidden, weights["post_attention_layernorm.weight"], eps)
        if "mlp.gate.weight" in weights:
            routing = route_deepseek_cpu(
                source.reshape(-1, hidden.shape[-1]), weights["mlp.gate.weight"],
                config, weights.get("mlp.gate.e_score_correction_bias"),
            )
            experts = {
                expert: tuple(weights[
                    "mlp.experts.{}.{}.weight".format(expert, name)
                ] for name in ("gate_proj", "up_proj", "down_proj"))
                for expert in range(_value(config, "n_routed_experts"))
            }
            shared = (tuple(weights["mlp.shared_experts.{}.weight".format(name)]
                            for name in ("gate_proj", "up_proj", "down_proj"))
                      if _value(config, "n_shared_experts", 0) else None)
            mlp = compose_deepseek_moe_cpu(
                source.reshape(-1, hidden.shape[-1]), routing, experts, shared,
                config,
            ).reshape_as(hidden)
        else:
            gate = F.linear(source, weights["mlp.gate_proj.weight"].float())
            up = F.linear(source, weights["mlp.up_proj.weight"].float())
            mlp = F.linear(
                F.silu(gate) * up, weights["mlp.down_proj.weight"].float(),
            )
        hidden = hidden + mlp
        next_states.append(next_state)
    return hidden, tuple(next_states)


def run_deepseek_v2_lite_cpu(hidden, config, tensors, states=None):
    """Return V2-Lite text output and immutable per-layer MLA snapshots."""
    return _run_deepseek_cpu(hidden, config, tensors, states,
                             deepseek_v2_lite_layer_weights, mla_v2_cpu,
                             "DeepSeek V2-Lite")


def _run_deepseek_text_tokens_cpu(token_ids, config, tensors, states, run_layers):
    """Embed tiny text tokens and apply the selected MLA/MoE layer reference."""
    width = _value(config, "hidden_size")
    vocab = _value(config, "vocab_size")
    if (type(width) is not int or width < 1
            or type(vocab) is not int or vocab < 1
            or not torch.is_tensor(token_ids) or token_ids.device.type != "cpu"
            or token_ids.ndim != 2 or token_ids.shape[0] < 1
            or token_ids.dtype != torch.long or token_ids.shape[1] < 1
            or bool(((token_ids < 0) | (token_ids >= vocab)).any())):
        raise ValueError("DeepSeek text token IDs are invalid")
    embed = tensors.get("model.embed_tokens.weight")
    norm = tensors.get("model.norm.weight")
    head = (embed if _value(config, "tie_word_embeddings", False)
            else tensors.get("lm_head.weight"))
    for name, tensor, shape in (
        ("embed_tokens.weight", embed, (vocab, width)),
        ("norm.weight", norm, (width,)),
        ("lm_head.weight", head, (vocab, width)),
    ):
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape:
            raise ValueError("DeepSeek {} missing or wrong shape".format(name))
    hidden = F.embedding(token_ids, embed)
    hidden, next_states = run_layers(hidden, config, tensors, states)
    hidden = _norm(hidden, norm, float(_value(config, "rms_norm_eps", 1e-6)))
    return F.linear(hidden, head.float()), next_states


def run_deepseek_v2_lite_text_tokens_cpu(token_ids, config, tensors, states=None):
    """Return V2-Lite tiny token logits and immutable MLA snapshots."""
    return _run_deepseek_text_tokens_cpu(
        token_ids, config, tensors, states, run_deepseek_v2_lite_cpu,
    )
