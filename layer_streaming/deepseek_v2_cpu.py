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


def run_deepseek_v2_lite_cpu(hidden, config, tensors, states=None):
    """Return text output and immutable per-layer compressed KV snapshots."""
    layers = _value(config, "num_hidden_layers")
    if (not isinstance(layers, int) or isinstance(layers, bool) or layers < 1
            or hidden.ndim != 3 or hidden.shape[1] < 1
            or hidden.shape[-1] != _value(config, "hidden_size")):
        raise ValueError("DeepSeek V2-Lite hidden shape is invalid")
    if states is None:
        states = (None,) * layers
    if len(states) != layers or any(not isinstance(item, (MLAState, type(None)))
                                    for item in states):
        raise ValueError("DeepSeek V2-Lite needs one MLA state per layer")
    eps = float(_value(config, "rms_norm_eps", 1e-6))
    next_states = []
    for layer in range(layers):
        weights = deepseek_v2_lite_layer_weights(tensors, config, layer)
        source = _norm(hidden, weights["input_layernorm.weight"], eps)
        attention = {
            name: weights["self_attn.{}.weight".format(name)]
            for name in ("q_proj", "kv_a_proj_with_mqa", "kv_a_layernorm",
                         "kv_b_proj", "o_proj")
        }
        mixed, next_state = mla_v2_cpu(source, attention, config, states[layer])
        hidden = hidden + mixed
        source = _norm(hidden, weights["post_attention_layernorm.weight"], eps)
        if "mlp.gate.weight" in weights:
            routing = route_deepseek_cpu(
                source.reshape(-1, hidden.shape[-1]), weights["mlp.gate.weight"],
                config,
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
