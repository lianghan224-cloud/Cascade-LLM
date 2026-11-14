"""Tiny Qwen3.5 text decoder block reference over the two attention cores."""

import torch
import torch.nn.functional as F

from .qwen35_delta import gated_delta_layer_cpu
from .qwen35_full_attention import gated_full_attention_layer_cpu
from .qwen35_moe_cpu import qwen35_packed_moe_cpu


def decoder_block_cpu(hidden, weights, *, kind, attention_args,
                      cos=None, sin=None, state=None, norm_eps=1e-6,
                      moe_top_k=None):
    """Apply zero-centered norms, one text mixer, residuals and SwiGLU MLP."""
    if hidden.ndim != 3 or hidden.shape[1] < 1:
        raise ValueError("Qwen3.5 decoder hidden shape is invalid")
    width = hidden.shape[-1]
    required = {
        "input_layernorm.weight": (width,),
        "post_attention_layernorm.weight": (width,),
    }
    packed_moe = "mlp.experts.gate_up_proj" in weights
    if not packed_moe:
        gate = weights.get("mlp.gate_proj.weight")
        if gate is None or gate.ndim != 2 or gate.shape[1] != width:
            raise ValueError("Qwen3.5 mlp.gate_proj.weight shape mismatch")
        intermediate = gate.shape[0]
        required.update({
            "mlp.up_proj.weight": (intermediate, width),
            "mlp.down_proj.weight": (width, intermediate),
        })
    for name, shape in required.items():
        if name not in weights or tuple(weights[name].shape) != shape:
            raise ValueError("Qwen3.5 {} shape mismatch".format(name))

    def norm(values, name):
        scaled = values.float() * torch.rsqrt(
            values.float().square().mean(dim=-1, keepdim=True) + norm_eps,
        )
        return (scaled * (1 + weights[name].float())).to(values.dtype)

    source = norm(hidden, "input_layernorm.weight")
    if kind == "linear_attention":
        if state is not None and (not isinstance(state, tuple) or len(state) != 2):
            raise ValueError("Qwen3.5 linear attention state must be a pair")
        mixed, next_state = gated_delta_layer_cpu(
            source, weights, conv_state=None if state is None else state[0],
            recurrent_state=None if state is None else state[1], **attention_args,
        )
    elif kind == "full_attention":
        if cos is None or sin is None:
            raise ValueError("Qwen3.5 full attention requires rotary embeddings")
        mixed, next_state = gated_full_attention_layer_cpu(
            source, weights, cos, sin, past=state, **attention_args,
        )
    else:
        raise ValueError("unknown Qwen3.5 decoder block kind")
    residual = hidden + mixed
    source = norm(residual, "post_attention_layernorm.weight")
    if packed_moe:
        mlp = qwen35_packed_moe_cpu(
            source.reshape(-1, width), weights, moe_top_k,
        ).reshape_as(source)
    else:
        mlp = F.linear(
            F.silu(F.linear(source, weights["mlp.gate_proj.weight"]))
            * F.linear(source, weights["mlp.up_proj.weight"]),
            weights["mlp.down_proj.weight"],
        )
    return residual + mlp, next_state
