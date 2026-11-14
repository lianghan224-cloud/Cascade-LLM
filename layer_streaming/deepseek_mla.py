"""Tiny CPU MLA reference with compressed request state for V2-Lite."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .advanced_preflight import _value, advanced_model_requirements


@dataclass(frozen=True)
class MLAState:
    compressed: torch.Tensor
    rope_keys: torch.Tensor

    @property
    def sequence_length(self):
        return self.compressed.shape[1]


def _rope(value, positions, theta):
    width = value.shape[-1]
    frequencies = theta ** (-torch.arange(0, width, 2, device=value.device).float() / width)
    angles = positions.float().unsqueeze(-1) * frequencies
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).unsqueeze(1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).unsqueeze(1)
    half = width // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
    return value * cos + rotated * sin


def mla_v2_cpu(hidden, weights, config, state=None):
    """Return current-token attention output and a new compressed KV state."""
    if _value(config, "model_type") != "deepseek_v2":
        raise ValueError("MLA CPU reference supports DeepSeek V2 only")
    advanced_model_requirements(config)
    if _value(config, "q_lora_rank") is not None:
        raise ValueError("MLA CPU reference requires direct Q projection")
    rank = _value(config, "kv_lora_rank")
    nope = _value(config, "qk_nope_head_dim")
    rope = _value(config, "qk_rope_head_dim")
    value_width = _value(config, "v_head_dim")
    heads = _value(config, "num_attention_heads")
    width = _value(config, "hidden_size")
    if (hidden.ndim != 3 or hidden.shape[-1] != width or hidden.shape[1] < 1
            or rope % 2 or heads < 1):
        raise ValueError("MLA input shape or rotary width is invalid")
    shapes = {
        "q_proj": (heads * (nope + rope), width),
        "kv_a_proj_with_mqa": (rank + rope, width),
        "kv_a_layernorm": (rank,),
        "kv_b_proj": (heads * (nope + value_width), rank),
        "o_proj": (width, heads * value_width),
    }
    if any(name not in weights or tuple(weights[name].shape) != shape
           for name, shape in shapes.items()):
        raise ValueError("MLA weight shape or name mismatch")
    batch, tokens, _ = hidden.shape
    compressed_and_rope = F.linear(hidden.float(), weights["kv_a_proj_with_mqa"].float())
    compressed, rope_keys = compressed_and_rope.split((rank, rope), dim=-1)
    if state is not None:
        if (state.compressed.shape[0] != batch or state.compressed.shape[-1] != rank
                or state.rope_keys.shape != (batch, state.sequence_length, rope)):
            raise ValueError("MLA prior state shape mismatch")
        compressed = torch.cat((state.compressed, compressed), dim=1)
        rope_keys = torch.cat((state.rope_keys, rope_keys), dim=1)
    total = compressed.shape[1]
    normed = compressed * torch.rsqrt(
        compressed.square().mean(dim=-1, keepdim=True)
        + float(_value(config, "rms_norm_eps", 1e-6))
    ) * weights["kv_a_layernorm"].float()
    kv = F.linear(normed, weights["kv_b_proj"].float()).view(
        batch, total, heads, nope + value_width
    ).transpose(1, 2)
    key_nope, values = kv.split((nope, value_width), dim=-1)
    query = F.linear(hidden.float(), weights["q_proj"].float()).view(
        batch, tokens, heads, nope + rope
    ).transpose(1, 2)
    query_nope, query_rope = query.split((nope, rope), dim=-1)
    theta = float(_value(config, "rope_theta", 10000.0))
    q_positions = torch.arange(total - tokens, total).unsqueeze(0).expand(batch, -1)
    k_positions = torch.arange(total).unsqueeze(0).expand(batch, -1)
    query = torch.cat((query_nope, _rope(query_rope, q_positions, theta)), dim=-1)
    keys = torch.cat((key_nope, _rope(
        rope_keys.unsqueeze(1), k_positions, theta
    ).expand(-1, heads, -1, -1)), dim=-1)
    scale = 1.0 / math.sqrt(nope + rope)
    scores = query @ keys.transpose(-2, -1) * scale
    causal = k_positions[:, None, None, :] <= q_positions[:, None, :, None]
    scores = scores.masked_fill(~causal, float("-inf"))
    attended = scores.softmax(dim=-1) @ values
    attended = attended.transpose(1, 2).reshape(batch, tokens, heads * value_width)
    output = F.linear(attended, weights["o_proj"].float())
    return output, MLAState(compressed.detach().clone(), rope_keys.detach().clone())
