"""Tiny CPU MLA reference with compressed request state for DeepSeek."""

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


def _rope(value, positions, theta, frequencies=None, mscale=1.0):
    width = value.shape[-1]
    if frequencies is None:
        frequencies = theta ** (-torch.arange(0, width, 2, device=value.device).float() / width)
    angles = positions.float().unsqueeze(-1) * frequencies
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).unsqueeze(1) * mscale
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).unsqueeze(1) * mscale
    half = width // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
    return value * cos + rotated * sin


def _yarn_parameters(config, width, theta, device):
    scaling = _value(config, "rope_scaling")
    if scaling is None:
        return None, 1.0, 1.0
    if not isinstance(scaling, dict) or scaling.get("type") != "yarn":
        raise ValueError("V3 MLA CPU reference requires YaRN rope_scaling")
    factor = scaling.get("factor")
    original = scaling.get("original_max_position_embeddings", 4096)
    fast = scaling.get("beta_fast", 32)
    slow = scaling.get("beta_slow", 1)
    mscale = scaling.get("mscale", 1)
    all_dim = scaling.get("mscale_all_dim", 0)
    if (not all(isinstance(x, (int, float)) and x > 0
                for x in (factor, original, fast, slow, mscale))
            or not isinstance(all_dim, (int, float)) or all_dim < 0
            or width < 2 or width % 2 or theta <= 1):
        raise ValueError("V3 YaRN scaling parameters are invalid")
    dims = torch.arange(0, width, 2, device=device).float() / width
    extra = theta ** (-dims)
    inter = extra / factor
    correction = lambda rotations: width * math.log(
        original / (rotations * 2 * math.pi)
    ) / (2 * math.log(theta))
    low = max(math.floor(correction(fast)), 0)
    high = min(math.ceil(correction(slow)), width - 1)
    span = high - low if high != low else 0.001
    ramp = ((torch.arange(width // 2, device=device).float() - low)
            / span).clamp(0, 1)
    frequencies = extra * (1 - ramp) + inter * ramp
    scale = lambda dim: 1.0 if factor <= 1 else 0.1 * dim * math.log(factor) + 1.0
    return frequencies, scale(mscale) / scale(all_dim), scale(all_dim) ** 2


def _mla_cpu(hidden, weights, config, state, model_type):
    if _value(config, "model_type") != model_type:
        raise ValueError("MLA CPU reference requires {}".format(model_type))
    advanced_model_requirements(config)
    if model_type == "deepseek_v2" and _value(config, "q_lora_rank") is not None:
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
        "kv_a_proj_with_mqa": (rank + rope, width),
        "kv_a_layernorm": (rank,),
        "kv_b_proj": (heads * (nope + value_width), rank),
        "o_proj": (width, heads * value_width),
    }
    if model_type == "deepseek_v3":
        q_rank = _value(config, "q_lora_rank")
        if not isinstance(q_rank, int) or isinstance(q_rank, bool) or q_rank < 1:
            raise ValueError("V3 MLA requires positive q_lora_rank")
        shapes.update({
            "q_a_proj": (q_rank, width),
            "q_a_layernorm": (q_rank,),
            "q_b_proj": (heads * (nope + rope), q_rank),
        })
    else:
        shapes["q_proj"] = (heads * (nope + rope), width)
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
    if model_type == "deepseek_v3":
        q = F.linear(hidden.float(), weights["q_a_proj"].float())
        q = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True)
                            + float(_value(config, "rms_norm_eps", 1e-6)))
        q = q * weights["q_a_layernorm"].float()
        query = F.linear(q, weights["q_b_proj"].float())
    else:
        query = F.linear(hidden.float(), weights["q_proj"].float())
    query = query.view(
        batch, tokens, heads, nope + rope
    ).transpose(1, 2)
    query_nope, query_rope = query.split((nope, rope), dim=-1)
    theta = float(_value(config, "rope_theta", 10000.0))
    frequencies, rope_scale, attention_scale = (
        _yarn_parameters(config, rope, theta, hidden.device)
        if model_type == "deepseek_v3" else (None, 1.0, 1.0)
    )
    q_positions = torch.arange(total - tokens, total).unsqueeze(0).expand(batch, -1)
    k_positions = torch.arange(total).unsqueeze(0).expand(batch, -1)
    query = torch.cat((query_nope, _rope(
        query_rope, q_positions, theta, frequencies, rope_scale,
    )), dim=-1)
    keys = torch.cat((key_nope, _rope(
        rope_keys.unsqueeze(1), k_positions, theta, frequencies, rope_scale,
    ).expand(-1, heads, -1, -1)), dim=-1)
    scale = attention_scale / math.sqrt(nope + rope)
    scores = query @ keys.transpose(-2, -1) * scale
    causal = k_positions[:, None, None, :] <= q_positions[:, None, :, None]
    scores = scores.masked_fill(~causal, float("-inf"))
    attended = scores.softmax(dim=-1) @ values
    attended = attended.transpose(1, 2).reshape(batch, tokens, heads * value_width)
    output = F.linear(attended, weights["o_proj"].float())
    return output, MLAState(compressed.detach().clone(), rope_keys.detach().clone())


def mla_v2_cpu(hidden, weights, config, state=None):
    """Return V2-Lite direct-Q output and a new compressed KV snapshot."""
    return _mla_cpu(hidden, weights, config, state, "deepseek_v2")


def mla_v3_cpu(hidden, weights, config, state=None):
    """Return V3 q-LoRA output with plain RoPE or YaRN tiny CPU reference."""
    return _mla_cpu(hidden, weights, config, state, "deepseek_v3")
