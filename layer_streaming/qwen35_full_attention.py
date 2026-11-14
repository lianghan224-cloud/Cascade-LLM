"""CPU projected-head reference for Qwen3.5 gated full attention."""

import math

import torch
import torch.nn.functional as F


def gated_full_attention_cpu(query, key, value, gate, past=None):
    """Return gated attention heads and a new KV pair.

    Q/K are assumed to have passed per-head norm and RoPE; the caller applies
    output projection. The cache is immutable across this call.
    """
    if (query.ndim != 4 or key.ndim != 4 or value.shape != key.shape
            or query.shape[0] != key.shape[0] or query.shape[2:] != key.shape[2:]
            or query.shape[1] % key.shape[1]
            or gate.shape != (query.shape[0], query.shape[2],
                              query.shape[1] * query.shape[3])
            or query.shape[2] < 1):
        raise ValueError("Qwen3.5 full attention head or gate shape is invalid")
    if past is not None:
        if (not isinstance(past, tuple) or len(past) != 2
                or past[0].shape != past[1].shape
                or past[0].shape[:2] != key.shape[:2]
                or past[0].shape[-1] != key.shape[-1]):
            raise ValueError("Qwen3.5 full attention prior KV shape is invalid")
        key = torch.cat((past[0], key), dim=2)
        value = torch.cat((past[1], value), dim=2)
    total = key.shape[2]
    current = query.shape[2]
    groups = query.shape[1] // key.shape[1]
    repeated_key = key.repeat_interleave(groups, dim=1)
    repeated_value = value.repeat_interleave(groups, dim=1)
    scores = query.float() @ repeated_key.float().transpose(-2, -1)
    scores = scores / math.sqrt(query.shape[-1])
    q_positions = torch.arange(total - current, total, device=query.device)
    k_positions = torch.arange(total, device=query.device)
    scores = scores.masked_fill(
        k_positions[None, None, None, :] > q_positions[None, None, :, None],
        float("-inf"),
    )
    output = scores.softmax(dim=-1) @ repeated_value.float()
    output = output.transpose(1, 2).reshape(
        query.shape[0], current, query.shape[1] * query.shape[3]
    )
    output = output * gate.float().sigmoid()
    return output.to(query.dtype), (key.clone(), value.clone())


def gated_full_attention_layer_cpu(hidden, weights, cos, sin, *,
                                   query_heads, kv_heads, head_width,
                                   past=None, norm_eps=1e-6):
    """Qwen3.5 text full-attention projection and gated CPU reference."""
    if hidden.ndim != 3 or hidden.shape[1] < 1 or head_width % 2:
        raise ValueError("Qwen3.5 full attention hidden or head width is invalid")
    batch, tokens, width = hidden.shape
    if query_heads < 1 or kv_heads < 1 or query_heads % kv_heads:
        raise ValueError("Qwen3.5 full attention head count is invalid")
    expected = {
        "q_proj.weight": (2 * query_heads * head_width, width),
        "k_proj.weight": (kv_heads * head_width, width),
        "v_proj.weight": (kv_heads * head_width, width),
        "o_proj.weight": (width, query_heads * head_width),
        "q_norm.weight": (head_width,), "k_norm.weight": (head_width,),
    }
    for name, shape in expected.items():
        if name not in weights or tuple(weights[name].shape) != shape:
            raise ValueError("Qwen3.5 {} shape mismatch".format(name))
    if ("o_proj.bias" in weights
            and tuple(weights["o_proj.bias"].shape) != (width,)):
        raise ValueError("Qwen3.5 o_proj.bias shape mismatch")
    if cos.shape != (batch, tokens, head_width) or sin.shape != cos.shape:
        raise ValueError("Qwen3.5 rotary embedding shape mismatch")

    def project(name):
        bias = weights.get(name + ".bias")
        if bias is not None and bias.shape != weights[name + ".weight"].shape[:1]:
            raise ValueError("Qwen3.5 {}.bias shape mismatch".format(name))
        return F.linear(hidden, weights[name + ".weight"], bias)

    q_pair = project("q_proj").reshape(batch, tokens, query_heads, 2 * head_width)
    q, gate = q_pair.chunk(2, dim=-1)
    k = project("k_proj").reshape(batch, tokens, kv_heads, head_width)
    v = project("v_proj").reshape(batch, tokens, kv_heads, head_width)

    def norm(heads, name):
        scaled = heads.float() * torch.rsqrt(
            heads.float().square().mean(dim=-1, keepdim=True) + norm_eps,
        )
        return (scaled * (1 + weights[name + ".weight"].float())).to(hidden.dtype)

    q = norm(q, "q_norm").transpose(1, 2)
    k = norm(k, "k_norm").transpose(1, 2)
    v = v.transpose(1, 2)
    cosine = cos[:, None]
    sine = sin[:, None]

    def rotate(heads):
        half = head_width // 2
        return torch.cat((-heads[..., half:], heads[..., :half]), dim=-1)

    q = q * cosine + rotate(q) * sine
    k = k * cosine + rotate(k) * sine
    heads, next_kv = gated_full_attention_cpu(
        q, k, v, gate.reshape(batch, tokens, query_heads * head_width), past,
    )
    output = F.linear(heads, weights["o_proj.weight"], weights.get("o_proj.bias"))
    return output, next_kv
