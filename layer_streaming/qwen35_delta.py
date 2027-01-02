"""CPU recurrent core for Qwen3.5 text linear attention."""

import math

import torch
import torch.nn.functional as F


def causal_depthwise_conv_cpu(values, weight, state=None):
    """Qwen3.5 QKV depthwise SiLU convolution with immutable history.

    ``state`` holds the preceding kernel_size - 1 projected QKV vectors.
    The returned state can be passed to the next prefill chunk or decode step.
    """
    if (values.ndim != 3 or values.shape[1] < 1 or weight.ndim != 2
            or weight.shape[0] != values.shape[2] or weight.shape[1] < 1):
        raise ValueError("Qwen3.5 depthwise convolution shape is invalid")
    history_length = weight.shape[1] - 1
    if state is not None and state.shape != (values.shape[0], history_length,
                                           values.shape[2]):
        raise ValueError("Qwen3.5 convolution state shape mismatch")
    history = (values.new_zeros(values.shape[0], history_length, values.shape[2])
               if state is None else state)
    source = torch.cat((history, values), dim=1)
    output = F.conv1d(source.transpose(1, 2), weight[:, None, :],
                      groups=values.shape[2]).transpose(1, 2)
    next_state = source[:, -history_length:].clone() if history_length else source[:, :0].clone()
    return F.silu(output), next_state


def gated_delta_recurrent_cpu(query, key, value, decay_log, beta,
                              state=None, *, normalize_qk=True):
    """Return per-token outputs and a new recurrent state.

    Inputs are projected head tensors; convolution, gates and output projection
    belong to the enclosing Qwen3.5 layer and are not implemented here.
    """
    if (query.ndim != 4 or query.shape != key.shape or value.ndim != 4
            or query.shape[:2] != value.shape[:2]
            or value.shape[2] % key.shape[2]
            or decay_log.shape != value.shape[:3]
            or beta.shape != value.shape[:3]
            or query.shape[1] < 1):
        raise ValueError("gated delta head shapes are invalid")
    batch, _, value_heads, value_width = value.shape
    key_width = key.shape[-1]
    expected_state = (batch, value_heads, key_width, value_width)
    if state is not None and tuple(state.shape) != expected_state:
        raise ValueError("gated delta recurrent state shape mismatch")
    groups = value_heads // key.shape[2]
    q = query.float().repeat_interleave(groups, dim=2)
    k = key.float().repeat_interleave(groups, dim=2)
    if normalize_qk:
        q = F.normalize(q, dim=-1, eps=1e-6)
        k = F.normalize(k, dim=-1, eps=1e-6)
    q = q / math.sqrt(key_width)
    current = (torch.zeros(expected_state, dtype=torch.float32, device=query.device)
               if state is None else state.float().clone())
    outputs = []
    for index in range(query.shape[1]):
        q_t, k_t, v_t = q[:, index], k[:, index], value[:, index].float()
        current = current * decay_log[:, index].float().exp()[..., None, None]
        remembered = (current * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - remembered) * beta[:, index].float().unsqueeze(-1)
        current = current + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((current * q_t.unsqueeze(-1)).sum(dim=-2))
    return torch.stack(outputs, dim=1).to(query.dtype), current


def gated_delta_layer_cpu(hidden, weights, *, key_heads, key_width,
                          value_heads, value_width, conv_state=None,
                          recurrent_state=None, norm_eps=1e-6):
    """Tiny text linear-attention layer reference; weights use HF tensor names."""
    if hidden.ndim != 3 or hidden.shape[1] < 1:
        raise ValueError("Qwen3.5 hidden shape is invalid")
    width = hidden.shape[-1]
    if any(type(n) is not int or n < 1 for n in (key_heads, key_width, value_heads, value_width)):
        raise ValueError("Qwen3.5 head dimensions must be positive integers")
    key_size = key_heads * key_width
    value_size = value_heads * value_width
    shapes = {
        "in_proj_qkv.weight": (key_size * 2 + value_size, width),
        "in_proj_z.weight": (value_size, width),
        "in_proj_b.weight": (value_heads, width),
        "in_proj_a.weight": (value_heads, width),
        "out_proj.weight": (width, value_size),
        "norm.weight": (value_width,),
        "A_log": (value_heads,),
        "dt_bias": (value_heads,),
    }
    for name, shape in shapes.items():
        if name not in weights or tuple(weights[name].shape) != shape:
            raise ValueError("Qwen3.5 {} shape mismatch".format(name))
    conv_weight = weights.get("conv1d.weight")
    if (conv_weight is None or conv_weight.ndim != 3
            or conv_weight.shape[:2] != (key_size * 2 + value_size, 1)):
        raise ValueError("Qwen3.5 conv1d.weight shape mismatch")
    projected = F.linear(hidden, weights["in_proj_qkv.weight"])
    convolved, next_conv = causal_depthwise_conv_cpu(
        projected, conv_weight[:, 0], conv_state,
    )
    q, k, v = convolved.split((key_size, key_size, value_size), dim=-1)
    batch, tokens, _ = hidden.shape
    q = q.reshape(batch, tokens, key_heads, key_width)
    k = k.reshape(batch, tokens, key_heads, key_width)
    v = v.reshape(batch, tokens, value_heads, value_width)
    beta = F.linear(hidden, weights["in_proj_b.weight"]).sigmoid()
    a = F.linear(hidden, weights["in_proj_a.weight"])
    decay = -weights["A_log"].float().exp() * F.softplus(
        a.float() + weights["dt_bias"].float(),
    )
    heads, next_recurrent = gated_delta_recurrent_cpu(
        q, k, v, decay, beta, recurrent_state,
    )
    gate = F.linear(hidden, weights["in_proj_z.weight"]).reshape(
        batch, tokens, value_heads, value_width,
    )
    normalized = heads.float() * torch.rsqrt(
        heads.float().square().mean(dim=-1, keepdim=True) + norm_eps,
    )
    normalized = normalized * weights["norm.weight"].float() * F.silu(gate.float())
    output = F.linear(normalized.reshape(batch, tokens, value_size).to(hidden.dtype),
                      weights["out_proj.weight"])
    return output, (next_conv, next_recurrent)
