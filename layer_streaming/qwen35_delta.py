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
