"""CPU projected-head reference for Qwen3.5 gated full attention."""

import math

import torch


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
