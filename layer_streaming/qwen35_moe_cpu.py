"""Tiny CPU reference for Qwen3.5 packed routed and shared experts."""

import torch
import torch.nn.functional as F


def qwen35_packed_moe_cpu(hidden, weights, top_k):
    """Route each token, then combine normalized Top-K and gated shared output."""
    if hidden.ndim != 2 or hidden.shape[-1] < 1:
        raise ValueError("Qwen3.5 hidden shape is invalid")
    width = hidden.shape[-1]
    gate = weights["mlp.gate.weight"]
    packed = weights["mlp.experts.gate_up_proj"]
    down = weights["mlp.experts.down_proj"]
    experts = gate.shape[0] if gate.ndim == 2 else 0
    if (hidden.ndim != 2 or gate.ndim != 2 or gate.shape[1] != width
            or packed.ndim != 3 or packed.shape[0] != experts
            or packed.shape[2] != width or packed.shape[1] % 2
            or tuple(down.shape) != (experts, width, packed.shape[1] // 2)
            or packed.shape[1] < 2 or type(top_k) is not int or not 1 <= top_k <= experts):
        raise ValueError("Qwen3.5 packed expert shape or top-k is invalid")
    shared_gate = weights["mlp.shared_expert.gate_proj.weight"]
    shared_up = weights["mlp.shared_expert.up_proj.weight"]
    shared_down = weights["mlp.shared_expert.down_proj.weight"]
    shared_width = shared_gate.shape[0] if shared_gate.ndim == 2 else 0
    if (shared_width < 1 or tuple(shared_gate.shape) != (shared_width, width)
            or tuple(shared_up.shape) != (shared_width, width)
            or tuple(shared_down.shape) != (width, shared_width)
            or tuple(weights["mlp.shared_expert_gate.weight"].shape) != (1, width)):
        raise ValueError("Qwen3.5 shared expert shape is invalid")
    logits = F.linear(hidden.float(), gate.float())
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite router logits")
    probs = F.softmax(logits, dim=-1)
    scores, indices = probs.topk(top_k, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    result = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in range(experts):
        token, slot = torch.where(indices == expert)
        if token.numel() == 0:
            continue
        expert_gate, expert_up = F.linear(
            hidden[token].float(), packed[expert].float(),
        ).chunk(2, dim=-1)
        value = F.linear(F.silu(expert_gate) * expert_up, down[expert].float())
        result.index_add_(0, token, value * scores[token, slot, None])
    shared = F.linear(
        F.silu(F.linear(hidden.float(), shared_gate.float()))
        * F.linear(hidden.float(), shared_up.float()), shared_down.float(),
    )
    result += shared * torch.sigmoid(F.linear(
        hidden.float(), weights["mlp.shared_expert_gate.weight"].float(),
    ))
    return result.to(hidden.dtype)
