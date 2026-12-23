"""CPU reference for DeepSeek V2-Lite and V3 expert selection."""

import torch
import torch.nn.functional as F

from .advanced_preflight import _value, advanced_model_requirements
from .moe.routing import RoutingResult


def route_deepseek_cpu(hidden, weight, config, correction_bias=None):
    """Compute router IDs and weights; this does not enable model execution."""
    model_type = _value(config, "model_type")
    if model_type not in {"deepseek_v2", "deepseek_v3"}:
        raise ValueError("DeepSeek router requires V2 or V3 config")
    advanced_model_requirements(config)
    experts = _value(config, "n_routed_experts")
    top_k = _value(config, "num_experts_per_tok")
    groups = _value(config, "n_group", 1)
    selected_groups = _value(config, "topk_group", 1)
    method = _value(config, "topk_method", "greedy")
    scoring = _value(config, "scoring_func", "softmax")
    missing = object()
    normalized = _value(config, "norm_topk_prob", missing)
    if normalized is not missing and type(normalized) is not bool:
        raise ValueError("norm_topk_prob must be a boolean")
    if (hidden.ndim != 2 or type(groups) is not int or groups <= 0
            or type(selected_groups) is not int or selected_groups <= 0
            or hidden.shape[-1] != _value(config, "hidden_size", hidden.shape[-1])
            or weight.shape != (experts, hidden.shape[-1])
            or top_k > experts or experts % groups or selected_groups > groups
            or top_k > selected_groups * (experts // groups)):
        raise ValueError("DeepSeek router shape or group capacity is invalid")
    if model_type == "deepseek_v2" and (method, scoring) != ("greedy", "softmax"):
        raise ValueError("V2-Lite router requires greedy softmax")
    if model_type == "deepseek_v3" and (method, scoring) != ("noaux_tc", "sigmoid"):
        raise ValueError("V3 router requires noaux_tc sigmoid")
    logits = F.linear(hidden.float(), weight.float())
    scores = logits.softmax(dim=-1) if scoring == "softmax" else logits.sigmoid()
    choice = scores
    if model_type == "deepseek_v3":
        if (correction_bias is None or correction_bias.shape != (experts,)
                or experts // groups < 2):
            raise ValueError("V3 router requires per-expert correction bias")
        choice = scores + correction_bias.float()
        group_scores = choice.reshape(-1, groups, experts // groups).topk(
            2, dim=-1
        ).values.sum(dim=-1)
        chosen_groups = group_scores.topk(selected_groups, dim=-1).indices
        mask = torch.zeros_like(group_scores, dtype=torch.bool)
        mask.scatter_(1, chosen_groups, True)
        choice = choice.masked_fill(
            ~mask.repeat_interleave(experts // groups, dim=-1), float("-inf")
        )
    elif correction_bias is not None:
        raise ValueError("V2-Lite router has no correction bias")
    indices = choice.topk(top_k, dim=-1, sorted=False).indices
    values = scores.gather(1, indices)
    if model_type == "deepseek_v3":
        # Bias affects expert selection, never the actual reduction coefficients.
        if normalized is not False:
            values = values / (values.sum(dim=-1, keepdim=True) + 1e-20)
        values = values * float(_value(config, "routed_scaling_factor", 1.0))
    elif top_k > 1 and normalized is True:
        values = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    else:
        values = values * float(_value(config, "routed_scaling_factor", 1.0))
    return RoutingResult(indices, values, logits)
