"""CPU reference for routed and shared DeepSeek expert composition."""

import torch
import torch.nn.functional as F

from .advanced_preflight import _value, advanced_model_requirements
from .moe.dispatch import ExpertDispatcher


def _expert(hidden, matrices):
    gate, up, down = matrices
    return F.linear(F.silu(F.linear(hidden.float(), gate.float()))
                    * F.linear(hidden.float(), up.float()), down.float())


def compose_deepseek_moe_cpu(hidden, routing, routed_experts, shared_expert, config):
    """Combine exact routed Top-K output with the always-active shared MLP."""
    if _value(config, "model_type") not in {"deepseek_v2", "deepseek_v3"}:
        raise ValueError("DeepSeek MoE CPU reference requires V2 or V3")
    advanced_model_requirements(config)
    width = _value(config, "hidden_size")
    routed_count = _value(config, "n_routed_experts")
    intermediate = _value(config, "moe_intermediate_size")
    shared_count = _value(config, "n_shared_experts", 0)
    if (hidden.ndim != 2 or hidden.shape[-1] != width
            or routing.token_count != hidden.shape[0]
            or routing.top_k != _value(config, "num_experts_per_tok")
            or not isinstance(intermediate, int) or intermediate < 1
            or not isinstance(shared_count, int) or shared_count < 0):
        raise ValueError("DeepSeek MoE shape or config is invalid")
    for expert_id in range(routed_count):
        matrices = routed_experts.get(expert_id)
        if matrices is None or tuple(tensor.shape for tensor in matrices) != (
            (intermediate, width), (intermediate, width), (width, intermediate)
        ):
            raise ValueError("routed expert weight shape or ID mismatch")
    shared_width = shared_count * intermediate
    if shared_width:
        if shared_expert is None or tuple(tensor.shape for tensor in shared_expert) != (
            (shared_width, width), (shared_width, width), (width, shared_width)
        ):
            raise ValueError("shared expert weight shape mismatch")
    elif shared_expert is not None:
        raise ValueError("shared expert is not configured")
    dispatcher = ExpertDispatcher(routed_count)
    plan = dispatcher(routing)
    dispatched = dispatcher.dispatch_hidden(hidden, plan)
    outputs = torch.empty_like(dispatched, dtype=torch.float32)
    for assignment, expert_id in enumerate(plan.assignment_expert_ids.tolist()):
        outputs[assignment] = _expert(dispatched[assignment], routed_experts[expert_id])
    result = dispatcher.combine(outputs, plan, output_dtype=torch.float32)
    if shared_width:
        result = result + _expert(hidden, shared_expert)
    return result.to(hidden.dtype)
