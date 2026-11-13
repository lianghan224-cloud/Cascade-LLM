"""Topology coordinates and ownership for CPU parallel planning."""

from dataclasses import dataclass

from .expert_parallel import expert_owners


@dataclass(frozen=True)
class ParallelRank:
    rank: int
    device: str
    dp: int
    pp: int
    ep: int
    tp: int
    layer_ids: tuple
    expert_ids: tuple


def plan_parallel_grid(plan, devices, *, dp=1, pp=1, ep=1, tp=1,
                       num_experts=None):
    """Assign every device a DP×PP×EP×TP coordinate and logical owners."""
    dimensions = tuple(int(value) for value in (dp, pp, ep, tp))
    if any(value < 1 for value in dimensions):
        raise ValueError("parallel dimensions must be positive")
    dp, pp, ep, tp = dimensions
    devices = tuple(str(device) for device in devices)
    if len(devices) != dp * pp * ep * tp or len(set(devices)) != len(devices):
        raise ValueError("device count or uniqueness does not match DP×PP×EP×TP")
    layers = plan.geometry.num_hidden_layers
    if pp > layers:
        raise ValueError("PP stages cannot exceed layer count")
    if num_experts is None:
        if ep != 1:
            raise ValueError("EP requires num_experts")
        owners = ()
    else:
        owners = expert_owners(num_experts, ep)
    result = []
    for data in range(dp):
        for stage in range(pp):
            start = stage * (layers // pp) + min(stage, layers % pp)
            stop = start + layers // pp + (stage < layers % pp)
            for expert_rank in range(ep):
                for tensor_rank in range(tp):
                    rank = len(result)
                    result.append(ParallelRank(
                        rank, devices[rank], data, stage, expert_rank, tensor_rank,
                        tuple(range(start, stop)),
                        tuple(index for index, owner in enumerate(owners)
                              if owner == expert_rank),
                    ))
    return tuple(result)
