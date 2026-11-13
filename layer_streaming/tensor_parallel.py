"""CPU tensor-parallel matrix and KV-head shard contracts."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


_OUTPUT_SHARDED = {"attention_q", "attention_k", "attention_v", "mlp_gate", "mlp_up"}
_INPUT_SHARDED = {"attention_o", "mlp_down"}


@dataclass(frozen=True)
class TensorParallelShard:
    weight_name: str
    rank: int
    axis: int
    start: int
    stop: int


def plan_tensor_parallel_shards(plan, tp_size):
    tp_size = int(tp_size)
    if tp_size < 1:
        raise ValueError("TP size must be positive")
    geometry = plan.geometry
    if (geometry.num_attention_heads % tp_size
            or geometry.num_key_value_heads % tp_size):
        raise ValueError("TP size must divide query and KV head counts")
    result = {rank: [] for rank in range(tp_size)}
    for spec in plan.weights.values():
        if spec.role in _OUTPUT_SHARDED:
            axis = 0
        elif spec.role in _INPUT_SHARDED:
            axis = 1
        else:
            continue
        length = spec.logical_shape[axis]
        if length % tp_size:
            raise ValueError("{} dimension is not TP-divisible".format(spec.name))
        width = length // tp_size
        quant = spec.quantization
        if (quant is not None and quant.granularity == "per_group"
                and axis == quant.axis and width % quant.group_size):
            raise ValueError("{} TP split crosses quantization groups".format(spec.name))
        for rank in range(tp_size):
            result[rank].append(TensorParallelShard(
                spec.name, rank, axis, rank * width, (rank + 1) * width,
            ))
    return {rank: tuple(shards) for rank, shards in result.items()}


def tensor_parallel_linear_cpu(hidden, weight, shards):
    """Reference concat for output splits and sum for input splits."""
    shards = tuple(sorted(shards, key=lambda item: item.start))
    if not shards or any(shard.weight_name != shards[0].weight_name
                         or shard.axis != shards[0].axis for shard in shards):
        raise ValueError("TP linear shards must describe one matrix")
    if sorted((item.start, item.stop) for item in shards) != [
        (index * (shards[0].stop - shards[0].start),
         (index + 1) * (shards[0].stop - shards[0].start))
        for index in range(len(shards))
    ]:
        raise ValueError("TP shards must cover a contiguous matrix dimension")
    if shards[-1].stop != weight.shape[shards[0].axis]:
        raise ValueError("TP shards do not cover the whole matrix")
    if shards[0].axis == 0:
        parts = [F.linear(hidden, weight[item.start:item.stop]) for item in shards]
        return torch.cat(parts, dim=-1)
    parts = [F.linear(hidden[..., item.start:item.stop],
                      weight[:, item.start:item.stop]) for item in shards]
    return torch.stack(parts).sum(dim=0)
