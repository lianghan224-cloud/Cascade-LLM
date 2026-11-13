"""CPU tensor-parallel matrix and KV-head shard contracts."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .backends import pack_int4, unpack_int4
from .specs import WeightSpec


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


def tensor_parallel_linear_gloo(hidden, weight_shard, shard, *, group=None):
    """CPU Gloo reference: gather output shards or reduce input shards."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_backend(group) != "gloo":
        raise RuntimeError("TP reference requires an initialized Gloo group")
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    if (shard.rank != rank or shard.axis not in {0, 1}
            or shard.stop <= shard.start or weight_shard.ndim != 2
            or weight_shard.shape[shard.axis] != shard.stop - shard.start
            or shard.start != rank * (shard.stop - shard.start)):
        raise ValueError("TP shard does not match local rank or slice")
    if shard.axis == 0:
        local = F.linear(hidden, weight_shard).contiguous()
        parts = [torch.empty_like(local) for _ in range(size)]
        dist.all_gather(parts, local, group=group)
        return torch.cat(parts, dim=-1)
    if hidden.shape[-1] < shard.stop:
        raise ValueError("TP input does not cover local shard")
    result = F.linear(hidden[..., shard.start:shard.stop], weight_shard).contiguous()
    dist.all_reduce(result, group=group)
    return result


def shard_canonical_int4_cpu(spec, packed, scale, shard):
    """Repack a canonical symmetric INT4 shard and slice its scale groups."""
    quant = spec.quantization
    if (quant is None or quant.bits != 4 or quant.scheme != "symmetric"
            or quant.granularity != "per_group" or quant.axis != 1):
        raise ValueError("TP INT4 shard requires symmetric axis-1 groups")
    if packed.dtype != torch.uint8 or tuple(packed.shape) != spec.storage_shape:
        raise ValueError("TP packed weight shape or dtype mismatch")
    if tuple(scale.shape) != quant.scale_shape(spec.logical_shape):
        raise ValueError("TP scale shape mismatch")
    if shard.weight_name != spec.name or shard.axis not in {0, 1}:
        raise ValueError("TP shard does not match weight")
    if (shard.start < 0 or shard.stop > spec.logical_shape[shard.axis]
            or shard.start >= shard.stop or
            (shard.axis == 1 and
             (shard.start % quant.group_size or shard.stop % quant.group_size))):
        raise ValueError("TP INT4 shard crosses weight or quantization group boundary")
    index = (slice(shard.start, shard.stop), slice(None)) if shard.axis == 0 else (
        slice(None), slice(shard.start, shard.stop))
    logical = unpack_int4(packed, spec.logical_numel).reshape(spec.logical_shape)
    sliced = logical[index].contiguous()
    sliced_spec = WeightSpec.quantized(
        spec.name, sliced.shape, quant, spec.compute_dtype, spec.role,
    )
    if shard.axis == 0:
        sliced_scale = scale[shard.start:shard.stop]
    else:
        group = quant.group_size
        sliced_scale = scale[:, shard.start // group:shard.stop // group]
    return sliced_spec, pack_int4(sliced), sliced_scale.contiguous()
