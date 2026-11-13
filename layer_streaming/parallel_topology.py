"""CPU-only pipeline ownership and rank budgets for a full execution plan."""

from dataclasses import dataclass
import re

from safetensors import safe_open

from .checkpoint import CheckpointManifest


_LAYER_NAME = re.compile(r"^model\.layers\.(\d+)\.")


@dataclass(frozen=True)
class PipelineRank:
    rank: int
    device: str
    layer_start: int
    layer_stop: int
    weight_names: tuple
    host_weight_bytes: int
    resident_weight_bytes: int
    streamed_bytes_per_token: int

    @property
    def kv_layer_ids(self):
        return tuple(range(self.layer_start, self.layer_stop))


def plan_pipeline_ranks(plan, devices):
    """Partition global layers; first rank owns embedding, last owns LM head."""
    devices = tuple(str(device) for device in devices)
    layers = plan.geometry.num_hidden_layers
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("pipeline devices must be nonempty and unique")
    if len(devices) > layers:
        raise ValueError("pipeline ranks cannot exceed layer count")
    spans = []
    start = 0
    for rank in range(len(devices)):
        count = layers // len(devices) + (rank < layers % len(devices))
        spans.append((start, start + count))
        start += count

    weights = [set() for _ in devices]
    for name, spec in plan.weights.items():
        match = _LAYER_NAME.match(name)
        if match:
            layer = int(match.group(1))
            if layer >= layers:
                raise ValueError("weight {} has out-of-range layer".format(name))
            owner = next(rank for rank, (first, last) in enumerate(spans)
                         if first <= layer < last)
        elif name == "model.embed_tokens.weight":
            owner = 0
        elif name in {"model.norm.weight", "lm_head.weight"}:
            owner = len(devices) - 1
        else:
            raise ValueError("pipeline weight {} has no owner".format(name))
        weights[owner].add(name)
        if spec.alias_of is not None:
            weights[owner].add(spec.alias_of)

    result = []
    for rank, ((first, last), names) in enumerate(zip(spans, weights)):
        physical = {name for name in names if plan.weights[name].alias_of is None}
        result.append(PipelineRank(
            rank=rank, device=devices[rank], layer_start=first,
            layer_stop=last, weight_names=tuple(sorted(names)),
            host_weight_bytes=sum(plan.weights[name].storage_nbytes
                                  for name in physical),
            resident_weight_bytes=sum(item.storage_bytes for item in plan.resident
                                      if item.weight_name in physical),
            streamed_bytes_per_token=sum(unit.transfer_bytes for unit in plan.units
                                         if first <= unit.layer_id < last),
        ))
    return tuple(result)


def load_rank_weight_tensors(checkpoint, plan, rank):
    """Validate the complete index, then read only this rank's physical tensors."""
    names = set(rank.weight_names)
    if not names <= set(plan.weights):
        raise ValueError("rank references weights outside execution plan")
    manifest = CheckpointManifest.from_path(checkpoint, aliases=plan.aliases)
    manifest.validate(
        (plan.weights[name] for name in names), allow_extra=True
    ).raise_for_error()
    by_file = {}
    for name in names:
        if plan.weights[name].alias_of is None:
            by_file.setdefault(manifest.tensors[name].file, []).append(name)
    tensors = {}
    for filename, file_names in by_file.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name in file_names:
                tensors[name] = source.get_tensor(name)
    return tensors
