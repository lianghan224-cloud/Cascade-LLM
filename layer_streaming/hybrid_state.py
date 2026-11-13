"""CPU ownership and transaction contract for hybrid attention state."""

from dataclasses import dataclass

import torch

from .advanced_preflight import _value, advanced_model_requirements


@dataclass(frozen=True)
class HybridLayerOwner:
    layer_id: int
    rank: int
    state_kind: str


def plan_hybrid_state_owners(config, ranks):
    """Assign each Qwen3.5 text state to its pipeline layer owner."""
    if advanced_model_requirements(config) is None or not str(
        _value(config, "model_type", "")
    ).startswith("qwen3_5"):
        raise ValueError("hybrid state plan requires a Qwen3.5 config")
    text = _value(config, "text_config") or config
    layer_types = _value(text, "layer_types")
    ranks = tuple(ranks)
    owners = []
    for layer_id, kind in enumerate(layer_types):
        matches = [rank.rank for rank in ranks
                   if rank.layer_start <= layer_id < rank.layer_stop]
        if len(matches) != 1:
            raise ValueError("hybrid layer {} must have one rank owner".format(layer_id))
        owners.append(HybridLayerOwner(
            layer_id, matches[0],
            "recurrent" if kind == "linear_attention" else "kv",
        ))
    return tuple(owners)


class HybridRequestState:
    """Commit one complete step atomically; release all owned tensors on cancel."""

    def __init__(self, owners):
        self.owners = tuple(owners)
        if len({owner.layer_id for owner in self.owners}) != len(self.owners):
            raise ValueError("hybrid state has duplicate layer owners")
        self.values = {}
        self.step = 0
        self.closed = False

    def commit(self, step, updates):
        if self.closed:
            raise RuntimeError("hybrid request is closed")
        if step != self.step:
            raise ValueError("hybrid state step is out of order")
        if set(updates) != {owner.layer_id for owner in self.owners}:
            raise ValueError("hybrid state requires every owned layer")
        staged = {}
        for owner in self.owners:
            value = updates[owner.layer_id]
            if not isinstance(value, tuple) or len(value) != 2 or any(
                not isinstance(item, torch.Tensor) for item in value
            ):
                raise ValueError("hybrid state requires a tensor pair per layer")
            if owner.state_kind == "kv" and (
                any(item.ndim < 2 for item in value)
                or value[0].shape[-2] != value[1].shape[-2]
            ):
                raise ValueError("KV state requires matching sequence lengths")
            if owner.state_kind == "recurrent" and owner.layer_id in self.values:
                if any(new.shape != old.shape for new, old in zip(
                    value, self.values[owner.layer_id]
                )):
                    raise ValueError("recurrent state shape changed")
            if owner.state_kind == "kv" and owner.layer_id in self.values:
                if any(new.ndim != old.ndim or new.shape[:-2] != old.shape[:-2]
                       or new.shape[-1] != old.shape[-1]
                       or new.shape[-2] <= old.shape[-2]
                       for new, old in zip(value, self.values[owner.layer_id])):
                    raise ValueError("KV state did not grow")
            staged[owner.layer_id] = tuple(item.clone() for item in value)
        self.values = staged
        self.step += 1

    def close(self):
        self.values.clear()
        self.closed = True
