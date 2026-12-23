"""CPU ownership and transaction contract for hybrid attention state."""

from dataclasses import dataclass

import torch

from .advanced_preflight import _value
from .model_registry import registered_family, resolve_model


@dataclass(frozen=True)
class HybridLayerOwner:
    layer_id: int
    rank: int
    state_kind: str


def plan_hybrid_state_owners(config, ranks):
    """Project a registered metadata-only state layout onto explicit PP ranks."""
    family = registered_family(_value(config, "model_type"))
    if family is None or not callable(family.hybrid_owner_layout) or not callable(family.requirements):
        raise ValueError("no registered hybrid state owner layout for this config")
    if resolve_model(config).family is not family:
        raise ValueError("hybrid state family changed")
    family.requirements(config)
    states = family.hybrid_owner_layout(config)
    if type(states) is not tuple or not states or any(k not in ("recurrent","kv") for k in states):
        raise ValueError("unsupported hybrid state owner layout")
    ranks = tuple(ranks)
    owners = []
    for layer_id, kind in enumerate(states):
        matches = [rank.rank for rank in ranks
                   if rank.layer_start <= layer_id < rank.layer_stop]
        if len(matches) != 1:
            raise ValueError("hybrid layer {} must have one rank owner".format(layer_id))
        owners.append(HybridLayerOwner(
            layer_id, matches[0],
            kind,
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
