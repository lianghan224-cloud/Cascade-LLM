"""Runtime-only static Transformer placement plans.

The sidecar deliberately does not modify the frozen ExecutionPlan schema v1.
Only complete Dense layers may become resident. The legacy policy is a prefix.
"""

from dataclasses import dataclass
from typing import Tuple

from .execution_plan import ResidentTensor
from .specs import align_up


@dataclass(frozen=True)
class StaticTransformerPlacement:
    strategy: str
    budget_bytes: int
    resident_layer_ids: Tuple[int, ...]
    resident_unit_ids: Tuple[str, ...]
    streamed_unit_ids: Tuple[str, ...]
    resident_tensors: Tuple[ResidentTensor, ...]
    resident_weight_bytes: int
    streamed_weight_bytes: int
    resident_arena_bytes: int

    @property
    def resident_hit_ratio(self):
        total = self.resident_weight_bytes + self.streamed_weight_bytes
        return 0.0 if total == 0 else self.resident_weight_bytes / total

    def as_dict(self):
        return {
            "strategy": self.strategy,
            "budget_bytes": self.budget_bytes,
            "resident_layer_ids": list(self.resident_layer_ids),
            "resident_unit_ids": list(self.resident_unit_ids),
            "streamed_unit_ids": list(self.streamed_unit_ids),
            "resident_weight_bytes": self.resident_weight_bytes,
            "streamed_weight_bytes": self.streamed_weight_bytes,
            "resident_arena_bytes": self.resident_arena_bytes,
            "resident_hit_ratio": self.resident_hit_ratio,
        }


def build_static_transformer_placement(plan, budget_bytes=0, *, _owned_layers=None, _selected=None):
    """Select the largest complete prefix of layers within ``budget_bytes``."""

    budget_bytes = int(budget_bytes)
    if budget_bytes < 0:
        raise ValueError("GPU resident Transformer budget cannot be negative")
    units_by_layer = {}
    for unit in plan.units:
        units_by_layer.setdefault(int(unit.layer_id), []).append(unit)
    expected_layers = tuple(range(plan.geometry.num_hidden_layers)) if _owned_layers is None else _owned_layers
    if tuple(sorted(units_by_layer)) != expected_layers:
        raise ValueError("execution plan does not contain every Transformer layer")

    existing_names = {item.weight_name for item in plan.resident}
    cursor = int(plan.resident_bytes)
    selected_layers = []
    selected_units = []
    resident_tensors = []
    resident_storage_bytes = 0
    all_storage_names = {
        tensor.weight_name
        for unit in plan.units
        for tensor in unit.tensors
    }
    total_storage_bytes = sum(
        int(plan.weights[name].storage_nbytes) for name in all_storage_names
    )

    for layer_id in expected_layers:
        if _selected is not None and layer_id not in _selected:
            continue
        layer_units = tuple(units_by_layer[layer_id])
        layer_names = []
        seen = set(existing_names)
        for unit in layer_units:
            for tensor in unit.tensors:
                if tensor.weight_name not in seen:
                    seen.add(tensor.weight_name)
                    layer_names.append(tensor.weight_name)
        trial_cursor = cursor
        trial = []
        for name in layer_names:
            spec = plan.weights[name]
            trial_cursor = align_up(trial_cursor, spec.alignment)
            trial.append(
                ResidentTensor(
                    weight_name=name,
                    storage_region=next(
                        tensor.storage_region
                        for unit in layer_units
                        for tensor in unit.tensors
                        if tensor.weight_name == name
                    ),
                    host_offset=int(plan.host_offsets[name]),
                    storage_bytes=int(spec.storage_nbytes),
                    device_offset=trial_cursor,
                    backend=next(
                        (
                            tensor.backend
                            for unit in layer_units
                            for tensor in unit.tensors
                            if tensor.weight_name == name and tensor.backend
                        ),
                        "",
                    ),
                )
            )
            trial_cursor += int(spec.storage_nbytes)
        incremental_arena_bytes = trial_cursor - int(plan.resident_bytes)
        if incremental_arena_bytes > budget_bytes:
            break
        selected_layers.append(layer_id)
        selected_units.extend(unit.unit_id for unit in layer_units)
        resident_tensors.extend(trial)
        resident_storage_bytes += sum(item.storage_bytes for item in trial)
        cursor = trial_cursor
        existing_names.update(layer_names)

    selected_unit_ids = tuple(selected_units)
    selected_set = set(selected_unit_ids)
    return StaticTransformerPlacement(
        strategy=("pipeline_layer_set" if _selected is not None else
                  "prefix_complete_layers" if _owned_layers is None else "pipeline_global_prefix"),
        budget_bytes=budget_bytes,
        resident_layer_ids=tuple(selected_layers),
        resident_unit_ids=selected_unit_ids,
        streamed_unit_ids=tuple(
            unit.unit_id for unit in plan.units if unit.unit_id not in selected_set
        ),
        resident_tensors=tuple(resident_tensors),
        resident_weight_bytes=resident_storage_bytes,
        streamed_weight_bytes=total_storage_bytes - resident_storage_bytes,
        resident_arena_bytes=cursor,
    )


def _check_dense_layout(plan, owned_layers=None):
    """Validate the seven logical BF16 projections independently of placement."""
    from .dense_weight_layout import GROUPS, canonical, projection_slots
    from .execution_plan import _build_region_layout, storage_region_name
    g = plan.geometry
    groups = GROUPS[plan.granularity]
    specs = {op: (target, role, shape) for target, role, op, shape in projection_slots(g)}
    layers = tuple(range(g.num_hidden_layers)) if owned_layers is None else owned_layers
    if (not layers or layers[0] < 0 or layers[-1] >= g.num_hidden_layers
            or layers != tuple(range(layers[0], layers[-1] + 1))
            or len(plan.units) != len(layers) * len(groups)
            or len({u.unit_id for u in plan.units}) != len(plan.units)):
        raise ValueError("prefix placement needs all unique units of a single Dense rank")
    if any(w.quantization is not None or w.storage_dtype != "bfloat16"
           or w.compute_dtype != "bfloat16" or w.storage_shape != w.logical_shape
           for w in plan.weights.values()):
        raise ValueError("resident prefix requires native Dense BF16 weights")
    first, last = layers[0] == 0, layers[-1] + 1 == g.num_hidden_layers
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if g.tie_word_embeddings and last else {}
    if plan.aliases != aliases or {k: w.alias_of for k, w in plan.weights.items() if w.alias_of} != aliases:
        raise ValueError("invalid Dense weight alias")
    offsets, regions = _build_region_layout(tuple(plan.weights.values()))
    if offsets != plan.host_offsets or regions != plan.regions:
        raise ValueError("changed Dense host storage layout")
    resident = {w.name for w in plan.weights.values() if w.role == "norm"}
    if first and not plan.vocab.stream_embedding:
        resident.add(plan.vocab.embedding_name)
    if last and not plan.vocab.stream_lm_head:
        resident.add(aliases.get(plan.vocab.lm_head_name, plan.vocab.lm_head_name))
    if (len(resident) != len(plan.resident) or resident != {r.weight_name for r in plan.resident}
            or plan.vocab.embedding_name != "model.embed_tokens.weight"
            or plan.vocab.lm_head_name != "lm_head.weight"):
        raise ValueError("base resident tensors disagree with vocabulary and norms")
    cursor = 0
    for r in plan.resident:
        w = plan.weights[r.weight_name]
        if (r.storage_region != storage_region_name(w) or r.host_offset != offsets[w.name]
                or r.storage_bytes != w.storage_nbytes or r.device_offset != align_up(cursor, w.alignment)
                or r.alias_of is not None or r.backend):
            raise ValueError("invalid base resident tensor layout")
        cursor = r.device_offset + r.storage_bytes
    for index, unit in enumerate(plan.units):
        layer, i = divmod(index, len(groups))
        layer = layers[layer]
        op, members = groups[i]
        if (unit.layer_id != layer or unit.operation != op or len(unit.tensors) != len(members)
                or unit.unit_id != f"layer_{layer:04d}.{op}"):
            raise ValueError("incomplete or reordered Dense transfer group")
        cursor = 0
        for tensor, member in zip(unit.tensors, members):
            target, role, shape = specs[member]
            key = canonical(layer, target)
            w = plan.weights.get(key)
            if (w is None or w.name != key or w.role != role or w.logical_shape != shape
                    or tensor.weight_name != key or tensor.storage_region != storage_region_name(w)
                    or tensor.host_offset != offsets[key] or tensor.storage_bytes != w.storage_nbytes
                    or tensor.device_offset != align_up(cursor, w.alignment)
                    or tensor.backend != "bf16_linear" or tensor.quant_param_names):
                raise ValueError("Dense projection name, shape, backend or storage changed")
            cursor = tensor.device_offset + tensor.storage_bytes
        if unit.transfer_bytes != align_up(cursor, 256) or unit.transfer_bytes > plan.slot_bytes:
            raise ValueError("Dense transfer does not fit the declared slot")


def resident_selection(layers, prefix, ids=None):
    """Canonicalize once in global coordinates, including IDs outside the current stage."""
    if type(prefix) is not int or not 0 <= prefix <= layers:
        raise ValueError("invalid resident prefix layer count")
    if ids is None:
        return tuple(range(prefix))
    if (prefix or type(ids) not in (tuple,list) or any(type(i) is not int or not 0<=i<layers for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("expected a unique global layer selection without a nonzero prefix")
    return tuple(sorted(ids))


def build_rank_transformer_placement(plan, resident_prefix_layers=0, *, pipeline=False,
                                     resident_layer_ids=None):
    """Bind an exact whole-layer selection, never reduce the request to fit a cap.

    The rank plan, host storage, group order and slots (also used by the
    streamed vocabulary) are unchanged, even when all layers are resident.
    Zero preserves the historical all-streamed sidecar, including PP ranks.
    """
    n = resident_prefix_layers
    ids = resident_selection(plan.geometry.num_hidden_layers, n, resident_layer_ids)
    if type(pipeline) is not bool or (not pipeline and resident_layer_ids is not None):
        raise ValueError("invalid pipeline placement mode")
    owned = tuple(dict.fromkeys(unit.layer_id for unit in plan.units)) if pipeline else None
    if pipeline:
        _check_dense_layout(plan, owned)
    if not ids:
        return StaticTransformerPlacement(
            "rank_streamed", 0, (), (), tuple(u.unit_id for u in plan.units), (), 0,
            sum(u.transfer_bytes for u in plan.units), plan.resident_bytes)
    if not pipeline:
        _check_dense_layout(plan)
    cursor = plan.resident_bytes
    for unit in plan.units:
        if unit.layer_id not in ids:
            continue
        for item in unit.tensors:
            spec = plan.weights[item.weight_name]
            cursor = align_up(cursor, spec.alignment) + spec.storage_nbytes
    wanted = tuple(layer for layer in ids if not pipeline or layer in owned)
    placement = build_static_transformer_placement(plan, cursor - plan.resident_bytes, _owned_layers=owned,
        _selected=wanted if resident_layer_ids is not None else None)
    if (placement.resident_layer_ids != wanted or placement.resident_arena_bytes != cursor
            or placement.resident_unit_ids != tuple(u.unit_id for u in plan.units if u.layer_id in wanted)
            or placement.streamed_unit_ids != tuple(u.unit_id for u in plan.units if u.layer_id not in wanted)):
        raise ValueError("resident prefix and full Dense plan disagree")
    return placement


def check_transformer_placement(plan, placement):
    """Reject stale or forged sidecars before binding any resident views."""
    if type(placement) is not StaticTransformerPlacement:
        raise ValueError("expected an exact Transformer placement")
    if placement.strategy == "pipeline_layer_set":
        owned = tuple(dict.fromkeys(unit.layer_id for unit in plan.units))
        _check_dense_layout(plan, owned)
        layers = resident_selection(plan.geometry.num_hidden_layers, 0, placement.resident_layer_ids)
        expected = build_static_transformer_placement(plan, placement.budget_bytes,
                                                     _owned_layers=owned, _selected=layers)
        if (placement != expected or not set(layers)<=set(owned)
                or placement.budget_bytes != placement.resident_arena_bytes-plan.resident_bytes):
            raise ValueError("explicit rank placement differs from local resident layers")
        return
    if placement.strategy == "pipeline_global_prefix":
        owned = tuple(dict.fromkeys(unit.layer_id for unit in plan.units))
        _check_dense_layout(plan, owned)
        expected = build_static_transformer_placement(plan, placement.budget_bytes, _owned_layers=owned)
    else:
        expected = (build_rank_transformer_placement(plan) if placement.strategy == "rank_streamed"
                    else build_static_transformer_placement(plan, placement.budget_bytes))
    if (placement != expected
            or placement.resident_unit_ids + placement.streamed_unit_ids != tuple(u.unit_id for u in plan.units)):
        raise ValueError("Transformer placement is not the planned complete prefix")


def resident_runs(units, resident_ids):
    """Associate resident runs with their next transfer in model order.

    The copy queue only receives streamed units. The compute consumer executes
    each run before that unit, or after the last transfer for a resident tail.
    """
    wanted = set(resident_ids)
    before, run = {}, []
    for unit in units:
        if unit.unit_id in wanted:
            wanted.remove(unit.unit_id)
            run.append(unit)
        elif run:
            before[unit.unit_id] = tuple(run)
            run = []
    if wanted:
        raise ValueError("unknown unit in resident compute schedule")
    return before, tuple(run)
