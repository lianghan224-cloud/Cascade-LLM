"""CPU-only pipeline ownership and rank budgets for a full execution plan."""

from dataclasses import dataclass, replace
import re
from threading import Condition
from time import monotonic, perf_counter

from safetensors import safe_open
import torch

from .checkpoint import CheckpointManifest
from .execution_plan import _build_region_layout
from .specs import align_up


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


def plan_pipeline_ranks(plan, devices, layer_counts=None):
    """Partition global layers; first rank owns embedding, last owns LM head."""
    devices = tuple(str(device) for device in devices)
    layers = plan.geometry.num_hidden_layers
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("pipeline devices must be nonempty and unique")
    if len(devices) > layers:
        raise ValueError("pipeline ranks cannot exceed layer count")
    if layer_counts is not None:
        layer_counts = tuple(int(item) for item in layer_counts)
        if (len(layer_counts) != len(devices) or any(item < 1 for item in layer_counts)
                or sum(layer_counts) != layers):
            raise ValueError("pipeline layer counts must be positive and sum to model layers")
    else:
        layer_counts = tuple(
            layers // len(devices) + (rank < layers % len(devices))
            for rank in range(len(devices))
        )
    spans = []
    start = 0
    for count in layer_counts:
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


def slice_pipeline_execution_plan(plan, rank):
    """Rebase a rank's host and resident arenas without changing global layer IDs."""
    names = set(rank.weight_names)
    specs = tuple(spec for name, spec in plan.weights.items() if name in names)
    if not specs:
        raise ValueError("pipeline rank has no weights")
    offsets, regions = _build_region_layout(specs)
    aliases = {name: target for name, target in plan.aliases.items() if name in names}
    if any(target not in names for target in aliases.values()):
        raise ValueError("pipeline rank is missing an aliased weight source")
    units = tuple(replace(unit, tensors=tuple(
        replace(tensor, host_offset=offsets[tensor.weight_name])
        for tensor in unit.tensors
    )) for unit in plan.units if rank.layer_start <= unit.layer_id < rank.layer_stop)
    resident = []
    cursor = 0
    for tensor in plan.resident:
        if tensor.weight_name in names:
            cursor = align_up(cursor, plan.weights[tensor.weight_name].alignment)
            resident.append(replace(tensor, host_offset=offsets[tensor.weight_name],
                                    device_offset=cursor))
            cursor += tensor.storage_bytes
    return replace(
        plan, weights={spec.name: spec for spec in specs}, regions=regions,
        host_offsets=offsets, units=units, resident=tuple(resident), aliases=aliases,
        slot_bytes=max(
            max((unit.transfer_bytes for unit in units), default=0),
            plan.vocab.chunk_bytes if (plan.vocab.stream_lm_head
                                       and plan.vocab.lm_head_name in names) else 0,
        ),
        workspace_bytes=max((unit.workspace_bytes for unit in units), default=0),
    )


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


def load_rank_host_arena(checkpoint, plan, rank, *, pinned=False):
    """Fill only this rank's validated physical tensors into one CPU arena."""
    started = perf_counter()
    arena = torch.empty(rank.host_weight_bytes, dtype=torch.uint8,
                        pin_memory=pinned)
    allocation_seconds = perf_counter() - started
    started = perf_counter()
    manifest = CheckpointManifest.from_path(checkpoint)
    names = [name for name in rank.weight_names
             if plan.weights[name].alias_of is None]
    by_file = {}
    for name in names:
        physical = plan.source_name(name)
        by_file.setdefault(manifest.tensors[physical].file, []).append(name)
    views = {}
    offset = 0
    for filename, file_names in by_file.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name in file_names:
                tensor = source.get_tensor(plan.source_name(name))
                size = tensor.numel() * tensor.element_size()
                view = arena[offset:offset + size].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor)
                views[name] = view
                offset += size
    if offset != arena.numel():
        raise ValueError("rank host arena fill does not match planned bytes")
    return arena, views, allocation_seconds, perf_counter() - started


class PipelineStepCoordinator:
    """Validate ordered rank handoff without assuming a device transport."""

    def __init__(self, rank_count, microbatch_count):
        if rank_count < 1 or microbatch_count < 1:
            raise ValueError("rank and microbatch counts must be positive")
        self.rank_count = int(rank_count)
        self.microbatch_count = int(microbatch_count)
        self.condition = Condition()
        self.expected = (0, 0, 0)
        self.shape = None
        self.failure = None

    def submit(self, *, rank, step, microbatch, shape, timeout_seconds=1.0):
        key = (int(step), int(microbatch), int(rank))
        shape = tuple(int(value) for value in shape)
        if not 0 <= rank < self.rank_count:
            raise ValueError("rank is outside pipeline")
        if not 0 <= microbatch < self.microbatch_count:
            raise ValueError("microbatch is outside step")
        if len(shape) != 3 or shape[0] < 0 or any(value <= 0 for value in shape[1:]):
            raise ValueError("pipeline activation shape must be [batch, tokens, hidden]")
        deadline = monotonic() + float(timeout_seconds)
        with self.condition:
            while key > self.expected and self.failure is None:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("pipeline handoff timed out waiting for {}".format(self.expected))
                self.condition.wait(remaining)
            if self.failure is not None:
                raise RuntimeError("pipeline step aborted") from self.failure
            if key < self.expected:
                raise ValueError("duplicate or out-of-order pipeline submission {}".format(key))
            if rank == 0:
                self.shape = shape
            elif shape != self.shape:
                raise ValueError("pipeline activation shape changed across ranks")
            if rank + 1 < self.rank_count:
                self.expected = (step, microbatch, rank + 1)
            elif microbatch + 1 < self.microbatch_count:
                self.expected = (step, microbatch + 1, 0)
                self.shape = None
            else:
                self.expected = (step + 1, 0, 0)
                self.shape = None
            self.condition.notify_all()

    def abort(self, error):
        with self.condition:
            self.failure = error
            self.condition.notify_all()


class LocalLayerKVCache:
    """Translate global layer IDs to a rank-local RequestKVCacheV1."""

    def __init__(self, cache, rank):
        self.cache = cache
        self.start = rank.layer_start
        self.stop = rank.layer_stop

    def _local(self, layer_index):
        if not self.start <= layer_index < self.stop:
            raise ValueError("layer is not owned by this pipeline rank")
        return layer_index - self.start

    def sequence_length(self):
        return self.cache.sequence_length()

    @property
    def states(self):
        return self.cache.states

    def set_work_item(self, query_lengths):
        self.cache.set_work_item(query_lengths)
        return self

    def append_only(self, layer_index, key, value):
        return self.cache.append_only(self._local(layer_index), key, value)

    def attend(self, layer_index, query, **kwargs):
        return self.cache.attend(self._local(layer_index), query, **kwargs)

    def close(self):
        self.cache.close()


@dataclass(frozen=True)
class PipelineHandoff:
    """Complete state required by the next rank after a layer boundary."""

    hidden_states: torch.Tensor
    position_ids: torch.Tensor
    output_positions: object
    request_ids: tuple


def pack_pipeline_handoff(state, request_ids):
    hidden = state.hidden_states
    positions = state.position_ids
    request_ids = tuple(request_ids)
    if state.layer_values or state.logits is not None:
        raise ValueError("pipeline handoff requires a completed layer boundary")
    packed = state.output_positions is not None
    if (hidden.ndim != 3 or hidden.shape[0] != (1 if packed else len(request_ids))
            or not request_ids or len(set(request_ids)) != len(request_ids)
            or not hidden.is_floating_point() or positions.device != hidden.device
            or positions.dtype != torch.long or positions.shape not in {
                hidden.shape[:2], (1, hidden.shape[1])
            }):
        raise ValueError("pipeline handoff has invalid activation or positions")
    output_positions = state.output_positions
    if output_positions is not None and (
        output_positions.dtype != torch.long or output_positions.ndim != 1
        or output_positions.numel() != len(request_ids)
        or output_positions.device != hidden.device
        or int(output_positions[-1]) != hidden.shape[1] - 1
        or (output_positions < 0).any()
        or (output_positions >= hidden.shape[1]).any()
        or (output_positions[1:] <= output_positions[:-1]).any()
    ):
        raise ValueError("pipeline handoff has invalid output positions")
    return PipelineHandoff(
        hidden.clone(), positions.clone(),
        None if output_positions is None else output_positions.clone(),
        request_ids,
    )


def unpack_pipeline_handoff(handoff, request_ids):
    if tuple(request_ids) != handoff.request_ids:
        raise ValueError("pipeline handoff request order changed")
    from .dense_state import DenseExecutionState

    return DenseExecutionState(
        handoff.hidden_states.clone(), handoff.position_ids.clone(),
        None if handoff.output_positions is None else handoff.output_positions.clone(),
    )


def send_pipeline_handoff(transport, edge, handoff, *, step, microbatch):
    """Send a standard PP handoff as hidden and position Gloo frames."""
    from .cross_node import ActivationMessage

    packed = handoff.output_positions is not None
    sequence = transport.next_send[edge]
    positions = (handoff.position_ids if packed else handoff.position_ids.expand(
        len(handoff.request_ids), -1,
    )).contiguous()
    transport.send(edge, ActivationMessage(
        step, microbatch, sequence, handoff.request_ids,
        handoff.hidden_states, packed,
    ))
    transport.send(edge, ActivationMessage(
        step, microbatch, sequence + 1, handoff.request_ids, positions, packed,
    ))
    if packed:
        transport.send(edge, ActivationMessage(
            step, microbatch, sequence + 2, handoff.request_ids,
            handoff.output_positions[:, None],
        ))


def receive_pipeline_handoff(transport, edge, *, step, microbatch):
    """Publish a handoff only after both frames pass shape/order checks."""
    hidden = transport.receive(edge, step=step, microbatch=microbatch)
    if not hidden.request_ids and not hidden.packed:
        raise RuntimeError("PP source stage failed")
    positions = transport.receive(edge, step=step, microbatch=microbatch)
    if (hidden.payload.ndim != 3 or not hidden.payload.is_floating_point()
            or len(set(hidden.request_ids)) != len(hidden.request_ids)
            or hidden.request_ids != positions.request_ids
            or hidden.packed != positions.packed
            or positions.payload.dtype != torch.long
            or positions.payload.shape != hidden.payload.shape[:2]
            or positions.sequence != hidden.sequence + 1):
        raise ValueError("pipeline handoff frames disagree")
    output_positions = None
    if hidden.packed:
        selected = transport.receive(edge, step=step, microbatch=microbatch)
        if (selected.packed or selected.request_ids != hidden.request_ids
                or selected.sequence != positions.sequence + 1
                or selected.payload.dtype != torch.long
                or selected.payload.shape != (len(hidden.request_ids), 1)):
            raise ValueError("pipeline output position frame disagrees")
        output_positions = selected.payload[:, 0]
        if (int(output_positions[-1]) != hidden.payload.shape[1] - 1
                or (output_positions < 0).any()
                or (output_positions >= hidden.payload.shape[1]).any()
                or (output_positions[1:] <= output_positions[:-1]).any()):
            raise ValueError("pipeline output positions are invalid")
    return PipelineHandoff(
        hidden.payload, positions.payload, output_positions, hidden.request_ids,
    )


def run_rank_cpu_stage(rank, plan, executor, weights, *, state=None, input_ids=None,
                       position_ids=None, output_positions=None, runtime=None):
    """Run a rank's global layer units through CPU reference or rank-local slots."""
    if rank.rank == 0:
        if state is not None or input_ids is None:
            raise ValueError("first pipeline rank requires input IDs")
        state = executor.begin(input_ids, position_ids=position_ids,
                               output_positions=output_positions)
    elif (state is None or input_ids is not None or position_ids is not None
          or output_positions is not None):
        raise ValueError("later pipeline ranks require activation state")
    if state.layer_values:
        raise ValueError("pipeline handoff cannot contain partial layer state")
    if state.hidden_states.shape[-1] != plan.geometry.hidden_size:
        raise ValueError("pipeline activation hidden width mismatch")
    if runtime is not None:
        state = runtime.run(executor, state)
    else:
        for unit in plan.units:
            if rank.layer_start <= unit.layer_id < rank.layer_stop:
                state = executor(unit, weights, state)
    if state.layer_values:
        raise ValueError("pipeline rank ended within a layer")
    return executor.finish(state) if rank.layer_stop == plan.geometry.num_hidden_layers else state
