"""Ordered pipeline ownership, local execution plans and layer boundaries."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from itertools import accumulate
import re
from threading import Condition
from time import monotonic, perf_counter

from safetensors import safe_open
import torch

from .checkpoint import CheckpointManifest
from .execution_plan import _build_region_layout
from .specs import align_up


_LAYER_NAME = re.compile(r"^model\.layers\.(\d+)\.")
_observed_attention_layer = ContextVar("pipeline_attention_layer", default=None)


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


def _resident_on_rank(plan, name, first, last):
    """Tied input and output consume the same physical name, possibly on different ranks."""
    vocab = plan.vocab
    if name != vocab.embedding_name:
        return True
    return ((first == 0 and not vocab.stream_embedding)
            or (last == plan.geometry.num_hidden_layers and not vocab.stream_lm_head
                and plan.aliases.get(vocab.lm_head_name) == name))


def _rank_weights(plan, first, last):
    names = set()
    for name, spec in plan.weights.items():
        match = _LAYER_NAME.match(name)
        if match:
            layer = int(match.group(1))
            if layer >= plan.geometry.num_hidden_layers:
                raise ValueError("weight {} has out-of-range layer".format(name))
            owned = first <= layer < last
        elif name == "model.embed_tokens.weight":
            owned = first == 0
        elif name in {"model.norm.weight", "lm_head.weight"}:
            owned = last == plan.geometry.num_hidden_layers
        else:
            raise ValueError("pipeline weight {} has no owner".format(name))
        if owned:
            names.add(name)
            if spec.alias_of is not None:
                if spec.alias_of not in plan.weights or plan.weights[spec.alias_of].alias_of is not None:
                    raise ValueError("pipeline weight alias has no physical source")
                names.add(spec.alias_of)
    return tuple(sorted(names))


def plan_pipeline_ranks(plan, devices, layer_counts=None):
    """Partition global layers; first rank owns embedding, last owns LM head."""
    devices = tuple(str(device) for device in devices)
    layers = plan.geometry.num_hidden_layers
    if (not devices or len(set(devices)) != len(devices)
            or any(not d.strip() or d != d.strip() for d in devices)):
        raise ValueError("pipeline devices must be nonempty and unique")
    if len(devices) > layers:
        raise ValueError("pipeline ranks cannot exceed layer count")
    if layer_counts is not None:
        layer_counts = tuple(layer_counts)
        if (len(layer_counts) != len(devices) or any(type(item) is not int or item < 1 for item in layer_counts)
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

    result = []
    for rank, (first, last) in enumerate(spans):
        names = _rank_weights(plan, first, last)
        physical = {name for name in names if plan.weights[name].alias_of is None}
        result.append(PipelineRank(
            rank=rank, device=devices[rank], layer_start=first,
            layer_stop=last, weight_names=tuple(sorted(names)),
            host_weight_bytes=sum(plan.weights[name].storage_nbytes
                                  for name in physical),
            resident_weight_bytes=sum(item.storage_bytes for item in plan.resident
                                      if item.weight_name in physical and
                                      _resident_on_rank(plan, item.weight_name, first, last)),
            streamed_bytes_per_token=sum(unit.transfer_bytes for unit in plan.units
                                         if first <= unit.layer_id < last),
        ))
    return tuple(result)


def validate_pipeline_ranks(plan, ranks):
    """Check the entire ordered partition including physical replicas and byte counts."""
    ranks = tuple(ranks)
    if any(type(r) is not PipelineRank or type(r.rank) is not int or
           type(r.layer_start) is not int or type(r.layer_stop) is not int for r in ranks):
        raise ValueError("invalid pipeline rank or layer index")
    expected = plan_pipeline_ranks(plan, (r.device for r in ranks),
                                   (r.layer_stop - r.layer_start for r in ranks))
    if ranks != expected:
        raise ValueError("rank order, layer coverage or weight ownership changed")
    return ranks


def slice_pipeline_execution_plan(plan, rank):
    """Rebase a rank's host and resident arenas without changing global layer IDs."""
    if (type(rank) is not PipelineRank or any(type(i) is not int for i in
            (rank.rank, rank.layer_start, rank.layer_stop))
            or not 0 <= rank.layer_start < rank.layer_stop <= plan.geometry.num_hidden_layers
            or not 0 <= rank.rank <= rank.layer_start or (rank.rank == 0) != (rank.layer_start == 0)
            or _rank_weights(plan, rank.layer_start, rank.layer_stop) != rank.weight_names):
        raise ValueError("pipeline rank has invalid layers or weight ownership")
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
        if (tensor.weight_name in names and
                _resident_on_rank(plan, tensor.weight_name, rank.layer_start, rank.layer_stop)):
            cursor = align_up(cursor, plan.weights[tensor.weight_name].alignment)
            resident.append(replace(tensor, host_offset=offsets[tensor.weight_name],
                                    device_offset=cursor))
            cursor += tensor.storage_bytes
    if (sum(s.storage_nbytes for s in specs if s.alias_of is None) != rank.host_weight_bytes
            or sum(t.storage_bytes for t in resident) != rank.resident_weight_bytes
            or sum(u.transfer_bytes for u in units) != rank.streamed_bytes_per_token):
        raise ValueError("pipeline rank byte accounting differs from its local plan")
    return replace(
        plan, weights={spec.name: spec for spec in specs}, regions=regions,
        host_offsets=offsets, units=units, resident=tuple(resident), aliases=aliases,
        source_names={name: source for name, source in plan.source_names.items() if name in names},
        slot_bytes=max(
            max((unit.transfer_bytes for unit in units), default=0),
            plan.vocab.chunk_bytes if (plan.vocab.stream_lm_head
                                       and plan.vocab.lm_head_name in names) else 0,
        ),
        workspace_bytes=max((unit.workspace_bytes for unit in units), default=0),
    )


def validate_pipeline_checkpoint(checkpoint, plan):
    """Read the complete index and weight headers without materializing other ranks."""
    plan.verify_checkpoint_binding(checkpoint)
    specs = plan.checkpoint_specs()
    aliases = {w.name: w.alias_of for w in specs if w.alias_of}
    manifest = CheckpointManifest.from_path(checkpoint, aliases=aliases)
    manifest.validate(specs, allow_extra=False, reject_extra_projection_bias=True).raise_for_error()
    return manifest


def load_rank_weight_tensors(checkpoint, plan, rank):
    """Validate the complete index, then read only this rank's physical tensors."""
    names = set(rank.weight_names)
    if not names <= set(plan.weights):
        raise ValueError("rank references weights outside execution plan")
    local = slice_pipeline_execution_plan(plan, rank)
    manifest = CheckpointManifest.from_path(checkpoint, aliases={
        s.name: s.alias_of for s in local.checkpoint_specs() if s.alias_of is not None})
    manifest.validate(
        local.checkpoint_specs(), allow_extra=True
    ).raise_for_error()
    by_file = {}
    for name in names:
        if plan.weights[name].alias_of is None:
            by_file.setdefault(manifest.tensors[plan.source_name(name)].file, []).append(name)
    tensors = {}
    for filename, file_names in by_file.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name in file_names:
                tensors[name] = source.get_tensor(plan.source_name(name))
    return tensors


def load_rank_host_arena(checkpoint, plan, rank, *, pinned=False):
    """Fill only this rank's validated physical tensors into one CPU arena."""
    local = slice_pipeline_execution_plan(plan, rank)
    physical_specs = local.checkpoint_specs()
    manifest = CheckpointManifest.from_path(checkpoint, aliases={
        s.name: s.alias_of for s in physical_specs if s.alias_of is not None})
    manifest.validate(physical_specs, allow_extra=True).raise_for_error()
    started = perf_counter()
    arena = torch.empty(rank.host_weight_bytes, dtype=torch.uint8,
                        pin_memory=pinned)
    allocation_seconds = perf_counter() - started
    started = perf_counter()
    # Keep projection groups adjacent even across shard boundaries. Storage
    # order is fixed by the plan, never by file iteration or lexical order.
    names = dict.fromkeys(t.weight_name for unit in local.units for t in unit.tensors)
    names.update((name, None) for name in rank.weight_names if plan.weights[name].alias_of is None)
    by_file = {}
    offset = 0
    for name in names:
        physical = plan.source_name(name)
        size = plan.weights[name].storage_nbytes
        by_file.setdefault(manifest.tensors[physical].file, []).append((name, offset, size))
        offset += size
    views = {}
    for filename, file_names in by_file.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name, start, size in file_names:
                tensor = source.get_tensor(plan.source_name(name))
                view = arena[start:start + size].view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor)
                views[name] = view
    for alias, target in local.aliases.items():
        views[alias] = views[target]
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
        if (isinstance(cache, LocalLayerKVCache) or type(rank.layer_start) is not int
                or type(rank.layer_stop) is not int or not 0 <= rank.layer_start < rank.layer_stop):
            raise ValueError("invalid or nested local layer translation")
        runtime = getattr(cache, "runtime", None)
        if runtime is not None and getattr(runtime, "layer_count", rank.layer_stop-rank.layer_start) != (
                rank.layer_stop-rank.layer_start):
            raise ValueError("KV layer count differs from the owned partition")
        self._cache, self._rank = cache, rank
        self.output_request_indices = getattr(cache, "output_request_indices", None)
        self.use_sdpa_projection = getattr(cache, "use_sdpa_projection", False)
        self._pipeline_head_rows = None

    @property
    def cache(self):
        return self._cache

    @property
    def start(self):
        return self._rank.layer_start

    @property
    def stop(self):
        return self._rank.layer_stop

    @property
    def runtime(self):
        return self.cache.runtime

    @property
    def supports_query_readiness(self):
        return getattr(self.cache, "supports_query_readiness", False)

    @property
    def query_lengths(self):
        return self.cache.query_lengths

    @property
    def work_item_meta(self):
        return getattr(self.cache, "work_item_meta", None)

    def check_partition(self):
        return self.cache.check_partition()

    def scheduled_step(self):
        return self.cache.scheduled_step()

    def create_work_positions(self, device):
        return self.cache.create_work_positions(device)

    def _local(self, layer_index):
        if type(layer_index) is not int or not self.start <= layer_index < self.stop:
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

    def append_only(self, layer_index, key, value, **kwargs):
        return self.cache.append_only(self._local(layer_index), key, value, **kwargs)

    def attend(self, layer_index, query, **kwargs):
        from . import diagnostic_taps
        local = self._local(layer_index)
        if not diagnostic_taps.enabled():
            return self.cache.attend(local, query, **kwargs)
        token = _observed_attention_layer.set(layer_index)
        try:
            return self.cache.attend(local, query, **kwargs)
        finally:
            _observed_attention_layer.reset(token)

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


def pipeline_head_selection(meta, head_rows):
    """Ordinary rows are an ordered subset of owner ends. Diagnostics may request all rows."""
    ends = tuple(n - 1 for n in accumulate(meta.query_lengths))
    rows = ends if head_rows is None else head_rows
    if (type(rows) is not tuple or any(type(r) is not int for r in rows)
            or any(a >= b for a, b in zip(rows, rows[1:]))):
        raise ValueError("pipeline head rows must be a strictly increasing tuple of indices")
    if rows == tuple(range(ends[-1]+1)):
        return rows, tuple(range(meta.width))
    by_row = {end: i for i, end in enumerate(ends)}
    if any(r not in by_row for r in rows) or (meta.phase == "decode" and rows != ends):
        raise ValueError("pipeline head rows differ from scheduled packed owners")
    return rows, tuple(by_row[r] for r in rows)


def _stage_meta(rank, plan, executor, weights, runtime, endpoints, head_rows):
    from .batch_schedule import WorkItemMeta
    from .kv.ragged_api import is_ragged_adapter
    cache = executor.kv_cache
    if type(cache) is LocalLayerKVCache and cache._rank != rank:
        raise ValueError("rank and local KV ownership differ")
    binding = getattr(runtime, "_pipeline_binding", None)
    if binding is not None:
        binding.verify_stage(rank, plan, executor, weights, runtime)
    meta = getattr(cache, "work_item_meta", None)
    if head_rows is None and binding is None and not getattr(cache, "use_sdpa_projection", False):
        return None
    if type(cache) is not LocalLayerKVCache or not is_ragged_adapter(cache) or type(meta) is not WorkItemMeta:
        raise ValueError("packed pipeline stage requires a local scheduled RaggedBatchKVCache")
    meta.check_live(cache.states)
    cache.scheduled_step()
    ends, owners = pipeline_head_selection(meta, None)
    if isinstance(endpoints, torch.Tensor):
        if endpoints.dtype != torch.long or endpoints.ndim != 1:
            raise ValueError("invalid packed endpoint tensor")
        endpoints = tuple(endpoints.tolist())
    if endpoints != ends:
        raise ValueError("packed input endpoints differ from scheduled owners")
    rows, output_owners = pipeline_head_selection(meta, head_rows)
    if binding is not None:
        binding.check_item(meta, cache)
    # Embedding must see all input endpoints even for a no-output Prefill.
    cache.output_request_indices = owners
    cache._pipeline_head_rows = None
    cache.use_sdpa_projection = True
    cache.cache.use_sdpa_projection = True
    return meta, rows, output_owners


def run_rank_cpu_stage(rank, plan, executor, weights, *, state=None, input_ids=None,
                       position_ids=None, output_positions=None, runtime=None, head_rows=None):
    """Run a rank's global layer units through CPU reference or rank-local slots."""
    from . import dense_fusion
    endpoints = output_positions if state is None else state.output_positions
    selection = _stage_meta(rank, plan, executor, weights, runtime, endpoints, head_rows)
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
    state._rank_start, state._rank_stop = rank.layer_start, rank.layer_stop
    if selection is not None:
        meta, rows, output_owners = selection
        if (state.hidden_states.shape[:2] != (1, sum(meta.query_lengths))
                or state.hidden_states.device != executor.kv_cache.runtime.device
                or state.hidden_states.dtype != executor.kv_cache.runtime.dtype):
            raise ValueError("packed activation differs from stage metadata, precision or device")
        executor.kv_cache.scheduled_step().check_positions(state.position_ids, state.hidden_states.device)
    if rank.rank and dense_fusion.selected():
        if selection is None or not executor._packed_compute():
            raise ValueError("pipeline fusion requires local packed work")
        state._dense_fusion = dense_fusion.current()
    if runtime is not None:
        state = runtime.run(executor, state)
    else:
        for unit in plan.units:
            if rank.layer_start <= unit.layer_id < rank.layer_stop:
                state = executor(unit, weights, state)
    if state.layer_values:
        raise ValueError("pipeline rank ended within a layer")
    if selection is not None:
        cache = executor.kv_cache
        cache.scheduled_step()
        if (cache.work_item_meta is not meta or any(s.pending_append is not None for s in cache.states)
                or tuple(s.sequence_length for s in cache.states) != meta.sequence_lengths):
            raise ValueError("local KV did not finish all scheduled layers")
    if rank.layer_stop != plan.geometry.num_hidden_layers:
        return state
    if selection is not None:
        cache.output_request_indices = output_owners
        cache._pipeline_head_rows = rows
        # The wire only carries endpoint metadata. Bind final rows to a
        # fresh, versioned tensor and to this stage's allocation generations.
        with torch.inference_mode(False):
            positions = torch.tensor(rows, dtype=torch.long, device=state.hidden_states.device)
        state.output_positions = positions
        if dense_fusion.enabled("final_head"):
            state._head_binding = (meta, positions, positions._version, rows)
    result = executor.finish(state)
    if selection is not None and hasattr(executor, "_pipeline_return_logits"):
        if not executor._pipeline_return_logits:
            result.logits = None
        else:
            if not rows:
                result.logits = torch.empty((1, 0, plan.geometry.vocab_size), dtype=torch.float32,
                                             device=state.hidden_states.device)
            if result.logits is None or result.logits.shape != (1, len(rows), plan.geometry.vocab_size):
                raise ValueError("pipeline diagnostic projection missing requested vocabulary rows")
    return result
