"""Generic byte-slot runtime for dense, INT8, and packed INT4 weights."""

import uuid
import threading
import time

import torch

from .backends import backend_for_weight
from .pipeline import (
    DeviceLease,
    PipelineRuntimeCore,
    PreparedSource,
    ReadyTransfer,
)
from .placement import build_static_transformer_placement
from .specs import DTYPE_BYTES
from .transfer_accounting import WeightTransferLedger
from .timeline import analyze_copy_compute_timeline


_TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int8": torch.int8,
    "uint8": torch.uint8,
}

_STREAM_POOL_LOCK = threading.Lock()
_STREAM_PAIRS = {}
# Failed shutdown retains the last owner; close() can retry, or restart the process.
_QUARANTINED_WEIGHT_RUNTIMES = {}


def _shared_stream_pair(device):
    """Reuse native streams so cuBLAS workspaces do not grow per model load."""

    device = torch.device(device)
    key = device.index
    if key is None:
        key = torch.cuda.current_device()
    with _STREAM_POOL_LOCK:
        pair = _STREAM_PAIRS.get(key)
        if pair is None:
            with torch.cuda.device(device):
                pair = (
                    torch.cuda.Stream(device=device),
                    torch.cuda.Stream(device=device),
                )
            _STREAM_PAIRS[key] = pair
        return pair


class MixedResidentDeviceArena:
    def __init__(
        self,
        plan,
        store,
        device="cuda:0",
        transformer_placement=None,
    ):
        self.plan = plan
        self.store = store
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("resident device arena requires CUDA")
        self.transformer_placement = (
            transformer_placement
            or build_static_transformer_placement(plan, 0)
        )
        placements = tuple(plan.resident) + tuple(
            self.transformer_placement.resident_tensors
        )
        names = [item.weight_name for item in placements]
        if len(names) != len(set(names)):
            raise ValueError("resident placement contains duplicate weights")
        arena_bytes = max(
            (
                item.device_offset + item.storage_bytes
                for item in placements
            ),
            default=0,
        )
        self.arena = torch.empty(
            arena_bytes, dtype=torch.uint8, device=self.device
        )
        self.views = {}
        for item in placements:
            spec = plan.weights[item.weight_name]
            raw = self.arena[
                item.device_offset : item.device_offset + item.storage_bytes
            ]
            view = raw.view(_TORCH_DTYPES[spec.storage_dtype]).view(
                spec.storage_shape
            )
            source = store.view(item.weight_name)
            view.copy_(source, non_blocking=source.is_pinned())
            self.views[item.weight_name] = view
        for alias, target in plan.aliases.items():
            if target in self.views:
                self.views[alias] = self.views[target]
        torch.cuda.current_stream(self.device).synchronize()

    @property
    def nbytes(self):
        return 0 if self.arena is None else self.arena.numel()

    def __getitem__(self, name):
        return self.views[name]

    def raw_views(self, unit):
        return {
            tensor.weight_name: self.views[tensor.weight_name]
            for tensor in unit.tensors
        }

    def close(self):
        self.views = {}
        self.arena = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


class _BackendWeightViews:
    """Lazily dequantize into a slot-owned reusable workspace."""

    def __init__(
        self,
        plan,
        raw_views,
        workspace,
        backend_names,
        dequant_events=None,
        phase_plan=None,
    ):
        self.plan = plan
        self.raw_views = raw_views
        self.workspace = workspace
        self.backend_names = backend_names
        self.phase_plan = phase_plan
        self.dequant_events = dequant_events or {}
        self.used_backends = []
        self.used_providers = []
        self.used_dequant_events = []

    def __getitem__(self, name):
        spec = self.plan.weights[name]
        raw = self.raw_views[name]
        backend = backend_for_weight(
            spec, backend_name=self.backend_names.get(name),
            registry=(self.phase_plan._registry if self.phase_plan is not None and name in self.backend_names else None),
        )
        self.used_backends.append(backend.name)
        self.used_providers.append(
            getattr(backend, "provider_name", backend.name)
        )
        if spec.quantization is None:
            return raw
        scale = self.raw_views[name + "_scale"]
        compute_dtype = _TORCH_DTYPES[spec.compute_dtype]
        workspace = self.workspace[
            : (self.phase_plan.workspace_bytes if self.phase_plan is not None else backend.workspace_bytes(spec, batch_tokens=1))
        ].view(compute_dtype)
        quant_views = {"scale": scale, "weight_spec": spec}
        if backend.is_fallback:
            event_pair = self.dequant_events.get(name)
            if event_pair is not None:
                event_pair[0].record()
            result = backend.dequantize(
                spec,
                raw,
                quant_views,
                workspace=workspace,
            )
            if event_pair is not None:
                event_pair[1].record()
                self.used_dequant_events.append(event_pair)
            return result
        return _ExecutableBackendWeight(
            backend, raw, quant_views, workspace
        )


class _ExecutableBackendWeight:
    """Ephemeral slot view routed through a registered fused backend."""

    def __init__(self, backend, weight_view, quant_views, workspace):
        self.backend = backend
        self.weight_view = weight_view
        self.quant_views = quant_views
        self.workspace = workspace

    def execute(self, activations):
        return self.backend.execute(
            activations,
            self.weight_view,
            self.quant_views,
            self.workspace,
        )


def _physical_linear_guard(plan, backends, phase, physical, shapes):
    """Validate the actual individual GEMM; keep measured shapes separate from batch width."""
    from math import prod
    def check_linear(name, activation, weight):
        if name not in backends:
            raise ValueError(f"unbound Linear weight {name}")
        spec = plan.weights[name]
        n, k = spec.logical_shape
        m = prod(activation.shape[:-1])
        raw = getattr(weight, "weight_view", None)
        actual = raw if raw is not None else weight
        expected = spec.storage_shape if raw is not None else (n, k)
        if (m not in physical or activation.shape[-1] != k
                or tuple(actual.shape) != tuple(expected)
                or activation.device != actual.device
                or activation.dtype != _TORCH_DTYPES[spec.compute_dtype]
                or actual.dtype != _TORCH_DTYPES[spec.storage_dtype if raw is not None else spec.compute_dtype]):
            raise ValueError(f"unexpected {phase} GEMM shape for {name}: expected M={physical}, N={n}, K={k}")
        shape = (int(m), int(n), int(k))
        shapes[shape] = shapes.get(shape, 0) + 1
    return check_linear


class MixedDtypeRuntime:
    """Bounded producer/copy/consumer runtime with typed views over byte slots."""

    def __init__(
        self,
        plan,
        store,
        resident,
        device="cuda:0",
        slot_count=None,
        prefetch_depth=None,
        source_timeout_seconds=120.0,
        profile=False,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        self.plan = plan
        self.store = store
        self.resident = resident
        self.transformer_placement = (
            getattr(resident, "transformer_placement", None)
            or build_static_transformer_placement(plan, 0)
        )
        resident_ids = set(self.transformer_placement.resident_unit_ids)
        streamed_ids = set(self.transformer_placement.streamed_unit_ids)
        all_ids = {unit.unit_id for unit in plan.units}
        if resident_ids.intersection(streamed_ids) or (
            resident_ids.union(streamed_ids) != all_ids
        ):
            raise ValueError("Transformer placement does not partition plan units")
        self.resident_units = tuple(
            unit for unit in plan.units if unit.unit_id in resident_ids
        )
        self.streamed_units = tuple(
            unit for unit in plan.units if unit.unit_id in streamed_ids
        )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("MixedDtypeRuntime requires CUDA")
        self.slot_count = int(
            plan.slot_count if slot_count is None else slot_count
        )
        self.prefetch_depth = int(
            self.slot_count if prefetch_depth is None else prefetch_depth
        )
        self.source_timeout_seconds = float(source_timeout_seconds)
        self.profile = bool(profile)
        if self.slot_count < 1 or self.prefetch_depth < 0:
            raise ValueError(
                "slot_count must be positive and prefetch_depth nonnegative"
            )
        self.transfer_slots = [
            torch.empty(plan.slot_bytes, dtype=torch.uint8, device=self.device)
            for _ in range(self.slot_count)
        ]
        self.workspace_slots = [
            torch.empty(plan.workspace_bytes, dtype=torch.uint8, device=self.device)
            for _ in range(self.slot_count)
        ]
        self.copy_stream, self.compute_stream = _shared_stream_pair(
            self.device
        )
        self.coordinator = torch.cuda.current_stream(self.device)
        self.ready_events = [
            torch.cuda.Event(enable_timing=False) for _ in plan.units
        ]
        self.free_events = [
            torch.cuda.Event(enable_timing=False) for _ in plan.units
        ]
        self.start_event = torch.cuda.Event(enable_timing=self.profile)
        self.resident_done_event = (
            torch.cuda.Event(enable_timing=False)
            if self.resident_units
            else None
        )
        self._timing_events = None
        self._dequant_events = {}
        self._linear_events = {}
        self._stage_events = {}
        self._resident_compute_events = {}
        if self.profile:
            self._timing_events = {
                name: [
                    torch.cuda.Event(enable_timing=True) for _ in plan.units
                ]
                for name in (
                    "copy_start",
                    "copy_end",
                    "compute_start",
                    "compute_end",
                )
            }
            self._dequant_events = {
                spec.name: (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for spec in plan.weights.values()
                if spec.quantization is not None
            }
            self._linear_events = {
                spec.name: (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for spec in plan.weights.values()
                if spec.role
                in {
                    "attention_q",
                    "attention_k",
                    "attention_v",
                    "attention_o",
                    "mlp_gate",
                    "mlp_up",
                    "mlp_down",
                }
            }
            self._stage_events = {
                (stage, layer_index): (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for stage in ("attention", "kv_append", "kv_attention", "mlp")
                for layer_index in range(plan.geometry.num_hidden_layers)
            }
            self._resident_compute_events = {
                unit.unit_id: (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for unit in self.resident_units
            }
        self.used_backends = set()
        self.used_providers = set()
        self.backend_names = {
            tensor.weight_name: tensor.backend
            for unit in plan.units
            for tensor in unit.tensors
            if tensor.backend
        }
        self.backend_phase_plan = None
        self._active_phase = None
        self._used_dequant_events = []
        self._used_linear_event_keys = set()
        self._used_stage_event_keys = set()
        self.last_profile = None
        self._closed = False
        self._step_lock = threading.Lock()
        self._closing = False
        self._transfer_ledger = None
        self._transfer_failure = None
        self._capture_transfers = False
        self._transfer_sink = None
        self._capture_errors = 0
        self._runtime_identity = uuid.uuid4().hex
        self._weight_generation = getattr(store, "load_generation", 0)
        self._completed_work_items = self._completed_payload = self._completed_copies = 0
        self._last_transfer = None
        self._serial_ready = self._serial_free = None
        self.pipeline = PipelineRuntimeCore(
            plan=plan,
            store=store,
            slot_count=self.slot_count,
            prefetch_depth=max(1, self.prefetch_depth),
            source_timeout_seconds=self.source_timeout_seconds,
            submit_copy=self._submit_copy,
            slot_reader=lambda i: self.transfer_slots[i],
        )

    def _run_without_prefetch(self, compute_unit, state, units=None):
        """Execute source preparation, H2D, and compute strictly in series."""

        source_wait_ms = 0.0
        last_ready = None
        last_free = None
        reuse_counts = [0] * self.slot_count
        started = time.perf_counter()
        for index, unit in enumerate(self.streamed_units if units is None else units):
            if last_free is not None:
                last_free.synchronize()
            source_started = time.perf_counter()
            future = self.store.prepare_unit(
                unit,
                0,
                reuse_event=self._serial_ready,
            )
            source = future.result(timeout=self.source_timeout_seconds)
            source_wait_ms += (
                time.perf_counter() - source_started
            ) * 1000.0
            prepared = PreparedSource(
                job=None,
                index=index,
                unit=unit,
                source=source,
                stage_slot_index=0,
            )
            owner = self.pipeline.owners[0]
            token = owner.begin(self.transfer_slots[0], self._serial_free)
            try:
                last_ready = self._submit_copy(prepared, DeviceLease(0, self._serial_free))
                owner.submitted(token,last_ready)
                reuse_counts[0] += 1
                ready = ReadyTransfer(job=None,index=index,unit=unit,device_slot_index=0,
                                      ready_event=last_ready,ownership=token)
                owner.consume(token,self.transfer_slots[0],last_ready)
                state,last_free = self._consume(ready,compute_unit,state)
                owner.release(token,last_free)
                self._serial_ready,self._serial_free=last_ready,last_free
            except BaseException:
                owner.quarantine(token)
                raise
        if last_free is not None:
            last_free.synchronize()
        self.pipeline.last_stats = {
            "pipeline_host_wall_ms": (
                time.perf_counter() - started
            ) * 1000.0,
            "source_prepare_wait_ms": source_wait_ms,
            "ready_wait_ms": 0.0,
            "ready_queue_empty_wait_ms": 0.0,
            "ready_queue_empty_count": 0,
            "free_slot_wait_ms": 0.0,
            "source_queue_max_depth": 0,
            "ready_queue_max_depth": 0,
            "source_queue_capacity": 0,
            "ready_queue_capacity": 0,
            "transfer_slot_reuse_counts": reuse_counts,
            "prefetch_disabled": True,
        }
        return state, last_free

    @property
    def stats(self):
        transfer = self.slot_count * self.plan.slot_bytes
        workspace = self.slot_count * self.plan.workspace_bytes
        return {
            "transfer_units": len(self.plan.units),
            "slot_count": self.slot_count,
            "transfer_slot_bytes": self.plan.slot_bytes,
            "workspace_bytes_per_slot": self.plan.workspace_bytes,
            "device_transfer_slots_bytes": transfer,
            "device_dequant_workspaces_bytes": workspace,
            "resident_bytes": self.resident.nbytes,
            "resident_transformer_weight_bytes": (
                self.transformer_placement.resident_weight_bytes
            ),
            "streamed_transformer_weight_bytes": (
                self.transformer_placement.streamed_weight_bytes
            ),
            "weight_gpu_bytes": transfer + workspace + self.resident.nbytes,
        }

    def configure_backend_phase_plan(self, phase_plan):
        """Install an explicitly validated prefill/decode dispatch sidecar.

        This additive method deliberately leaves the frozen constructor and
        ExecutionPlan schema unchanged.
        """

        if int(phase_plan.workspace_bytes) > int(self.plan.workspace_bytes):
            raise ValueError(
                "backend phase plan requires {} workspace bytes, plan has "
                "{}".format(
                    phase_plan.workspace_bytes, self.plan.workspace_bytes
                )
            )
        expected = {
            tensor.weight_name
            for unit in self.plan.units
            for tensor in unit.tensors
            if tensor.backend
        }
        for phase in ("prefill", "decode"):
            actual = set(phase_plan.backends_for_phase(phase))
            if actual != expected:
                raise ValueError(
                    "{} backend mapping keys do not match streamed weights: "
                    "missing={}, extra={}".format(
                        phase,
                        sorted(expected - actual),
                        sorted(actual - expected),
                    )
                )
        phase_plan.check_runtime(self.plan, self.device)
        self.backend_phase_plan = phase_plan
        return self

    @staticmethod
    def _work_for_state(compute_unit, state):
        from .batch_schedule import WorkItemMeta
        from .kv.api import RequestKVCacheV1
        from .kv.ragged_api import RaggedBatchKVCache
        cache = getattr(compute_unit, "kv_cache", None)
        meta = getattr(cache, "work_item_meta", None)
        hidden = getattr(state, "hidden_states", None)
        if hidden is None or hidden.ndim != 3:
            raise ValueError("explicit phase dispatch requires [batch,tokens,H] activations")
        if isinstance(cache, RequestKVCacheV1) and hidden.shape[0] == 1:
            states = (cache.state,)
            if meta is None:
                # Legacy direct begin/run: use the actual single request history,
                # never packed activation row count. Sessions explicitly mark suffixes.
                q = int(hidden.shape[1])
                phase = "decode" if q == 1 and cache.state.sequence_length else "prefill"
                meta = WorkItemMeta.capture(phase, states, (q,))
        elif isinstance(cache, RaggedBatchKVCache):
            states = cache.states
            if meta is None or meta.query_lengths != cache.query_lengths:
                raise ValueError("phased ragged Linear execution needs a scheduled work item")
        else:
            raise ValueError("explicit Linear phase needs authoritative local request progress")
        meta.check_live(states)
        if tuple(hidden.shape[:2]) != (1, sum(meta.query_lengths)):
            raise ValueError("packed activations disagree with scheduled request lengths")
        return meta

    def resource_stats(self):
        timing_event_count = 0
        if self._timing_events is not None:
            timing_event_count = sum(
                len(events) for events in self._timing_events.values()
            )
        pipeline = self.pipeline.resource_stats()
        result = {
            "closed": self._closed,
            "event_count": (
                len(self.ready_events)
                + len(self.free_events)
                + (0 if self._closed else 1)
                + int(self.resident_done_event is not None)
                + timing_event_count
                + 2 * len(self._dequant_events)
                + 2 * len(self._linear_events)
                + 2 * len(self._stage_events)
                + 2 * len(self._resident_compute_events)
            ),
            "stream_count": 0 if self._closed else 2,
            "transfer_slot_count": len(self.transfer_slots),
            "workspace_slot_count": len(self.workspace_slots),
            "used_backends": sorted(self.used_backends),
            "pipeline": pipeline,
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            result.update(
                {
                    "cuda_allocated_bytes": torch.cuda.memory_allocated(
                        self.device
                    ),
                    "cuda_reserved_bytes": torch.cuda.memory_reserved(
                        self.device
                    ),
                    "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated(
                        self.device
                    ),
                    "cuda_max_reserved_bytes": torch.cuda.max_memory_reserved(
                        self.device
                    ),
                }
            )
        return result

    def _submit_copy(self, prepared, lease):
        index = prepared.index
        unit = prepared.unit
        slot = self.transfer_slots[lease.slot_index]
        if torch.is_tensor(prepared.source):
            if (prepared.source.dtype != torch.uint8 or prepared.source.ndim != 1 or
                    prepared.source.numel() != unit.transfer_bytes):
                raise ValueError("staged streamed payload does not match planned byte extent")
        else:
            planned = tuple((t.device_offset, t.storage_bytes) for t in unit.tensors)
            supplied = tuple((off, v.numel()) for off,v in prepared.source)
            if supplied != planned or any(v.dtype != torch.uint8 or v.ndim != 1 for _,v in prepared.source):
                raise ValueError("direct streamed pieces do not match planned byte ranges")
        entry = self._transfer_ledger.start(unit, lease, prepared.source)
        with torch.cuda.device(self.device):
            if lease.reuse_event is not None:
                self.copy_stream.wait_event(lease.reuse_event)
            with torch.cuda.stream(self.copy_stream):
                if self.profile:
                    self._timing_events["copy_start"][index].record(
                        self.copy_stream
                    )
                if torch.is_tensor(prepared.source):
                    slot[: unit.transfer_bytes].copy_(
                        prepared.source, non_blocking=True
                    )
                    entry.commands += 1
                    entry.bytes += prepared.source.numel() * prepared.source.element_size()
                else:
                    for offset, source in prepared.source:
                        slot[offset : offset + source.numel()].copy_(
                            source, non_blocking=True
                        )
                        entry.commands += 1
                        entry.bytes += source.numel() * source.element_size()
                if self.profile:
                    self._timing_events["copy_end"][index].record(
                        self.copy_stream
                    )
                ready = self.ready_events[index]
                ready.record(self.copy_stream)
                self._transfer_ledger.submitted(entry, ready)
        return ready

    def register_grouped_linear_events(self, names):
        """Allocate profiling pairs once for fused projections, never per token."""
        if not self.profile:
            return
        for name in names:
            if name in self._linear_events:
                raise ValueError("duplicate linear profiling key " + name)
            self._linear_events[name] = (torch.cuda.Event(enable_timing=True),
                                         torch.cuda.Event(enable_timing=True))

    def _raw_views(self, unit, slot):
        result = {}
        for item in unit.tensors:
            spec = self.plan.weights[item.weight_name]
            raw = slot[
                item.device_offset : item.device_offset + item.storage_bytes
            ]
            result[item.weight_name] = raw.view(
                _TORCH_DTYPES[spec.storage_dtype]
            ).view(spec.storage_shape)
        return result

    def enable_transfer_capture(self, enabled=True, *, sink=None):
        """Enable per-physical-GEMM evidence; payload counters are always on."""
        if type(enabled) is not bool or self._step_lock.locked():
            raise ValueError("transfer capture must change between work items")
        if sink is not None and (not enabled or not callable(sink)):
            raise ValueError("transfer sink must be callable while capture is enabled")
        self._transfer_sink = sink
        self._capture_transfers = enabled

    def transfer_stats(self):
        ledger = self._transfer_ledger
        return dict(scope="streamed_transformer_units_only", physical_pcie_bytes=None,
                    cumulative_completed_copy_payload_bytes=self._completed_payload,
                    cumulative_completed_copy_commands=self._completed_copies,
                    completed_work_items=self._completed_work_items, capture_errors=self._capture_errors,
                    failed_or_quarantined=self._transfer_failure is not None,
                    owned_transfer_slots_live=0 if ledger is None else len(ledger.slots),
                    unproved_transfer_slots=0 if ledger is None or self._transfer_failure is None else len(ledger.slots),
                    last_work_item=self._last_transfer)

    def _consume(self, ready, compute_unit, state):
        index = ready.index
        unit = ready.unit
        slot_index = ready.device_slot_index
        self.compute_stream.wait_event(ready.ready_event)
        with torch.cuda.stream(self.compute_stream):
            if self.profile:
                self._timing_events["compute_start"][index].record(
                    self.compute_stream
                )
            try:
                views = _BackendWeightViews(
                    self.plan,
                    self._raw_views(unit, self.transfer_slots[slot_index]),
                    self.workspace_slots[slot_index],
                    self.backend_names,
                    dequant_events=self._dequant_events, phase_plan=self.backend_phase_plan,
                )
                hook = getattr(compute_unit, "set_weight_consumer_observer", None)
                if hook is not None and self._capture_transfers and self._transfer_ledger.request_ids:
                    hook(lambda name, owners, m: self._transfer_ledger.gemm(unit.unit_id, name, owners, m))
                try:
                    state = compute_unit(unit, views, state)
                finally:
                    if hook is not None:
                        hook(None)
                self.used_backends.update(views.used_backends)
                self.used_providers.update(views.used_providers)
                self._used_dequant_events.extend(views.used_dequant_events)
            finally:
                if self.profile:
                    self._timing_events["compute_end"][index].record(
                        self.compute_stream
                    )
                free = self.free_events[index]
                free.record(self.compute_stream)
        self._transfer_ledger.consumed(unit.unit_id, ready.ready_event, free)
        return state, free

    def _consume_resident(self, unit, compute_unit, state):
        event_pair = self._resident_compute_events.get(unit.unit_id)
        if event_pair is not None:
            event_pair[0].record(self.compute_stream)
        views = _BackendWeightViews(
            self.plan,
            self.resident.raw_views(unit),
            self.workspace_slots[0],
            self.backend_names,
            dequant_events=self._dequant_events, phase_plan=self.backend_phase_plan,
        )
        state = compute_unit(unit, views, state)
        self.used_backends.update(views.used_backends)
        self.used_providers.update(views.used_providers)
        self._used_dequant_events.extend(views.used_dequant_events)
        if event_pair is not None:
            event_pair[1].record(self.compute_stream)
        return state

    def run(self, compute_unit, state):
        return self.run_units(compute_unit, state)

    def run_units(self, compute_unit, state, units=None):
        if self._closed:
            raise RuntimeError("runtime is closed")
        if units is not None:
            units = tuple(units)
            known = {u.unit_id for u in self.plan.units}
            if len({u.unit_id for u in units}) != len(units) or any(u.unit_id not in known for u in units):
                raise ValueError("runtime work units must be unique planned units")
            if not units:
                return state
        if not self._step_lock.acquire(blocking=False):
            raise RuntimeError("concurrent weight transfer work item")
        try:
            if self._closing or self._transfer_failure is not None:
                raise RuntimeError("weight transfer runtime quarantined; close or restart")
            return self._run_units(compute_unit, state, units)
        except BaseException as exc:
            if self._transfer_ledger is not None:
                self._transfer_failure = type(exc).__name__
            raise
        finally:
            self._step_lock.release()

    def _run_units(self, compute_unit, state, units=None):
        if self._closed:
            raise RuntimeError("runtime is closed")
        if units is None:
            resident_units = self.resident_units
            streamed_units = self.streamed_units
        else:
            requested = tuple(units)
            known = {unit.unit_id for unit in self.plan.units}
            if (len({unit.unit_id for unit in requested}) != len(requested)
                    or any(unit.unit_id not in known for unit in requested)):
                raise ValueError("runtime work units must be unique planned units")
            selected = {unit.unit_id for unit in requested}
            resident_units = tuple(unit for unit in self.resident_units
                                   if unit.unit_id in selected)
            streamed_units = tuple(unit for unit in self.streamed_units
                                   if unit.unit_id in selected)
        if not resident_units and not streamed_units:
            return state
        self.used_backends = set()
        self.used_providers = set()
        self._active_phase = None
        shapes = {}
        if self.backend_phase_plan is not None:
            sidecar = self.backend_phase_plan
            sidecar.check_registration()
            meta = self._work_for_state(compute_unit, state)
            physical = sidecar.check_item(meta, bool(getattr(compute_unit, "requestwise_linear", False)))
            self._active_phase = meta.phase
            self.backend_names = sidecar.backends_for_phase(meta.phase)
            if not callable(getattr(compute_unit, "set_linear_contract", None)):
                raise ValueError("phased executor cannot validate physical GEMM shapes")
            check_linear = _physical_linear_guard(self.plan, self.backend_names, meta.phase, physical, shapes)
        started = time.perf_counter()
        if self.profile and hasattr(compute_unit, "set_linear_profiler"):
            def record_linear(phase, name):
                pair = self._linear_events[name]
                pair[0 if phase == "start" else 1].record(
                    self.compute_stream
                )
                if phase == "end":
                    self._used_linear_event_keys.add(name)

            compute_unit.set_linear_profiler(record_linear)
        if self.profile and hasattr(compute_unit, "set_stage_profiler"):
            def record_stage(phase, stage, layer_index):
                key = (stage, layer_index)
                pair = self._stage_events.get(key)
                if pair is not None:
                    pair[0 if phase == "start" else 1].record(
                        self.compute_stream
                    )
                    if phase == "end":
                        self._used_stage_event_keys.add(key)

            compute_unit.set_stage_profiler(record_stage)
        generation = getattr(self.store, "load_generation", 0)
        if generation != self._weight_generation:
            raise RuntimeError("weight store changed after runtime binding")
        cache = getattr(compute_unit, "kv_cache", None)
        base = getattr(cache, "cache", cache)
        states = getattr(base, "states", ()) or ((base.state,) if hasattr(base, "state") else ())
        owners = tuple(s.request_id for s in states) if self._capture_transfers else ()
        self._transfer_ledger = WeightTransferLedger(streamed_units, self.device, generation,
                                                     owners, detailed=self._capture_transfers)
        self.start_event.record(self.coordinator)
        self.copy_stream.wait_event(self.start_event)
        self.compute_stream.wait_event(self.start_event)
        self.store.reset_profile()
        self._used_dequant_events = []
        self._used_linear_event_keys = set()
        self._used_stage_event_keys = set()
        resident_done = None
        if self.backend_phase_plan is not None:
            compute_unit.set_linear_contract(check_linear)
        try:
            if resident_units:
                with torch.cuda.stream(self.compute_stream):
                    for unit in resident_units:
                        state = self._consume_resident(
                            unit, compute_unit, state
                        )
                    resident_done = self.resident_done_event
                    resident_done.record(self.compute_stream)
            if streamed_units:
                if self.prefetch_depth == 0:
                    state, last_free = self._run_without_prefetch(
                        compute_unit, state, streamed_units
                    )
                else:
                    state, last_free = self.pipeline.run(
                        lambda ready, current: self._consume(
                            ready, compute_unit, current
                        ),
                        state,
                        timeout_seconds=self.source_timeout_seconds,
                        units=streamed_units,
                    )
            else:
                last_free = resident_done
                self.pipeline.last_stats = {
                    "pipeline_host_wall_ms": 0.0,
                    "source_prepare_wait_ms": 0.0,
                    "ready_wait_ms": 0.0,
                    "ready_queue_empty_wait_ms": 0.0,
                    "ready_queue_empty_count": 0,
                    "free_slot_wait_ms": 0.0,
                    "source_queue_max_depth": 0,
                    "ready_queue_max_depth": 0,
                    "source_queue_capacity": self.pipeline.source_queue.maxsize,
                    "ready_queue_capacity": self.pipeline.ready_queue.maxsize,
                    "transfer_slot_reuse_counts": [0] * self.slot_count,
                }
        finally:
            if self.backend_phase_plan is not None:
                compute_unit.set_linear_contract(None)
            if self.profile and hasattr(compute_unit, "set_linear_profiler"):
                compute_unit.set_linear_profiler(None)
            if self.profile and hasattr(compute_unit, "set_stage_profiler"):
                compute_unit.set_stage_profiler(None)
        if last_free is not None:
            self.coordinator.wait_event(last_free)
        self.coordinator.synchronize()
        self._last_transfer = self._transfer_ledger.finish()
        self._last_transfer.update(runtime_instance=self._runtime_identity,
            resident_units=tuple(u.unit_id for u in resident_units),
            store_mode=self.store.mode.value,
            phase=getattr(getattr(base, "work_item_meta", None), "phase", None),
            scope="streamed_transformer_units_only",
            checked_physical_pcie=False)

        if self._capture_transfers:
            meta = getattr(base, "work_item_meta", None)
            self._last_transfer["starts"] = getattr(meta,"starts",None)
            if self._transfer_sink is not None:
                try:
                    self._transfer_sink(self._last_transfer)
                except Exception:
                    self._capture_errors += 1  # Completed model work must never be replayed.
        self._completed_work_items += 1
        self._completed_payload += self._last_transfer["payload_bytes"]
        self._completed_copies += self._last_transfer["commands"]
        self._transfer_ledger = None
        result = dict(self.pipeline.last_stats)
        result.update(self.store.profile_stats())
        result["wall_ms"] = (time.perf_counter() - started) * 1000.0
        if result.get("staging_timeline"):
            result["staging_timeline"] = [
                dict(
                    {
                        key: value
                        for key, value in item.items()
                        if key not in {"started_monotonic", "ended_monotonic"}
                    },
                    start_ms=(item["started_monotonic"] - started) * 1000.0,
                    end_ms=(item["ended_monotonic"] - started) * 1000.0,
                )
                for item in sorted(
                    result["staging_timeline"],
                    key=lambda value: value["started_monotonic"],
                )
            ]
        result["h2d_bytes"] = sum(
            unit.transfer_bytes for unit in streamed_units
        )
        result["quant_weight_h2d_bytes"] = sum(
            tensor.storage_bytes
            for unit in streamed_units
            for tensor in unit.tensors
            if self.plan.weights[tensor.weight_name].quantization is not None
        )
        result["scale_h2d_bytes"] = sum(
            tensor.storage_bytes
            for unit in streamed_units
            for tensor in unit.tensors
            if self.plan.weights[tensor.weight_name].role == "scale"
        )
        result["weight_h2d_bytes"] = (
            result["h2d_bytes"] - result["scale_h2d_bytes"]
        )
        result.update(self.transformer_placement.as_dict())
        result["backends"] = sorted(self.used_backends)
        result["fallback_backends"] = sorted(
            name for name in self.used_backends if "fallback" in name
        )
        result["backend_providers"] = sorted(self.used_providers)
        if self.backend_phase_plan is not None:
            result.update(self.backend_phase_plan.selection.as_dict())
            result["backend_phase"] = self._active_phase
            result["logical_batch_width"] = meta.width
            result["physical_linear_shapes"] = [dict(m=m, n=n, k=k, calls=c)
                                                  for (m, n, k), c in sorted(shapes.items())]
            result["phase_backend"] = (
                self.backend_phase_plan.selection.prefill
                if self._active_phase == "prefill"
                else self.backend_phase_plan.selection.decode
            )
        if self.profile:
            transfer_timeline = []
            copy_intervals = []
            compute_intervals = []
            assignments = self.pipeline.scheduler.unit_slot_assignments
            for index, unit in enumerate(streamed_units):
                copy_start = self.start_event.elapsed_time(
                    self._timing_events["copy_start"][index]
                )
                copy_end = self.start_event.elapsed_time(
                    self._timing_events["copy_end"][index]
                )
                compute_start = self.start_event.elapsed_time(
                    self._timing_events["compute_start"][index]
                )
                compute_end = self.start_event.elapsed_time(
                    self._timing_events["compute_end"][index]
                )
                copy_intervals.append((copy_start, copy_end))
                compute_intervals.append((compute_start, compute_end))
                transfer_timeline.append(
                    {
                        "unit_id": unit.unit_id,
                        "layer_id": int(unit.layer_id),
                        "operation": unit.operation,
                        "h2d_bytes": int(unit.transfer_bytes),
                        "slot_index": (
                            0
                            if self.prefetch_depth == 0
                            else assignments.get(index)
                        ),
                        "copy_start_ms": copy_start,
                        "copy_end_ms": copy_end,
                        "copy_duration_ms": copy_end - copy_start,
                        "compute_start_ms": compute_start,
                        "compute_end_ms": compute_end,
                        "compute_duration_ms": compute_end - compute_start,
                        "ready_to_compute_gap_ms": max(
                            0.0, compute_start - copy_end
                        ),
                    }
                )
            resident_compute_timeline = []
            for unit in resident_units:
                start, end = self._resident_compute_events[unit.unit_id]
                compute_start = self.start_event.elapsed_time(start)
                compute_end = self.start_event.elapsed_time(end)
                compute_intervals.append((compute_start, compute_end))
                resident_compute_timeline.append(
                    {
                        "unit_id": unit.unit_id,
                        "layer_id": int(unit.layer_id),
                        "operation": unit.operation,
                        "compute_start_ms": compute_start,
                        "compute_end_ms": compute_end,
                        "compute_duration_ms": compute_end - compute_start,
                    }
                )
            timeline_summary = analyze_copy_compute_timeline(
                copy_intervals,
                compute_intervals,
                result["wall_ms"],
            )
            copy_ms = timeline_summary["copy_busy_ms"]
            compute_ms = timeline_summary["compute_busy_ms"]
            result["h2d_event_sum_ms"] = copy_ms
            result["compute_event_sum_ms"] = compute_ms
            result["transfer_timeline"] = transfer_timeline
            result["resident_compute_timeline"] = resident_compute_timeline
            result["copy_compute_timeline"] = timeline_summary
            result.update(timeline_summary)
            result["h2d_effective_gbps"] = (
                0.0
                if copy_ms == 0.0
                else (result["h2d_bytes"] / 1e9) / (copy_ms / 1000.0)
            )
            result["dequant_event_sum_ms"] = sum(
                start.elapsed_time(end)
                for start, end in self._used_dequant_events
            )
            linear_event_ms = {
                name: start.elapsed_time(end)
                for name, (start, end) in self._linear_events.items()
                if name in self._used_linear_event_keys
            }
            result["linear_event_ms"] = linear_event_ms
            result["gemm_event_sum_ms"] = sum(linear_event_ms.values())
            stage_event_ms = {
                "{}:layer{}".format(stage, layer): start.elapsed_time(end)
                for (stage, layer), (start, end) in self._stage_events.items()
                if (stage, layer) in self._used_stage_event_keys
            }
            result["stage_event_ms"] = stage_event_ms
            result["attention_event_sum_ms"] = sum(
                value
                for name, value in stage_event_ms.items()
                if name.startswith("attention:")
            )
            result["kv_append_event_sum_ms"] = sum(
                value
                for name, value in stage_event_ms.items()
                if name.startswith("kv_append:")
            )
            result["kv_attention_event_sum_ms"] = sum(
                value
                for name, value in stage_event_ms.items()
                if name.startswith("kv_attention:")
            )
            result["mlp_event_sum_ms"] = sum(
                value
                for name, value in stage_event_ms.items()
                if name.startswith("mlp:")
            )
        self.last_profile = result
        return state

    def close(self):
        if self._closed:
            return
        if not self._step_lock.acquire(blocking=False):
            raise RuntimeError("cannot close runtime during active weight step")
        try:
            self._closing = True
            self.pipeline.close()
            if self._transfer_failure is not None:
                self.copy_stream.synchronize()
                self.compute_stream.synchronize()
        except BaseException:
            # Outer ExitStack may close the resident and store even if this fails.
            # Keep the original buffer objects, not only their mutable containers.
            _QUARANTINED_WEIGHT_RUNTIMES[id(self)] = (self, getattr(self.resident, "arena", None),
                tuple(getattr(self.store, "staging_slots", ())), tuple(getattr(self.store, "regions", {}).values()))
            raise
        finally:
            self._step_lock.release()
        _QUARANTINED_WEIGHT_RUNTIMES.pop(id(self), None)
        self._transfer_ledger = None
        self.pipeline.forget_drained_slots()
        self.transfer_slots = []
        self.workspace_slots = []
        self.ready_events = []
        self.free_events = []
        self.start_event = None
        self.resident_done_event = None
        self._timing_events = None
        self._dequant_events = {}
        self._linear_events = {}
        self._stage_events = {}
        self._resident_compute_events = {}
        self.copy_stream = None
        self.compute_stream = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


# Frozen M5 public name.  The longer original name remains an exact alias.
MixedRuntime = MixedDtypeRuntime
