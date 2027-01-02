"""Exact Expert streaming through the existing WeightStore staging path."""

from dataclasses import dataclass
from copy import copy
import time
from typing import Dict, Tuple

import torch

from ..mixed_runtime import _BackendWeightViews
from ..pipeline import StageLease
from ..timeline import analyze_copy_compute_timeline
from .cache import ExpertCache, UnifiedResidentWeightBudget
from .residency import ExpertKey, ExpertResidencyState


_QUARANTINED_EXPERT_ENGINES = {}


class ExpertDeviceArena:
    """Bounded cache allocation covered exactly by the unified budget."""

    def __init__(self, capacity_bytes, device):
        self.capacity_bytes = int(capacity_bytes)
        self.device = torch.device(device)
        if self.capacity_bytes < 0:
            raise ValueError("Expert arena capacity must be nonnegative")
        if self.device.type != "cuda":
            raise ValueError("Expert cache arena requires CUDA")
        self.arena = torch.empty(
            self.capacity_bytes, dtype=torch.uint8, device=self.device
        )
        self._allocations: Dict[ExpertKey, Tuple[int, int]] = {}
        self._free = [(0, self.capacity_bytes)] if self.capacity_bytes else []

    def allocate(self, key, nbytes):
        key = key if isinstance(key, ExpertKey) else ExpertKey(*key)
        nbytes = int(nbytes)
        if key in self._allocations:
            raise ValueError("Expert already has an arena allocation")
        for index, (offset, size) in enumerate(self._free):
            if size < nbytes:
                continue
            self._allocations[key] = (offset, nbytes)
            replacement = [] if size == nbytes else [(offset + nbytes, size - nbytes)]
            self._free[index : index + 1] = replacement
            return offset
        raise MemoryError("Expert cache arena is fragmented or exhausted")

    def can_allocate_after(self, victims, nbytes):
        """Check contiguous space after planned frees, without touching the arena."""
        free = list(self._free)
        for key in victims:
            free.append(self._allocations[key])
        free.sort()
        merged = []
        for offset, size in free:
            if merged and merged[-1][0] + merged[-1][1] == offset:
                prior, length = merged[-1]
                merged[-1] = (prior, length + size)
            else:
                merged.append((offset, size))
        return any(size >= nbytes for _offset, size in merged)

    def free(self, key):
        key = key if isinstance(key, ExpertKey) else ExpertKey(*key)
        offset, nbytes = self._allocations.pop(key)
        self._free.append((offset, nbytes))
        self._free.sort()
        merged = []
        for start, size in self._free:
            if merged and merged[-1][0] + merged[-1][1] == start:
                previous = merged[-1]
                merged[-1] = (previous[0], previous[1] + size)
            else:
                merged.append((start, size))
        self._free = merged

    def bytes_view(self, key):
        key = key if isinstance(key, ExpertKey) else ExpertKey(*key)
        offset, nbytes = self._allocations[key]
        return self.arena[offset : offset + nbytes]

    def raw_views(self, key, unit, plan):
        slot = self.bytes_view(key)
        result = {}
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "int8": torch.int8,
            "uint8": torch.uint8,
        }
        for item in unit.tensors:
            spec = plan.weights[item.weight_name]
            raw = slot[item.device_offset : item.device_offset + item.storage_bytes]
            result[item.weight_name] = raw.view(dtype_map[spec.storage_dtype]).view(
                spec.storage_shape
            )
        return result

    @property
    def used_bytes(self):
        return sum(size for _offset, size in self._allocations.values())

    def close(self):
        self._allocations.clear()
        self._free.clear()
        self.arena = None


@dataclass(frozen=True)
class ExpertTransferTicket:
    key: ExpertKey
    unit: object
    cache_entry: object
    ready_event: object
    staging_slot_index: int
    submitted_ns: int
    temporary: bool = False


@dataclass(frozen=True)
class ExpertExecutionSchedule:
    resident_keys: Tuple[ExpertKey, ...]
    missing_keys: Tuple[ExpertKey, ...]
    tickets: Tuple[ExpertTransferTicket, ...]


class ExpertTransferEngine:
    """Reuse MultiDtypeWeightStore.prepare_unit and existing CUDA streams."""

    def __init__(self, runtime, cache, arena=None, profile=False):
        if not isinstance(cache, ExpertCache):
            raise TypeError("cache must be ExpertCache")
        self.runtime = runtime
        self.plan = runtime.plan
        self.store = runtime.store
        self.cache = cache
        self.residency = cache.residency
        self.device = runtime.device
        self.copy_stream = runtime.copy_stream
        self.compute_stream = runtime.compute_stream
        self.coordinator = runtime.coordinator
        self.profile = bool(profile)
        self.arena = arena or ExpertDeviceArena(cache.capacity_bytes, self.device)
        if self.arena.capacity_bytes != cache.capacity_bytes:
            raise ValueError("cache metadata and Expert arena budgets differ")
        temporary_bytes = int(cache.budget.temporary_slot_bytes)
        self.temporary_cache = (
            ExpertCache(self.residency, UnifiedResidentWeightBudget(temporary_bytes, 0))
            if temporary_bytes else None
        )
        self.temporary_arena = (
            ExpertDeviceArena(temporary_bytes, self.device)
            if temporary_bytes else None
        )
        self.workspace = torch.empty(
            self.plan.workspace_bytes, dtype=torch.uint8, device=self.device
        )
        self._tickets = {}
        self._closed = False
        self._copy_quarantine = {}
        self.payload_bytes = 0
        self.payload_commands = 0
        self.h2d_bytes = 0
        self.h2d_submissions = 0
        self.host_stage_wait_ms = 0.0
        self._timing_pairs = []
        self._compute_timing_pairs = []
        self._epoch = torch.cuda.Event(enable_timing=True) if self.profile else None
        if self._epoch is not None:
            self._epoch.record(self.coordinator)
            self.copy_stream.wait_event(self._epoch)
            self.compute_stream.wait_event(self._epoch)

    def _remove_for_space(self, key, nbytes):
        return self._reserve_in(self.cache, self.arena, key, nbytes)

    @staticmethod
    def _reserve_in(cache, arena, key, nbytes):
        victims = cache.plan_reservation(key, nbytes)
        if not arena.can_allocate_after(victims, nbytes):
            raise MemoryError("Expert cache arena is fragmented or exhausted")
        entry = cache.reserve(key, nbytes)
        for victim in victims:
            arena.free(victim)
        return entry

    def submit(self, key, unit):
        if self._closed:
            raise RuntimeError("ExpertTransferEngine is closed")
        if getattr(self, "_copy_quarantine", {}):
            raise RuntimeError("Expert transfer quarantined: drain and restart")
        key = key if isinstance(key, ExpertKey) else ExpertKey(*key)
        if key in self._tickets:
            ticket = self._tickets[key]
            if type(ticket) is not ExpertTransferTicket or ticket.unit is not unit:
                raise RuntimeError("inflight expert has a different planned unit")
            return ticket
        existing = self.cache.lookup(key, count=False)
        if existing is not None:
            return None
        target_cache, target_arena, temporary = self.cache, self.arena, False
        try:
            victims = target_cache.plan_reservation(key, unit.transfer_bytes)
            if not target_arena.can_allocate_after(victims, unit.transfer_bytes):
                raise MemoryError("Expert cache arena is fragmented or exhausted")
        except MemoryError:
            if self.temporary_cache is None:
                raise
            target_cache, target_arena, temporary = (
                self.temporary_cache, self.temporary_arena, True
            )
        cache_entries = dict(target_cache.entries)
        cache_used = target_cache.used_bytes
        cache_clock = target_cache.clock
        cache_evictions = target_cache.evictions
        arena_allocations = dict(target_arena._allocations)
        arena_free = list(target_arena._free)
        residency_records = {
            victim: copy(self.residency.require(victim))
            for victim in cache_entries
        }
        entry = self._reserve_in(target_cache, target_arena, key, unit.transfer_bytes)
        allocated = False
        inflight = False
        stage_lease = None
        touched = False
        payload = commands = 0
        try:
            target_arena.allocate(key, unit.transfer_bytes)
            allocated = True
            self.residency.mark_inflight(key)
            inflight = True
            stage_lease = self.runtime.pipeline.staging_queue.get(
                timeout=self.runtime.source_timeout_seconds
            )
            stage_slot = stage_lease.slot_index
            started = time.perf_counter()
            source = self.store.prepare_unit(
                unit,
                stage_slot,
                reuse_event=stage_lease.reuse_event,
            ).result(timeout=self.runtime.source_timeout_seconds)
            self.host_stage_wait_ms += (time.perf_counter() - started) * 1000.0
            ready = torch.cuda.Event(enable_timing=False)
            timing = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            ) if self.profile else None
            destination = target_arena.bytes_view(key)
            with torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
                if timing is not None:
                    timing[0].record(self.copy_stream)
                touched = True
                if torch.is_tensor(source):
                    destination[: unit.transfer_bytes].copy_(source, non_blocking=True)
                    payload = source.numel() * source.element_size()
                    commands = 1
                else:
                    for offset, value in source:
                        destination[offset : offset + value.numel()].copy_(
                            value, non_blocking=True
                        )
                        payload += value.numel() * value.element_size()
                        commands += 1
                if timing is not None:
                    timing[1].record(self.copy_stream)
                ready.record(self.copy_stream)
            self.runtime.pipeline.staging_queue.put(StageLease(stage_slot, ready))
            stage_lease = None
            self.residency.attach_inflight(key, destination, ready)
            ticket = ExpertTransferTicket(
                key, unit, entry, ready, stage_slot, time.monotonic_ns(), temporary
            )
            self._tickets[key] = ticket
            if timing is not None:
                self._timing_pairs.append((unit.transfer_bytes, timing))
            self.payload_bytes += payload
            self.payload_commands += commands
            self.h2d_bytes += int(unit.transfer_bytes)
            self.h2d_submissions += 1
            return ticket
        except BaseException:
            if touched:
                try:
                    self.copy_stream.synchronize()
                except BaseException:
                    # Source, staging slot and destination must stay pinned to this
                    # failed owner. No old cache image is known to survive.
                    _QUARANTINED_EXPERT_ENGINES[id(self)] = self
                    self._copy_quarantine[key] = (source,destination,stage_lease,target_cache,target_arena)
                    raise
            if stage_lease is not None:
                self.runtime.pipeline.staging_queue.put(stage_lease)
            if inflight:
                self.residency.rollback_inflight(key)
            if allocated:
                target_arena.free(key)
            if key in target_cache.entries:
                target_cache.rollback_reservation(key)
            if touched:
                # Even a synchronized partial copy can corrupt evicted weights.
                # Evicted entries are honest misses now; never restore old bytes by metadata.
                raise
            target_cache.entries = cache_entries
            target_cache.used_bytes = cache_used
            target_cache.clock = cache_clock
            target_cache.evictions = cache_evictions
            target_arena._allocations = arena_allocations
            target_arena._free = arena_free
            self.residency._records.update(residency_records)
            raise

    def activate(self, ticket):
        """Insert a stream dependency; never globally synchronize CUDA."""
        if type(ticket) is not ExpertTransferTicket or self._tickets.get(ticket.key) is not ticket:
            raise RuntimeError("stale or foreign expert transfer ticket")
        target_cache = self.temporary_cache if ticket.temporary else self.cache
        target_arena = self.temporary_arena if ticket.temporary else self.arena
        record = self.residency.require(ticket.key)
        if (record.state != ExpertResidencyState.H2D_INFLIGHT or record.ready_event is not ticket.ready_event
                or target_cache.entries.get(ticket.key) is not ticket.cache_entry):
            raise RuntimeError("expert ticket does not own current allocation and fence")
        location=target_arena.bytes_view(ticket.key)
        if (not torch.is_tensor(record.location) or not torch.is_tensor(location)
                or location.device!=record.location.device or location.dtype!=record.location.dtype
                or location.shape!=record.location.shape or not location.is_contiguous()
                or location.data_ptr()!=record.location.data_ptr()):
            raise RuntimeError("expert destination storage changed after copy")
        self.compute_stream.wait_event(ticket.ready_event)
        self.residency.mark_ready(ticket.key,location=location,ready_event=ticket.ready_event)
        target_cache.mark_ready(ticket.key,location=location,ready_event=ticket.ready_event)
        del self._tickets[ticket.key]
        return self.weight_views(ticket.key, ticket.unit, temporary=ticket.temporary)

    def weight_views(self, key, unit, temporary=False):
        arena = self.temporary_arena if temporary else self.arena
        backend_names = {
            tensor.weight_name: tensor.backend
            for tensor in unit.tensors
            if tensor.backend
        }
        return _BackendWeightViews(
            self.plan,
            arena.raw_views(key, unit, self.plan),
            self.workspace,
            backend_names,
        )

    def evict(self, key):
        temporary = self.temporary_cache is not None and self.temporary_cache.contains(key)
        cache = self.temporary_cache if temporary else self.cache
        arena = self.temporary_arena if temporary else self.arena
        entry = cache.remove(key)
        arena.free(entry.key)
        return entry

    def profile_stats(self, finalize=False):
        h2d_time_ms = None
        timeline = {}
        all_pairs = self._timing_pairs + self._compute_timing_pairs
        if finalize and all_pairs:
            # Explicit reporting boundary only; normal decode never calls a
            # device-wide synchronization function.
            for _label, pair in all_pairs:
                pair[1].synchronize()
            h2d_time_ms = sum(
                start.elapsed_time(end) for _bytes, (start, end) in self._timing_pairs
            )
            copy_intervals = [
                (self._epoch.elapsed_time(start), self._epoch.elapsed_time(end))
                for _bytes, (start, end) in self._timing_pairs
            ]
            compute_intervals = [
                (self._epoch.elapsed_time(start), self._epoch.elapsed_time(end))
                for _key, (start, end) in self._compute_timing_pairs
            ]
            wall_ms = max(
                [0.0]
                + [end for _start, end in copy_intervals]
                + [end for _start, end in compute_intervals]
            )
            timeline = analyze_copy_compute_timeline(
                copy_intervals, compute_intervals, wall_ms
            )
            timeline["transfer_compute_overlap_ratio"] = timeline[
                "copy_overlap_ratio"
            ]
            timeline["expert_h2d_stall_ms"] = timeline["copy_only_ms"]
        return {
            "expert_h2d_bytes": self.h2d_bytes,
            "expert_h2d_submissions": self.h2d_submissions,
            "expert_submitted_payload_bytes": self.payload_bytes,
            "expert_submitted_copy_commands": self.payload_commands,
            "quarantined_partial_copies": len(self._copy_quarantine),
            "expert_h2d_time_ms": h2d_time_ms,
            "host_stage_wait_ms": self.host_stage_wait_ms,
            "inflight": len(self._tickets),
            "arena_used_bytes": self.arena.used_bytes,
            "temporary_arena_used_bytes": (
                self.temporary_arena.used_bytes if self.temporary_arena is not None else 0
            ),
            **timeline,
        }

    def close(self):
        if self._closed:
            return
        if self._copy_quarantine:
            self.copy_stream.synchronize()
            for key, (_, _, lease, cache, arena) in tuple(self._copy_quarantine.items()):
                # Quarantine recovery never reinstalls a victim's overwritten contents.
                self.residency.rollback_inflight(key)
                arena.free(key)
                cache.rollback_reservation(key)
                if lease is not None:
                    self.runtime.pipeline.staging_queue.put(lease)
                del self._copy_quarantine[key]
            _QUARANTINED_EXPERT_ENGINES.pop(id(self), None)
        if self._tickets:
            raise RuntimeError("cannot close with inflight Expert transfers")
        if not self.residency.quiescent():
            raise RuntimeError("cannot close with acquired or pinned Experts")
        self.workspace = None
        self.arena.close()
        if self.temporary_arena is not None:
            self.temporary_arena.close()
        self._closed = True


class ExpertScheduler:
    """Batch residency lookup and exact-prefetch scheduling."""

    def __init__(self, transfer_engine, unit_lookup):
        self.transfer_engine = transfer_engine
        self.cache = transfer_engine.cache
        self.unit_lookup = unit_lookup

    def build_schedule(self, layer_id, selected_expert_ids):
        ids = tuple(dict.fromkeys(int(item) for item in selected_expert_ids))
        resident = []
        missing = []
        tickets = []
        try:
            # Protect all hits before any miss is allowed to evict entries.
            for expert_id in ids:
                key = ExpertKey(int(layer_id), expert_id)
                entry = self.cache.lookup(key)
                if entry is not None and key not in self.transfer_engine._tickets:
                    self.cache.residency.pin(key)
                    resident.append(key)
                else:
                    missing.append(key)
            for key in missing:
                unit = self.unit_lookup(key)
                try:
                    tickets.append(self.transfer_engine.submit(key, unit))
                except MemoryError:
                    # Earlier tickets and pinned hits must compute before this
                    # cache slot can be reused. Keep the miss in FIFO order.
                    temporary_cache = getattr(
                        self.transfer_engine, "temporary_cache", None
                    )
                    available_slot = max(
                        self.cache.capacity_bytes,
                        temporary_cache.capacity_bytes if temporary_cache else 0,
                    )
                    if unit.transfer_bytes > available_slot:
                        raise
                    break
        except BaseException:
            self._cancel_tickets(tickets)
            for key in resident:
                self.cache.residency.unpin(key)
            raise
        return ExpertExecutionSchedule(
            tuple(resident), tuple(missing), tuple(tickets)
        )

    def execute(self, schedule, compute_expert):
        """Compute hits first, then each miss as its own event becomes ready."""
        results = {}
        tickets = list(schedule.tickets)
        pinned = set(schedule.resident_keys)
        try:
            return self._execute_pinned(schedule, compute_expert, results, tickets, pinned)
        except BaseException:
            self._cancel_tickets(tickets)
            raise
        finally:
            for key in pinned:
                self.cache.residency.unpin(key)

    def cancel(self, schedule):
        """Release a prepared schedule after pending copies have completed."""
        self._cancel_tickets(schedule.tickets)
        for key in schedule.resident_keys:
            self.cache.residency.unpin(key)

    def _cancel_tickets(self, tickets):
        tickets=tuple(tickets)
        for ticket in tickets:
            current=self.transfer_engine._tickets.get(ticket.key)
            if current is not None and current is not ticket:
                raise RuntimeError("stale or foreign expert cancel ticket")
        for ticket in tickets:
            engine = self.transfer_engine
            if ticket.key not in engine._tickets:
                continue
            ticket.ready_event.synchronize()
            engine.residency.rollback_inflight(ticket.key)
            temporary = getattr(ticket, "temporary", False)
            cache = engine.temporary_cache if temporary else engine.cache
            arena = engine.temporary_arena if temporary else engine.arena
            cache.rollback_reservation(ticket.key)
            arena.free(ticket.key)
            engine._tickets.pop(ticket.key, None)

    def _wait_for_reusable_slot(self):
        for key in tuple(self.cache.entries):
            record = self.cache.residency.require(key)
            event = record.last_use_event
            if event is not None and not record.use_count and not record.pin_count:
                event.synchronize()

    def _execute_pinned(self, schedule, compute_expert, results, tickets, pinned):
        for key in schedule.resident_keys:
            unit = self.unit_lookup(key)
            self.cache.acquire(key)
            try:
                with torch.cuda.stream(self.transfer_engine.compute_stream):
                    timing = self._timing_pair()
                    if timing is not None:
                        timing[0].record(self.transfer_engine.compute_stream)
                    results[key] = compute_expert(
                        key, self.transfer_engine.weight_views(key, unit)
                    )
                    if timing is not None:
                        timing[1].record(self.transfer_engine.compute_stream)
                        self.transfer_engine._compute_timing_pairs.append((key, timing))
            finally:
                event = torch.cuda.Event(enable_timing=False)
                event.record(self.transfer_engine.compute_stream)
                self.cache.release(key, event=event)
                self.cache.residency.unpin(key)
                pinned.remove(key)
        prefetched = {ticket.key: ticket for ticket in schedule.tickets}
        for key in schedule.missing_keys:
            ticket = prefetched.get(key)
            if ticket is None:
                self._wait_for_reusable_slot()
                ticket = self.transfer_engine.submit(key, self.unit_lookup(key))
                tickets.append(ticket)
            views = self.transfer_engine.activate(ticket)
            target_cache = (
                self.transfer_engine.temporary_cache
                if getattr(ticket, "temporary", False) else self.cache
            )
            target_cache.acquire(ticket.key)
            try:
                with torch.cuda.stream(self.transfer_engine.compute_stream):
                    timing = self._timing_pair()
                    if timing is not None:
                        timing[0].record(self.transfer_engine.compute_stream)
                    results[ticket.key] = compute_expert(ticket.key, views)
                    if timing is not None:
                        timing[1].record(self.transfer_engine.compute_stream)
                        self.transfer_engine._compute_timing_pairs.append(
                            (ticket.key, timing)
                        )
            finally:
                event = torch.cuda.Event(enable_timing=False)
                event.record(self.transfer_engine.compute_stream)
                target_cache.release(ticket.key, event=event)
                if getattr(ticket, "temporary", False):
                    event.synchronize()
                    self.transfer_engine.evict(ticket.key)
        return results

    def _timing_pair(self):
        if not self.transfer_engine.profile:
            return None
        return (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
