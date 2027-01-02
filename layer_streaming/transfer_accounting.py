"""Host ownership of one runtime's streamed Transformer units. No CUDA probing.

Payload is counted at the copy calls, not inferred from a requested plan.  The
caller retires the ledger only after the compute stream completion is proved.
"""
from dataclasses import dataclass, field

from .kv.types import host_index


def coordinate(value, name, limit=None):
    n = host_index(value, name)
    if n < 0 or (limit is not None and n >= limit):
        raise ValueError(f"invalid {name}")
    return n


def record_consumer(consumers, names, request_ids, name, owners, rows):
    ids = tuple(host_index(rid, "consumer") for rid in owners)
    n = host_index(rows, "GEMM rows")
    seen = {rid for group, _ in consumers.get(name, ()) for rid in group}
    if (name not in names or not ids or n < len(ids) or len(set(ids)) != len(ids)
            or not set(ids) <= set(request_ids) or seen.intersection(ids)):
        raise ValueError("duplicate or misdirected weight consumer")
    consumers.setdefault(name, []).append((ids, n))


def check_consumers(unit, consumers, request_ids, expected=None):
    if set(consumers) != {t.weight_name for t in unit.tensors if t.backend}:
        raise ValueError("missing projection consumer")
    for groups in consumers.values():
        if (tuple(i for ids, _ in groups for i in ids) != request_ids
                or (expected is not None and groups != expected)):
            raise ValueError("projection consumers differ from work item")



@dataclass
class SlotTransfer:
    unit: str
    slot: int
    shards: tuple
    source: object
    commands: int = 0
    bytes: int = 0
    ready: object = None
    free: object = None
    consumers: dict = field(default_factory=dict)


class WeightTransferLedger:
    def __init__(self, units, device, generation, request_ids=(), *, detailed=False):
        self.expected = {u.unit_id: u for u in units}
        if len(self.expected) != len(units):
            raise ValueError("duplicate planned transfer unit")
        self.shard_keys = set()
        self.device = str(device)
        self.generation = generation
        self.request_ids = tuple(host_index(i, "request_id") for i in request_ids)
        if len(set(self.request_ids)) != len(self.request_ids):
            raise ValueError("duplicate transfer request")
        self.expected_rows = None
        self.detailed = detailed
        self.slots = {}
        self.copies = {}
        self.closed = False

    def start(self, unit, lease, source):
        key, index = unit.unit_id, coordinate(lease.slot_index, 'weight slot')
        if self.closed or self.expected.get(key) is not unit or key in self.copies:
            raise ValueError("duplicate, unplanned or stale streamed unit")
        if self.detailed:
            extent = coordinate(unit.transfer_bytes, "unit bytes")
            for t in unit.tensors:
                coordinate(t.host_offset, "host offset")
                if (not coordinate(t.storage_bytes, "storage bytes")
                        or coordinate(t.device_offset, "device offset") + t.storage_bytes > extent):
                    raise ValueError("projection outside planned extent")
        old = self.slots.get(index)
        if old is not None and (old.free is None or lease.reuse_event is not old.free):
            raise RuntimeError("slot has no ordered consumer completion fence")
        # Every destination overwrite must wait on the *same* event the previous
        # compute returned, even if both logical work items share one CUDA stream.
        shards = tuple((s.weight_name,s.storage_region,s.host_offset,s.storage_bytes,
                        s.device_offset) for s in unit.tensors) if self.detailed else ()
        ranges = tuple((unit.layer_id,t.storage_region,t.host_offset,t.storage_bytes) for t in unit.tensors)
        if len(set(ranges)) != len(ranges) or any(r in self.shard_keys for r in ranges):
            raise ValueError("duplicate layer/shard/version transfer in one work item")
        self.shard_keys.update(ranges)
        entry = SlotTransfer(key, index, shards, source)
        self.copies[key] = self.slots[index] = entry
        return entry

    def submitted(self, entry, ready):
        if (self.closed or self.copies.get(entry.unit) is not entry or ready is None
                or entry.ready is not None or host_index(entry.commands, "copy count") < 1):
            raise RuntimeError("missing copy command or ready event")
        if self.detailed:
            unit = self.expected[entry.unit]
            direct = (len(unit.tensors), sum(t.storage_bytes for t in unit.tensors))
            if (entry.commands, host_index(entry.bytes, "copy bytes")) not in (
                    direct, (1, unit.transfer_bytes)):
                raise RuntimeError("copy commands or bytes differ from planned payload")
        entry.ready = ready

    def consumed(self, unit_id, ready, free):
        entry = self.copies[unit_id]
        if (self.closed or self.slots[entry.slot] is not entry or ready is None
                or entry.ready is not ready or free is None or free is ready or entry.free is not None):
            raise RuntimeError("wrong transfer owner or missing compute fence")
        if self.detailed and self.request_ids:
            check_consumers(self.expected[unit_id], entry.consumers, self.request_ids, self.expected_rows)
        entry.free = free

    def gemm(self, unit_id, weight_name, owners, rows):
        if not self.detailed:
            return
        entry = self.copies.get(unit_id)
        if self.closed or entry is None or entry.ready is None or entry.free is not None:
            raise RuntimeError("projection outside transfer lifetime")
        names = {t.weight_name for t in self.expected[unit_id].tensors if t.backend}
        record_consumer(entry.consumers, names, self.request_ids, weight_name, owners, rows)

    def finish(self):
        if self.closed or self.copies.keys() != self.expected.keys() or any(
                x.ready is None or x.free is None for x in self.copies.values()):
            raise RuntimeError("missing transfer, consumer or completion proof")
        self.closed = True
        entries = []
        for x in self.copies.values():
            x.source = None
            if self.detailed:
                entries.append(dict(unit=x.unit,slot=x.slot,shards=x.shards,commands=x.commands,
                                    payload_bytes=x.bytes,consumers=x.consumers,
                                    events=("copy_record","compute_wait","compute_record","coordinator_drained")))
        return dict(device=self.device,store_generation=self.generation,
                    request_ids=self.request_ids,expected_units=len(self.expected),
                    actual_units=len(self.copies),payload_bytes=sum(x.bytes for x in self.copies.values()),
                    commands=sum(x.commands for x in self.copies.values()),entries=entries)
