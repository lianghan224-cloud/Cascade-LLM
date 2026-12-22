"""Host ownership of one runtime's streamed Transformer units. No CUDA probing.

Payload is counted at the copy calls, not inferred from a requested plan.  The
caller retires the ledger only after the compute stream completion is proved.
"""
from dataclasses import dataclass, field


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
        self.request_ids = tuple(request_ids)
        self.detailed = detailed
        self.slots = {}
        self.copies = {}
        self.closed = False

    def start(self, unit, lease, source):
        key, index = unit.unit_id, lease.slot_index
        if self.closed or self.expected.get(key) is not unit or key in self.copies:
            raise ValueError("duplicate, unplanned or stale streamed unit")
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
        if ready is None or entry.ready is not None or entry.commands < 1:
            raise RuntimeError("missing copy command or ready event")
        entry.ready = ready

    def consumed(self, unit_id, ready, free):
        entry = self.copies[unit_id]
        if self.slots[entry.slot] is not entry or entry.ready is not ready or free is None or entry.free is not None:
            raise RuntimeError("wrong transfer owner or missing compute fence")
        entry.free = free

    def gemm(self, unit_id, weight_name, owners, rows):
        if not self.detailed or unit_id not in self.copies:
            return
        if not owners or not set(owners).issubset(self.request_ids) or rows < len(owners):
            raise ValueError("GEMM rows have unknown consumers")
        self.copies[unit_id].consumers.setdefault(weight_name, []).append((tuple(owners), int(rows)))

    def finish(self):
        if self.closed or self.copies.keys() != self.expected.keys() or any(
                x.free is None for x in self.copies.values()):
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
