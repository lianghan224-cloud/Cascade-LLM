"""Mixed-dtype CPU weight regions and pinned staging resources."""

from dataclasses import dataclass
from enum import Enum
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict

import torch
from safetensors import safe_open

from .checkpoint import CheckpointManifest, _read_safetensors_header
from .specs import DTYPE_BYTES


_TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
}


def _file_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_weight(handle, start, target):
    """Fill existing host storage. A partial read never marks an arena ready."""
    handle.seek(start)
    with memoryview(target.view(-1).view(torch.uint8).numpy()).cast("B") as data:
        cursor = 0
        while cursor < len(data):
            stop = min(cursor + (1 << 20), len(data))
            count = handle.readinto(data[cursor:stop])
            if not count:
                raise ValueError("truncated checkpoint weight")
            cursor += count


def _load_shard(filename, identity, tensors, destinations):
    # The safetensors parser still validates the format. Close its mapping
    # before reading the actual payload into the arena, otherwise copying a
    # large shard faults in both the file mapping and the whole destination.
    headers = _read_safetensors_header(filename)
    with safe_open(filename, framework="pt", device="cpu") as source:
        if set(source.keys()) != set(headers):
            raise ValueError("shard tensor keys changed while loading")
        for name, target in destinations.items():
            item = tensors[name]
            if (headers.get(name) != dict(shape=item.shape, dtype=item.dtype, data_offsets=item.data_offsets)
                    or not target.is_contiguous() or target.device.type != "cpu"
                    or target.dtype != _TORCH_DTYPES[item.dtype]
                    or tuple(target.shape) != item.shape or target.nbytes != item.nbytes):
                raise ValueError("{} changed storage while loading".format(name))
            if sys.byteorder != "little":
                # Safetensors converts byte order on big-endian hosts.
                target.copy_(source.get_tensor(name))
    if sys.byteorder == "little":
        with open(filename, "rb", buffering=0) as handle:
            prefix = handle.read(8)
            if len(prefix) != 8 or _file_identity(os.fstat(handle.fileno())) != identity:
                raise ValueError("checkpoint changed while loading")
            payload = 8 + int.from_bytes(prefix, "little")
            for name, target in destinations.items():
                _read_weight(handle, payload + tensors[name].data_offsets[0], target)


class MultiDtypeStoreMode(str, Enum):
    FULL_PINNED = "full_pinned"
    PINNED_STAGING = "pinned_staging"


@dataclass
class WeightRegion:
    name: str
    storage_dtype: str
    base_tensor: object
    bytes: int
    pinned: bool


class MultiDtypeWeightStore:
    """Own independent typed arenas and optionally reusable pinned byte slots."""

    def __init__(
        self,
        plan,
        mode=MultiDtypeStoreMode.PINNED_STAGING,
        staging_slot_count=None,
    ):
        self.plan = plan
        self.load_generation = 0
        self.mode = MultiDtypeStoreMode(mode)
        self.staging_slot_count = int(
            staging_slot_count
            if staging_slot_count is not None
            else plan.slot_count
        )
        if self.staging_slot_count < 1:
            raise ValueError("staging_slot_count must be positive")
        self.slot_count = self.staging_slot_count
        self.regions = {}
        self.staging_slots = []
        self._executor = None
        self._profile_lock = threading.Lock()
        self._stage_durations_ms = []
        self._stage_records = []
        self._closed = False
        try:
            self._allocate()
        except BaseException:
            self.close()
            raise

    def _allocate(self):
        pinned = self.mode == MultiDtypeStoreMode.FULL_PINNED
        for name, region_plan in self.plan.regions.items():
            item_bytes = DTYPE_BYTES[region_plan.storage_dtype]
            if region_plan.bytes % item_bytes:
                raise ValueError(
                    "region {} byte count is not dtype aligned".format(name)
                )
            tensor = torch.empty(
                region_plan.bytes // item_bytes,
                dtype=_TORCH_DTYPES[region_plan.storage_dtype],
                device="cpu",
                pin_memory=pinned,
            )
            self.regions[name] = WeightRegion(
                name=name,
                storage_dtype=region_plan.storage_dtype,
                base_tensor=tensor,
                bytes=region_plan.bytes,
                pinned=bool(tensor.is_pinned()),
            )
        if self.mode == MultiDtypeStoreMode.PINNED_STAGING:
            self.staging_slots = [
                torch.empty(
                    self.plan.slot_bytes,
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
                for _ in range(self.staging_slot_count)
            ]
            self._executor = ThreadPoolExecutor(
                max_workers=self.staging_slot_count,
                thread_name_prefix="mixed-weight-stage",
            )

    @property
    def pinned_bytes(self):
        if self.mode == MultiDtypeStoreMode.FULL_PINNED:
            return sum(region.bytes for region in self.regions.values())
        return sum(slot.numel() for slot in self.staging_slots)

    @property
    def pageable_bytes(self):
        if self.mode == MultiDtypeStoreMode.FULL_PINNED:
            return 0
        return sum(region.bytes for region in self.regions.values())

    def _canonical_name(self, name):
        seen = set()
        while name in self.plan.aliases:
            if name in seen:
                raise ValueError("cyclic weight alias involving {}".format(name))
            seen.add(name)
            name = self.plan.aliases[name]
        return name

    def view(self, name):
        if self._closed:
            raise RuntimeError("weight store is closed")
        name = self._canonical_name(name)
        spec = self.plan.weights[name]
        region_name = next(
            item.storage_region
            for unit in self.plan.units
            for item in unit.tensors
            if item.weight_name == name
        ) if any(
            item.weight_name == name
            for unit in self.plan.units
            for item in unit.tensors
        ) else None
        if region_name is None:
            from .execution_plan import storage_region_name

            region_name = storage_region_name(spec)
        region = self.regions[region_name]
        item_bytes = DTYPE_BYTES[spec.storage_dtype]
        offset = self.plan.host_offsets[name]
        if offset % item_bytes:
            raise RuntimeError("{} host offset is dtype-unaligned".format(name))
        start = offset // item_bytes
        end = start + spec.storage_numel
        return region.base_tensor[start:end].view(spec.storage_shape)

    def load_checkpoint(self, checkpoint, *, allow_extra=False):
        self.plan.verify_checkpoint_binding(checkpoint)
        config_path = Path(checkpoint) / "config.json"
        if config_path.is_file():
            with config_path.open(encoding="utf-8") as source:
                quant_config = json.load(source).get("quantization_config") or {}
            if not isinstance(quant_config, dict):
                raise ValueError("quantization_config must be a mapping")
            if quant_config.get("quant_method") in {"awq", "gptq"}:
                from .packed_quant import packed_int4_layout

                layout, group_size = packed_int4_layout(quant_config)
                return self.load_packed_int4_checkpoint(
                    checkpoint, layout=layout, group_size=group_size,
                )
        physical_specs=self.plan.checkpoint_specs()
        physical_to_logical={self.plan.source_name(key):key for key in self.plan.weights}
        aliases={w.name:w.alias_of for w in physical_specs if w.alias_of}
        manifest = CheckpointManifest.from_path(checkpoint, aliases=aliases)
        identities = {path: _file_identity(os.stat(path)) for path in manifest.files if Path(path).is_file()}
        manifest.validate(physical_specs,
                          allow_extra=allow_extra).raise_for_error()
        by_file = {}
        for name, tensor_manifest in manifest.tensors.items():
            logical=physical_to_logical.get(name)
            if logical is not None and self.plan.weights[logical].alias_of is None:
                by_file.setdefault(tensor_manifest.file, []).append(name)
        try:
            for filename, names in by_file.items():
                targets = {name: self.view(physical_to_logical[name]) for name in names}
                _load_shard(filename, identities[filename], manifest.tensors, targets)
            if any(_file_identity(os.stat(path)) != identity for path, identity in identities.items()):
                raise ValueError("checkpoint changed while loading")
        except BaseException:
            # Loaded bytes are not externally visible as a valid store.
            self.close()
            raise
        self.load_generation += 1
        return manifest

    def load_packed_int4_checkpoint(self, checkpoint, *, layout, group_size,
                                    manifest=None):
        """Decode a preflighted AWQ/GPTQ checkpoint into the dense CPU arena."""
        if self.plan.schema_version==2:
            raise ValueError("packed-int4 source remapping needs an explicit packed layout declaration")
        self.plan.verify_checkpoint_binding(checkpoint)
        from .packed_quant import decode_packed_int4, validate_packed_int4_checkpoint

        manifest = manifest or validate_packed_int4_checkpoint(
            checkpoint, self.plan, layout, group_size,
        )

        def read(name):
            item = manifest.tensors[name]
            with safe_open(item.file, framework="pt", device="cpu") as source:
                return source.get_tensor(name)

        try:
            for spec in self.plan.weights.values():
                if spec.alias_of is not None:
                    continue
                if spec.role in {
                    "attention_q", "attention_k", "attention_v", "attention_o",
                    "mlp_gate", "mlp_up", "mlp_down",
                }:
                    prefix = spec.name.removesuffix(".weight")
                    g_idx_name = prefix + ".g_idx"
                    value = decode_packed_int4(
                        read(prefix + ".qweight"),
                        read(prefix + ".qzeros"),
                        read(prefix + ".scales"),
                        layout=layout, group_size=group_size,
                        g_idx=read(g_idx_name) if g_idx_name in manifest.tensors else None,
                    )
                    self.view(spec.name).copy_(value.to(self.view(spec.name).dtype))
                else:
                    self.view(spec.name).copy_(read(spec.name))
        except BaseException:
            self.close()
            raise
        self.load_generation += 1
        return manifest

    def stage_unit(self, unit, staging_slot_index):
        if self.mode != MultiDtypeStoreMode.PINNED_STAGING:
            raise RuntimeError("stage_unit is only used by pinned_staging")
        slot = self.staging_slots[int(staging_slot_index)]
        for tensor in unit.tensors:
            source = self.view(tensor.weight_name).reshape(-1).view(torch.uint8)
            start = int(tensor.device_offset)
            end = start + int(tensor.storage_bytes)
            slot[start:end].copy_(source)
        return slot[: unit.transfer_bytes]

    def source_bytes(self, unit):
        """Return direct pinned pieces for full_pinned mode."""

        if self.mode != MultiDtypeStoreMode.FULL_PINNED:
            raise RuntimeError("source_bytes is only used by full_pinned")
        return tuple(
            (
                tensor.device_offset,
                self.view(tensor.weight_name).reshape(-1).view(torch.uint8),
            )
            for tensor in unit.tensors
        )

    def _stage(self, unit, staging_slot_index, reuse_event):
        started = time.perf_counter()
        wait_started = started
        if reuse_event is not None:
            reuse_event.synchronize()
        copy_started = time.perf_counter()
        result = self.stage_unit(unit, staging_slot_index)
        ended = time.perf_counter()
        elapsed = (ended - started) * 1000.0
        with self._profile_lock:
            self._stage_durations_ms.append(elapsed)
            self._stage_records.append(
                {
                    "unit_id": unit.unit_id,
                    "layer_id": int(unit.layer_id),
                    "operation": unit.operation,
                    "slot_index": int(staging_slot_index),
                    "bytes": int(unit.transfer_bytes),
                    "started_monotonic": started,
                    "ended_monotonic": ended,
                    "buffer_wait_ms": (copy_started - wait_started) * 1000.0,
                    "pageable_to_pinned_copy_ms": (ended - copy_started) * 1000.0,
                    "total_ms": elapsed,
                }
            )
        return result

    def prepare_unit(self, unit, slot_index, reuse_event=None):
        if self._closed:
            raise RuntimeError("weight store is closed")
        if self.mode == MultiDtypeStoreMode.FULL_PINNED:
            future = Future()
            future.set_result(self.source_bytes(unit))
            return future
        if self._executor is None:
            raise RuntimeError("pinned staging executor is closed")
        return self._executor.submit(
            self._stage, unit, slot_index, reuse_event
        )

    def reset_profile(self):
        with self._profile_lock:
            self._stage_durations_ms = []
            self._stage_records = []

    def profile_stats(self):
        with self._profile_lock:
            values = list(self._stage_durations_ms)
            records = [dict(item) for item in self._stage_records]
        return {
            "staging_copy_count": len(values),
            "staging_copy_bytes": sum(item["bytes"] for item in records),
            "staging_event_sum_ms": sum(values),
            "staging_event_max_ms": max(values) if values else 0.0,
            "staging_buffer_wait_sum_ms": sum(
                item["buffer_wait_ms"] for item in records
            ),
            "pageable_to_pinned_copy_sum_ms": sum(
                item["pageable_to_pinned_copy_ms"] for item in records
            ),
            "staging_timeline": records,
        }

    def resource_stats(self):
        threads = (
            tuple(self._executor._threads)
            if self._executor is not None
            else ()
        )
        return {
            "closed": self._closed,
            "mode": self.mode.value,
            "pinned_bytes": 0 if self._closed else self.pinned_bytes,
            "pageable_bytes": 0 if self._closed else self.pageable_bytes,
            "region_count": len(self.regions),
            "staging_slot_count": len(self.staging_slots),
            "worker_thread_count": sum(thread.is_alive() for thread in threads),
        }

    def close(self):
        if self._closed:
            return
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self.staging_slots.clear()
        self.regions.clear()
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("weight store is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
