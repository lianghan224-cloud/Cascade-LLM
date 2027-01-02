"""Token-to-physical-page append mappings."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from .errors import KVLifecycleError


@dataclass(frozen=True)
class SlotMapping:
    page_ids: torch.Tensor
    offsets: torch.Tensor

    def __post_init__(self):
        if self.page_ids.ndim != 1 or self.offsets.ndim != 1:
            raise ValueError("slot mapping tensors must be one-dimensional")
        if self.page_ids.shape != self.offsets.shape:
            raise ValueError("slot mapping tensors must have equal length")
        if self.page_ids.dtype not in {torch.int32, torch.int64}:
            raise ValueError("page_ids must be an integer tensor")
        if self.offsets.dtype not in {torch.int32, torch.int64}:
            raise ValueError("offsets must be an integer tensor")
        if self.page_ids.device != self.offsets.device:
            raise ValueError("slot mapping tensors must share a device")

    @property
    def token_count(self):
        return int(self.page_ids.numel())

    def as_tensor(self):
        return torch.stack((self.page_ids, self.offsets), dim=-1)


def validate_pool_extent(pages, heads, size, dim, element_size):
    if (any(type(x) is not int or not 0 < x < 2**31 for x in (heads, size, dim))
            or type(pages) is not int or not 0 < pages <= 2**31
            or pages * heads * size * dim * element_size >= 2**63):
        raise ValueError("append exceeds coordinate or address range")


def validate_slot_range(pages, offsets, page_count, page_size):
    """Check the entire host allocation before any store can be modified."""
    if len(pages) != len(offsets) or len(pages) > page_count * page_size:
        raise ValueError("invalid append slot count")
    seen = set()
    for page, offset in zip(pages, offsets):
        if not 0 <= page < page_count or not 0 <= offset < page_size:
            raise ValueError("append slot outside page pool")
        if (page, offset) in seen:
            raise ValueError("duplicate append slot")
        seen.add((page, offset))


def _signature(tensor):
    # Device metadata is always allocated with inference_mode disabled.
    return (id(tensor), tensor.data_ptr(), tensor.device, tensor.dtype,
            tuple(tensor.shape), tuple(tensor.stride()), tensor._version)


def _transaction_stamp(state, tx, size):
    return (state._generation, state.version, state.block_table.version,
            state.sequence_length, tx.start, tx.token_count,
            tuple(h.identity() for h in state.block_table.handles[tx.start // size:]),
            _signature(tx.slot_page_ids), _signature(tx.slot_offsets),
            _signature(tx._write_pages), _signature(tx._write_offsets))


def bind_transaction(state, tx, pages, offsets, runtime):
    validate_slot_range(pages, offsets, runtime.page_count, runtime.page_size)
    # Inference tensors have no mutation counter. Only metadata needs versions.
    with torch.inference_mode(False):
        tx._write_pages = torch.tensor(pages, dtype=torch.int32, device=runtime.device)
        tx._write_offsets = torch.tensor(offsets, dtype=torch.int32, device=runtime.device)
        # A NumPy view or .data alias can mutate public slots without bumping
        # Tensor._version. Never feed those bytes back to a subsequent launch.
        tx.slot_page_ids = tx._write_pages.clone()
        tx.slot_offsets = tx._write_offsets.clone()
    tx._slot_stamp = _transaction_stamp(state, tx, runtime.page_size)


def validate_transactions(runtime, requests, transactions, layer, physical_capacity):
    """Prove exclusive targets from the live page table, never a GPU readback."""
    seen = set()
    for state, tx in zip(requests, transactions):
        if (not runtime.request_table.owns(state) or state.pending_append is not tx
                or tx.start != state.sequence_length or tx.end > state.block_table.max_length
                or tx.token_count <= 0 or state.layer_lengths[layer] != tx.start
                or layer in tx.completed_layers
                or _transaction_stamp(state, tx, runtime.page_size) != getattr(tx, "_slot_stamp", None)):
            raise KVLifecycleError("stale append transaction or changed device slot metadata")
        if runtime.device.type == "cpu" and (
                not torch.equal(tx.slot_page_ids, tx._write_pages)
                or not torch.equal(tx.slot_offsets, tx._write_offsets)):
            raise KVLifecycleError("public append slot metadata changed through alias")
        for logical in range(tx.start // runtime.page_size, (tx.end - 1) // runtime.page_size + 1):
            handle = state.block_table.handles[logical]
            # A caller-supplied store may be shorter than the logical page
            # arena. Tiered handles are translated and range-checked separately.
            if not runtime.active_tier_enabled and handle.page_id >= physical_capacity:
                raise KVLifecycleError("append target outside physical layer pool")
            desc = runtime.page_pool.descriptor(handle)
            owner = runtime.ownership.request_mapping(state, logical)
            if (desc.ref_count != 1 or desc.logical_mappings != {owner}
                    or handle.page_id in seen or not 0 <= handle.page_id < runtime.page_count):
                raise KVLifecycleError("invalid or non-exclusive append target")
            seen.add(handle.page_id)


# A call-local capability, never stored in the serialized V1 dataclasses. Bind
# both pool views and the concatenated metadata to precisely one writer call.
_active_append = ContextVar("active_kv_append", default=None)


def _call_stamp(request):
    tensors = (request.key, request.value, request.key_pool_view, request.value_pool_view)
    mapping = request.slot_mapping
    return (tuple((id(t), t.data_ptr(), tuple(t.shape), tuple(t.stride())) for t in tensors),
            _signature(mapping.page_ids), _signature(mapping.offsets))


@contextmanager
def bound_append(request, writer):
    object.__setattr__(request, "_runtime_bound", True)
    active = [request, writer, _call_stamp(request)]
    token = _active_append.set(active)
    try:
        yield
    finally:
        active.clear()  # Invalidate copied contexts too, dropping tensor references.
        _active_append.reset(token)


def verify_append_call(request, writer=None):
    active = _active_append.get()
    if active is None:
        if request.key.device.type != "cpu" or getattr(request, "_runtime_bound", False):
            raise KVLifecycleError("missing or expired append ownership proof")
        mapping = request.slot_mapping
        validate_slot_range(mapping.page_ids.tolist(), mapping.offsets.tolist(),
                            request.key_pool_view.size(0), request.page_size)
    elif (not active or active[0] is not request or (writer is not None and active[1] is not writer)
          or active[2] != _call_stamp(request)):
        raise KVLifecycleError("append payload or writer substituted")


def _byte_range(t):
    if t.layout != torch.strided or not t.numel():
        raise ValueError("append expects nonempty strided tensors")
    span = 1 + sum((s - 1) * d for s, d in zip(t.shape, t.stride()))
    return t.data_ptr(), t.data_ptr() + span * t.element_size()


def validate_disjoint_pools(keys, values, *reads):
    # Conservative for strided sources. Distinct slices of one arena are legal
    # if their address intervals do not intersect.
    # Scratch spans never escape this call. Avoid resizing a tuple for every append.
    ranges = [_byte_range(t) for t in (keys, values, *reads)]
    for i in (0, 1):
        start, end = ranges[i]
        if any(start < b and a < end for a, b in ranges[i + 1:]):
            raise ValueError("append page pools overlap each other or an input")
