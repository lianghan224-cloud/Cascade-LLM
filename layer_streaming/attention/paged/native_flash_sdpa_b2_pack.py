"""Historical B2 entry: fixed defaults forward to the geometry-parameterized packer."""
from dataclasses import dataclass

from layer_streaming.attention.paged import native_varlen_pack as _pack
from layer_streaming.attention.paged.native_varlen_pack import (
    IDX64, SEQ32, DensePages, Snapshot, pack_torch_operands, validate_packing_shape,
    workspace_requirement, require, integers, _check_buffers,
)

B, PAGE, HKV, HQ, D, MAX_VISIBLE = 2, 16, 8, 32, 128, 64
HND = (HKV * PAGE * D, PAGE * D, D, 1)


@dataclass(frozen=True)
class Lookup(_pack.Lookup):
    """Preserve the positional constructor of the frozen B2 replay helper."""
    geometry: tuple = (HQ, HKV, D)
    page_size: int = PAGE


def _legacy_lookup(lookup):
    return Lookup(lookup.flat, lookup.q_indptr, lookup.k_indptr, lookup.max_k,
                  lookup.geometry, lookup.page_size)


def _legacy_budget(n):
    return _pack._LEGACY_NO_WORKSPACE_LIMIT if n is None else n


def validate_dense_snapshot(snap, pool_pages, *, rows=B, max_visible=MAX_VISIBLE, geometry=(HQ, HKV, D), page_size=PAGE, workspace_bytes=None):
    return _pack.validate_dense_snapshot(snap, pool_pages, rows=rows, max_visible=max_visible, geometry=geometry, page_size=page_size, workspace_bytes=_legacy_budget(workspace_bytes))


def build_lookup(snap, pool_pages, *, rows=B, max_visible=MAX_VISIBLE, geometry=(HQ, HKV, D), page_size=PAGE, workspace_bytes=None):
    return _legacy_lookup(_pack.build_lookup(snap, pool_pages, rows=rows, max_visible=max_visible, geometry=geometry, page_size=page_size, workspace_bytes=_legacy_budget(workspace_bytes)))


def snapshot_from_protected_request(torch, request, device, *, rows=B, max_visible=MAX_VISIBLE, geometry=(HQ, HKV, D), page_size=PAGE, workspace_bytes=None):
    return _pack.snapshot_from_protected_request(torch, request, device, rows=rows, max_visible=max_visible, geometry=geometry, page_size=page_size, workspace_bytes=_legacy_budget(workspace_bytes))


def prepare_protected_snapshot(request, *, expected_device, host_abi_type, rows=B, max_visible=MAX_VISIBLE, geometry=(HQ, HKV, D), page_size=PAGE, workspace_bytes=None):
    return _pack.prepare_protected_snapshot(request, expected_device=expected_device, host_abi_type=host_abi_type, rows=rows, max_visible=max_visible, geometry=geometry, page_size=page_size, workspace_bytes=_legacy_budget(workspace_bytes))


def prepare_lookup_torch(request, *, expected_device, host_abi_type, rows=B, max_visible=MAX_VISIBLE, geometry=(HQ, HKV, D), page_size=PAGE, workspace_bytes=None):
    return _legacy_lookup(_pack.prepare_lookup_torch(request, expected_device=expected_device, host_abi_type=host_abi_type, rows=rows, max_visible=max_visible, geometry=geometry, page_size=page_size, workspace_bytes=_legacy_budget(workspace_bytes)))
