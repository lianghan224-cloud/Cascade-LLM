"""Compose bounded, independently gathered Native singleton rows under one ownership pin."""
from functools import partial

import torch

from . import native_flash_sdpa as b1
from .abi import PagedAttentionInput, PagedAttentionOutput
from .native_flash_sdpa_b2_pack import prepare_protected_snapshot, validate_dense_snapshot


def prepare_serial_native_rows(request, *, singleton, provider, tick):
    """Called by a registered provider after its own device, workload and stream checks.

    This does not borrow new rows, widen a backend, or select a fallback. The
    original runtime holds all K/V pins and readiness fences until the closure
    returns. Check *all* rows before resolving the real operator.
    """
    profile = singleton.admission_profile
    outer = provider.admission_profile
    scoped = getattr(provider, "_research_scope", None)
    leaf_scope = getattr(singleton, "_research_scope", None)
    scoped_match = (scoped is not None and leaf_scope is not None
                    and scoped.checked(provider) is leaf_scope.checked(singleton)
                    and scoped.singleton is singleton)
    provider._check(
        type(singleton) is b1.NATIVE_FLASH_SDPA_PROFILES.get(singleton.name)
        and (scoped_match or (scoped is None and leaf_scope is None
             and profile is b1.NATIVE_FLASH_CAPABILITY_PROFILES[singleton.name]))
        and outer.decode_provider == provider.name and outer.failure_fallback is False
        and outer.geometry == profile.geometry == provider.geometry
        and outer.dtype == profile.dtype and outer.page_size == profile.page_size
        and outer.kv_layout == profile.kv_layout and outer.architecture == profile.architecture
        and outer.max_visible_length == profile.max_visible_length
        and outer.prefill_workloads == ("full_prefill",) and outer.prefill_provider == profile.prefill_provider
        and type(request) is PagedAttentionInput and request.batch_view.batch_size == 2,
        "serial composition requires a registered matching Native singleton and two rows",
    )
    if scoped_match:
        scoped.plan.check_device(request.query.device)
    snap = prepare_protected_snapshot(
        request, expected_device=request.query.device, host_abi_type=PagedAttentionInput,
        rows=2, max_visible=outer.max_visible_length, geometry=outer.geometry,
    )
    sizes, ptr, pages = validate_dense_snapshot(
        snap, request.key_pool_view.shape[0], rows=2, max_visible=outer.max_visible_length,
        geometry=outer.geometry,
    )
    return partial(_run_rows, request, sizes, ptr, pages, singleton, provider, tick, b1.native_flash_op())


def _run_rows(request, sizes, ptr, pages, singleton, provider, tick, op):
    def run_row(row, length, start, end):
        query = request.query[row:row+1]
        heads, _, dim = singleton.geometry
        q = query.reshape(1, heads, 1, dim).contiguous()
        q, k, v = singleton._prepare_operands(
            q, request.key_pool_view, request.value_pool_view,
            pages.physical[start:end], pages.valid[start:end], length,
        )
        out, *_ = op(q, k, v, dropout_p=0.0, is_causal=False,
                     return_debug_mask=False, scale=request.softmax_scale)
        provider._check(out.shape == q.shape and out.dtype == q.dtype
                        and out.device == q.device and out.stride(-1) == 1,
                        "serial Native Flash returned unexpected output")
        return singleton._restore_query_layout(out).transpose(1, 2).reshape_as(query).contiguous()

    # Per-row K/V temporaries die before starting the next row. Publishing
    # happens only after every original dense ATen invocation has returned.
    out = torch.cat([run_row(i, n, x, y) for i, (n, x, y) in enumerate(zip(sizes, ptr, ptr[1:]))])
    return PagedAttentionOutput(out, None, {
        "provider": provider.name, "actual_attention_provider": singleton.name, "phase": "decode",
        "native_op": b1.OP_NAME, "native_tick": tick, "attention_operator_calls": len(sizes),
        "requestwise_calls": len(sizes), "attention_batch_size": len(sizes), "fused_attention": False,
        "workspace_bytes": provider.workspace_bytes, "full_kv_workspace": True, "full_score_matrix": False,
        "native_operand_layout": provider.admission_profile.operand_layout,
        "gathers_full_visible_kv": True, "shared_packed_row_index": False,
    })
