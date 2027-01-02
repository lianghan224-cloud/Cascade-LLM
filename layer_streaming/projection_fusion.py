"""One packed-row BF16 Linear over adjacent weight views in a live slot.

No weight tensor or view survives the unit callback. The executor returns
column views into its output activation, independent of transfer slot reuse.
"""
import torch
from torch.nn import functional as F

from . import dense_fusion
from .dense_compute import gate_tiles, gemm_receiver, input_projection, linear_shape, tiled_gate


OPERATIONS = {"qkv": ("q_proj", "k_proj", "v_proj"), "gate_up": ("gate_proj", "up_proj")}


def adjacent_weight(weights):
    """Reinterpret consecutive BF16 matrices, preserving a nonzero base offset."""
    if not weights or not all(isinstance(t, torch.Tensor) and t.layout == torch.strided
                              and t.ndim == 2 and min(t.shape) > 0 and t.is_contiguous()
                              and t.dtype == torch.bfloat16 and not t.is_neg() and not t.requires_grad
                              and t.data_ptr() % t.element_size() == 0 for t in weights):
        raise ValueError("expected contiguous BF16 matrices")
    first = weights[0]
    width = first.size(1)
    base = first.untyped_storage().data_ptr()
    cursor = first.storage_offset()
    for t in weights:
        if (t.device != first.device or t.size(1) != width or not base
                or t.untyped_storage().data_ptr() != base or t.storage_offset() != cursor):
            raise ValueError("expected adjacent matrices in a single transfer slot")
        cursor += t.numel()
    if cursor*first.element_size() > first.untyped_storage().nbytes():
        raise ValueError("matrix extent exceeds the live slot")
    return first.as_strided(((cursor-first.storage_offset())//width, width), (width, 1))


def fused_projection(name, x, weights, *, layer, check=None, observe=None, tiles=None, incoming=None):
    """One physical operator. Optional callbacks borrow its matrix only in this call."""
    weights = tuple(weights)
    if (name not in OPERATIONS or not dense_fusion.enabled(name)
            or len(weights) != len(OPERATIONS[name]) or type(layer) is not int or layer < 0):
        raise ValueError("missing or inconsistent projection group")
    matrix = adjacent_weight(weights)
    sizes = tuple(t.size(0) for t in weights)
    if (x.ndim != 3 or x.size(0) != 1 or x.size(1) < 1 or x.size(2) != matrix.size(1)
            or x.dtype != matrix.dtype or x.device != matrix.device or not x.is_contiguous()
            or sizes[-2] != sizes[-1] or (name == "qkv" and sizes[0] % sizes[1])):
        raise ValueError("invalid packed BF16 projection shape")
    if tiles is not None and (name != "gate_up" or not x.is_cuda):
        raise ValueError("projection tiles require a packed CUDA Gate+Up")
    if incoming is not None:
        from .input_bmm import InputBMM
        if type(incoming) is not InputBMM or tiles is not None or not x.is_cuda:
            raise ValueError("missing CUDA input BMM binding or conflicting projection tiles")
    if check is not None:
        check(matrix)
    detail = {}
    with dense_fusion.region(name, layer):
        if incoming is not None:
            output, detail = incoming.project(name, x, matrix)
        elif tiles is None:
            output = F.linear(x, matrix)
        else:
            output, detail = tiled_gate(x, matrix, tiles)
    if output.dtype != x.dtype or output.device != x.device or output.shape != (*x.shape[:-1], sum(sizes)):
        raise RuntimeError("incorrect fused projection output")
    if observe is not None:
        observe(matrix, output, **detail)
    dense_fusion.record(name, "linear", (x, matrix), (output,), layer=layer, precision="bf16",
                        operations=OPERATIONS[name], split_sizes=sizes,
                        storage_offsets=tuple(t.storage_offset() for t in weights), weight_copy_bytes=0,
                        **detail)
    return output.split(sizes, dim=-1)


def project_group(executor, layer, name, weights, x):
    """Consume every logical member once while accounting for one physical call."""
    if not executor._packed_compute():
        raise ValueError("grouped projections require packed_live_rows")
    executor._request_chunks(x)
    config = executor.config
    keys = tuple(executor._matrix_key(layer, op) for op in OPERATIONS[name])
    plan = getattr(weights, "plan", None)
    if plan is not None and any(plan.weights[k].quantization is not None for k in keys):
        raise ValueError("quantized transfer units cannot be joined as BF16 weights")
    matrices = tuple(weights[k] for k in keys)
    rows = ((config.num_attention_heads*executor.head_dim, config.num_key_value_heads*executor.head_dim,
             config.num_key_value_heads*executor.head_dim) if name == "qkv" else (config.intermediate_size,)*2)
    if any(not isinstance(w, torch.Tensor) or w.shape != (n, config.hidden_size)
           for w, n in zip(matrices, rows, strict=True)):
        raise ValueError("physical matrices differ from model projection geometry")
    if plan is not None:
        for member, weight in zip(keys, matrices, strict=True):
            align = plan.weights[member].alignment
            if type(align) is not int or align <= 0 or weight.data_ptr() % align:
                raise ValueError("projection weight disagrees with live slot alignment")
    key = executor._matrix_key(layer, name)
    meta = executor.kv_cache.work_item_meta
    profile = executor.linear_profile_callback

    def check(matrix):
        checker = getattr(executor, "_linear_contract", None)
        if checker is not None:
            grouped = getattr(checker, "grouped", None)
            if callable(grouped):
                grouped(keys, x, matrices, matrix)
            else:
                for member, weight in zip(keys, matrices):
                    checker(member, x, weight)
        if profile is not None:
            profile("start", key)

    def observe(matrix, output, **detail):
        if profile is not None:
            profile("end", key)
        capture = gemm_receiver()
        if capture is not None:
            shape = linear_shape(x, matrix, output, meta=meta, owners=meta.request_ids,
                                 lengths=meta.query_lengths, layer=layer, operation=name,
                                 mode=executor.dense_compute_mode)
            capture({**shape, **detail})
        for member in keys:
            for callback in (getattr(executor, "_weight_consumer_observer", None),
                             getattr(executor, "_diagnostic_weight_consumer", None)):
                if callback is not None:
                    callback(member, meta.request_ids, x.size(1))

    incoming = input_projection(executor, name)
    if incoming is not None and x.size(1) != meta.width:
        raise ValueError("Decode input BMM requires one packed row per owner")
    parts = fused_projection(name, x, matrices, layer=layer, check=check, observe=observe,
                             tiles=gate_tiles(executor, name, x, sum(rows)), incoming=incoming)
    if executor.linear_trace_callback is not None:
        for member, weight, value in zip(keys, matrices, parts):
            executor.linear_trace_callback(member, x, weight, value)
    return parts
