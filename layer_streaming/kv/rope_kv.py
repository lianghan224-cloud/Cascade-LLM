"""One native SM89 RoPE and KV submission inside the original append fences.

The model supplies its own frequencies at the scheduled absolute positions.
CPU reference functions are separate and never selected by the writer.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass

import torch

from .. import dense_fusion, diagnostic_taps as taps
from ..attention.paged.abi import PagedKVAppendInput
from .cuda_writer import NativeCUDAKVWriter, validate_cuda_layout
from .errors import KVLifecycleError, KVUnsupportedError
from .ragged_api import RaggedBatchKVCache
from .rope_kv_source import rope_kv_identity, rope_kv_workspace
from .slot_mapping import SlotMapping, validate_disjoint_pools, verify_append_call


_IDENTITY = rope_kv_identity()
_receiver = ContextVar("native_rope_inputs", default=None)
_active = ContextVar("native_rope_append", default=None)


@contextmanager
def capture_rope_inputs(callback):
    """Borrow (layer, q,k,v [T,H,D], cos,sin [1,T,D], positions [1,T]) before append."""
    if not callable(callback):
        raise TypeError("expected a callable RoPE observer")
    token = _receiver.set(callback)
    try:
        yield
    finally:
        _receiver.reset(token)


def _layout(q, k, v, cos, sin, *, mirror):
    if not all(isinstance(t, torch.Tensor) and t.layout == torch.strided and t.ndim == 3
               and t.device == q.device and t.dtype == torch.bfloat16
               and not t.is_neg() for t in (q, k, v, cos, sin)):
        raise ValueError("expected BF16 THD inputs on a single device")
    tokens, heads, dim = q.shape
    kv = k.shape[1]
    workspace = rope_kv_workspace(tokens, heads, kv, dim, mirror=mirror)
    packed = (heads + 2 * kv) * dim
    if (k.shape != (tokens, kv, dim) or v.shape != k.shape
            or cos.shape != (1, tokens, dim) or sin.shape != cos.shape
            or not cos.is_contiguous() or not sin.is_contiguous()
            or any(t.stride()[1:] != (dim, 1) or t.stride(0) not in (t.size(1)*dim, packed)
                   for t in (q, k, v))):
        raise ValueError("invalid split-half RoPE dimensions or row stride")
    return workspace


def cpu_rotary(q, k, cos, sin):
    """BF16 CPU oracle. Round both products before the sum, as in the model."""
    if q.device.type != "cpu":
        raise ValueError("CPU reference only")
    _layout(q, k, k, cos, sin, mirror=True)

    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        other = torch.cat((-right, left), dim=-1)
        return (x * cos.transpose(0, 1) + other * sin.transpose(0, 1)).contiguous()

    return rotate(q), rotate(k)


def cpu_reference(q, k, v, cos, sin, pages, offsets, key_pool, value_pool):
    """Explicit CPU-only page oracle for tests, with whole-operation validation."""
    if q.device.type != "cpu":
        raise ValueError("CPU reference only")
    _layout(q, k, v, cos, sin, mirror=True)
    inputs = PagedKVAppendInput(k, v, key_pool, value_pool, SlotMapping(pages, offsets),
                                key_pool.size(2), k.size(1), k.size(2))
    validate_cuda_layout(inputs)
    validate_disjoint_pools(key_pool, value_pool, q, cos, sin)
    qr, kr = cpu_rotary(q, k, cos, sin)
    key_pool[pages, :, offsets, :] = kr
    value_pool[pages, :, offsets, :] = v
    return qr, kr


@dataclass
class _Call:
    cache: object
    layer: int
    step: object
    stream: object
    tensors: tuple
    mirror: bool
    result: object = None
    global_layer: int | None = None


def _native(cache, layer):
    if (not dense_fusion.enabled("rope_kv") or type(cache) is not RaggedBatchKVCache
            or getattr(cache, "use_sdpa_projection", None) is not True
            or cache.work_item_meta is None or type(layer) is not int or layer < 0):
        raise KVUnsupportedError("RoPE KV requires explicitly scheduled packed rows")
    runtime = cache.runtime
    if runtime.device.type != "cuda" or runtime.dtype != torch.bfloat16:
        raise KVUnsupportedError("RoPE KV requires CUDA SM89 BF16")
    from ..attention.paged.native_varlen_research import NativeVarlenResearchBackend
    provider = runtime._provider_admission
    writer = runtime.kv_kernel_backend
    if (type(provider) is not NativeVarlenResearchBackend or runtime.attention_backend is not provider
            or provider.plan.attention_mode != "bucketed_sdpa" or provider.plan.target.sm != "sm89"
            or type(writer) is not NativeCUDAKVWriter or writer.architecture != "sm89"
            or writer.device_index != runtime.device.index or runtime.active_tier_enabled
            or runtime.selection.name != "dense" or layer >= runtime.layer_count):
        raise KVUnsupportedError("RoPE KV requires the original SM89 Native bucketed writer")
    provider.verify_runtime_writer(runtime)
    return runtime


def append_rotary(cache, layer, query, key, value, rotary, position_ids):
    """Rotate Q and K while appending K/V. Return BHTD Q plus a diagnostic K if requested."""
    from ..parallel_topology import LocalLayerKVCache
    global_layer = layer
    if type(cache) is LocalLayerKVCache:
        layer, cache = cache._local(layer), cache.cache
        if (type(cache) is RaggedBatchKVCache and cache.runtime.device.type == "cpu"
                and getattr(cache, "_pipeline_cpu_rotary", False) is True):
            if (not dense_fusion.enabled("rope_kv") or not cache.use_sdpa_projection
                    or cache.runtime.dtype != torch.bfloat16 or query.device.type != "cpu"):
                raise KVUnsupportedError("invalid explicit CPU rotary reference")
            cache.scheduled_step().check_positions(position_ids, query.device)
            q, k, v = (t.squeeze(0).transpose(0, 1) for t in (query, key, value))
            cos, sin = rotary(value, position_ids)
            receiver = _receiver.get()
            if receiver is not None:
                receiver(global_layer, q, k, v, cos, sin, position_ids)
            # Explicit CPU oracle plus original generation-checked CPU writer.
            # Never claim this is a native fused CUDA submission.
            with dense_fusion.region("rope_kv", global_layer):
                qr, kr = cpu_rotary(q, k, cos, sin)
                result_key = kr.transpose(0, 1).unsqueeze(0)
                cache.append_only(layer, result_key, value)
            dense_fusion.record("rope_kv", "cpu_rotary_then_append", (q, k, v, cos, sin),
                                (qr, kr), layer=global_layer, local_layer=layer,
                                precision="bf16", kernel="cpu_reference", fused=False)
            return qr.transpose(0, 1).unsqueeze(0), result_key
    runtime = _native(cache, layer)
    if _active.get() is not None:
        raise KVLifecycleError("nested RoPE KV append")
    step = cache.scheduled_step()
    step.check_positions(position_ids, runtime.device)
    stream = torch.cuda.current_stream(runtime.device)
    total = sum(cache.query_lengths)
    for t, heads in ((query, runtime.num_query_heads), (key, runtime.num_kv_heads),
                     (value, runtime.num_kv_heads)):
        if (t.shape != (1, heads, total, runtime.head_dim) or t.device != runtime.device
                or t.dtype != torch.bfloat16):
            raise ValueError("QKV geometry differs from scheduled Native geometry")
    q, k, v = (t.squeeze(0).transpose(0, 1) for t in (query, key, value))
    cos, sin = rotary(value, position_ids)
    mirror = taps.enabled()
    _layout(q, k, v, cos, sin, mirror=mirror)
    call = _Call(cache, layer, step, stream, (q, k, v, cos, sin, position_ids), mirror,
                 global_layer=global_layer)
    receiver = _receiver.get()
    if receiver is not None:
        receiver(global_layer, *call.tensors)
    token = _active.set(call)
    try:
        cache.append_only(layer, key, value, _rotary=call)
        if call.result is None:
            raise KVLifecycleError("missing fused RoPE KV submission")
        qr, kr = call.result
        return qr.transpose(0, 1).unsqueeze(0), None if kr is None else kr.transpose(0, 1).unsqueeze(0)
    finally:
        _active.reset(token)


def validate_append(call, runtime, requests, layer, key, value, lengths):
    """Guard before allocating a page or starting a transaction."""
    if (type(call) is not _Call or _active.get() is not call or call.result is not None
            or call.cache.runtime is not runtime or call.layer != layer
            or call.step is not call.cache.scheduled_step() or call.step.meta.query_lengths != lengths
            or len(requests) != len(call.step.states)
            or any(a is not b for a, b in zip(requests, call.step.states))
            or not key.is_set_to(call.tensors[1]) or not value.is_set_to(call.tensors[2])
            or runtime.device.type != "cuda" or torch.cuda.current_stream(runtime.device) != call.stream):
        raise KVLifecycleError("stale RoPE KV owner, stream or payload")
    call.step.check_positions(call.tensors[-1], runtime.device)


def launch(writer, request, call, stream):
    """Only entered under bound_append after ownership has pinned the targets."""
    if (type(call) is not _Call or _active.get() is not call or call.result is not None
            or type(writer) is not NativeCUDAKVWriter or request.key.device.type != "cuda"
            or call.stream != stream or stream != torch.cuda.current_stream(request.key.device)
            or call.mirror != taps.enabled() or rope_kv_identity() != _IDENTITY):
        raise KVLifecycleError("unbound or changed RoPE KV submission")
    runtime = _native(call.cache, call.layer)
    q, k, v, cos, sin, positions = call.tensors
    call.step.check_positions(positions, q.device)
    if (runtime.kv_kernel_backend is not writer or not request.key.is_set_to(k)
            or not request.value.is_set_to(v) or call.step.meta is not call.cache.work_item_meta):
        raise KVLifecycleError("RoPE KV operands or step changed before launch")
    validate_cuda_layout(request)
    verify_append_call(request, writer)
    kp, vp = request.key_pool_view, request.value_pool_view
    validate_disjoint_pools(kp, vp, q, cos, sin, positions)
    pages, offsets = request.slot_mapping.page_ids, request.slot_mapping.offsets
    workspace = _layout(q, k, v, cos, sin, mirror=call.mirror)
    module = writer._rope_module(q.device)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    mirror = torch.empty(k.shape, device=k.device, dtype=k.dtype) if call.mirror else None
    outputs = (out, kp, vp) + ((mirror,) if call.mirror else ())
    inputs = (q, k, v, cos, sin, positions, pages, offsets)
    for t in (*inputs, *outputs):
        t.record_stream(stream)
    # Positions were consumed by the actual model rotary embedding. Its samples
    # are already in live token order, with no prompt-relative re-indexing.
    args = tuple((ctypes.c_void_p, t.data_ptr()) for t in (q, k, v, cos, sin, pages, offsets, out, kp, vp))
    args += ((ctypes.c_void_p, mirror.data_ptr() if call.mirror else 0),)
    args += tuple((ctypes.c_longlong, t.stride(0)) for t in (q, k, v))
    tokens, heads, dim = q.shape
    kv = k.size(1)
    args += tuple((ctypes.c_int, n) for n in (tokens, heads, kv, request.page_size, dim))
    threads = ((dim // 2 + 31) // 32) * 32
    with dense_fusion.region("rope_kv", call.global_layer):
        if torch.cuda.current_stream(q.device) != stream:
            raise KVLifecycleError("RoPE KV stream escaped before submission")
        module.launch(_IDENTITY["name"], (tokens, heads + kv, 1), (threads, 1, 1), stream.cuda_stream, args)
    call.result = (out, mirror)
    dense_fusion.record("rope_kv", _IDENTITY["name"], inputs, outputs, layer=call.global_layer,
                        precision="bf16", identity=dict(_IDENTITY), workspace=workspace,
                        stream=int(stream.cuda_stream), mirror=call.mirror)
