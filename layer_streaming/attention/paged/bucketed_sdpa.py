"""Opt-in physical Dense attention batches. Only terminal contiguous queries.

The input is packed by owner. Each bucket makes one physical attention call
and returns live rows in their original order. Explicit right-aligned Prefill
uses packed THD for different starts. Planning uses only host metadata.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
import math

import torch
import torch.nn.functional as F

from ... import diagnostic_taps as taps
from ...kv.errors import KVUnsupportedError
from .abi import PagedAttentionOutput
from .native_varlen_abi import VARLEN_OP


BUCKETED_TICK = "bucketed_gather_sdpa"
SDPA_OP = "aten::scaled_dot_product_attention"
_observer = ContextVar("bucketed_sdpa_observer", default=None)


@contextmanager
def capture_bucketed_sdpa(callback):
    """Observe the real operands and result immediately after each submission.

    callback(record, q, k, v, additive_mask_or_None, output) runs on the caller's
    thread. These are borrowed tensors. Completion belongs to the KV fence.
    For mask_kind=nested, unbind the batch to inspect each [H,T,D] operand.
    For lower_right, the implicit triangle starts at max_kv - max_q. The
    observer receives no materialized mask. For varlen_lower_right, operands
    have shape [sumT,H,D] and cu_q/cu_k locate their owner boundaries.
    """
    if not callable(callback):
        raise TypeError("expected a physical SDPA observer")
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


@dataclass(frozen=True)
class Bucket:
    indices: tuple
    q_lengths: tuple
    kv_lengths: tuple
    max_q: int
    max_kv: int
    mask_kind: str
    kv_pad: int = 0


def _bucket(indices, qs, ss):
    from tools.t08_sdpa_geometry import _bucket as shared
    return shared(indices, qs, ss, Bucket)


def plan_buckets(query_lengths, sequence_lengths, *, phase):
    from tools.t08_sdpa_geometry import plan_buckets as shared
    return shared(query_lengths, sequence_lengths, phase=phase, factory=Bucket)


def _cpu_rectangle(indices, qs, ss, width):
    from tools.t08_sdpa_geometry import _cpu_rectangle as shared
    return shared(indices, qs, ss, width, Bucket)


def _cpu_slices(bucket, prompts):
    from tools.t08_sdpa_geometry import _cpu_slices as shared
    return shared(bucket, prompts, Bucket, KVUnsupportedError)


def cpu_prefill_buckets(buckets, *, phase, prompts=None):
    from tools.t08_sdpa_geometry import cpu_prefill_buckets as shared
    return shared(buckets, phase=phase, prompts=prompts, factory=Bucket, unsupported=KVUnsupportedError)


def _suffix_bias(bucket, query, starts):
    # Keep the row pitch divisible by 8 for the CUDA efficient-attention
    # backend. Slice after filling to avoid materializing an unaligned copy.
    n, m, s = len(starts), bucket.max_q, bucket.max_kv+bucket.kv_pad
    device = query.device
    bounds = torch.tensor((starts, bucket.kv_lengths), dtype=torch.int64, device="cpu").to(device, non_blocking=True)
    positions = bounds[0, :, None] + torch.arange(m, device=device)
    # An invalid padded query sees the owner's valid prefix. This avoids a
    # fully masked softmax row even on old wheels. Its output is discarded.
    last = torch.minimum(positions, bounds[1, :, None]-1)
    invalid = torch.arange(s, device=device) > last[..., None]
    mask = query.new_zeros(n, 1, m, (s+7)//8*8)[..., :s]
    return mask.masked_fill_(invalid[:, None], float("-inf"))


def _backend(device, kind):
    if device.type == "cpu":
        return "cpu", nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    # Single-backend scopes deliberately fail on unsupported CUDA geometry.
    # Never retry a failed bucket or permit a full math fallback.
    if kind == "suffix":
        return "efficient", sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    return "flash", sdpa_kernel(SDPBackend.FLASH_ATTENTION)


def aligned_suffix(bucket):
    """A common history length puts the same diagonal in every rectangle.

    For each live owner row t, allowed columns end at history+t, always
    strictly before that owner's padded tail. Unequal histories require
    separate diagonals even when the padded shapes are identical.
    """
    offset = bucket.max_kv - bucket.max_q
    return (bucket.mask_kind == "suffix" and not bucket.kv_pad and offset > 0
            and all(s-q == offset for q, s in zip(bucket.q_lengths, bucket.kv_lengths, strict=True)))


def check_lower_right_flash():
    from .native_flash_sdpa import native_flash_op
    from torch.nn.attention.bias import causal_lower_right
    if (not torch.backends.cuda.flash_sdp_enabled() or not callable(causal_lower_right)
            or not callable(getattr(torch.backends.cuda, "can_use_flash_attention", None))):
        raise KVUnsupportedError("lower-right Prefill needs Flash SDPA and its capability check")
    native_flash_op()  # The pinned Flash ABI interprets this causal bias as lower-right.


def _lower_right_attention(q, k, v, scale):
    from torch.backends.cuda import SDPAParams, can_use_flash_attention
    from torch.nn.attention.bias import causal_lower_right
    # The pinned CausalBias dispatcher queries the same unmasked parameters.
    # Require Flash explicitly and disallow implicit head padding or retry.
    if q.size(-1) % 8 or not can_use_flash_attention(SDPAParams(q, k, v, None, 0., False)):
        raise KVUnsupportedError("lower-right Prefill geometry does not support Flash SDPA")
    return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(q.size(2), k.size(2)),
                                          dropout_p=0., is_causal=False, scale=scale)


def _nested_decode(q, k, v, bucket, physical, groups, scale, workspace_bytes):
    """Terminal Q1 attends every visible key. Never include padded page tails.

    Keep Gather in BSHD, trim before GQA and submit a single nested Flash
    SDPA. Unequal lengths live in the operands, without a dense suffix bias.
    """
    n, heads, _, dim = q.shape
    lengths = bucket.kv_lengths
    gathered = 2 * k.numel() * k.element_size()

    def pack(rows):
        pieces = []
        for i, length in enumerate(lengths):
            live = rows[i, :length]
            pieces.append(live.repeat_interleave(groups, dim=1) if groups > 1 else live)
        return torch.nested.as_nested_tensor(pieces).transpose(1, 2)

    query = torch.nested.as_nested_tensor(list(q.transpose(1, 2).unbind())).transpose(1, 2)
    key, value = pack(k), pack(v)
    if taps.enabled():
        for owner, a, b in zip(physical, key.unbind(), value.unbind(), strict=True):
            taps.gathered(owner, a.unsqueeze(0), b.unsqueeze(0), groups)
    backend, context = _backend(q.device, "none")
    with context:
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=None,
                                                dropout_p=0., is_causal=False, scale=scale)
    if not output.is_nested or output.device != q.device or output.dtype != q.dtype:
        raise RuntimeError("expected nested Decode output on the input device")
    rows = output.unbind()
    if len(rows) != n or any(x.shape != (heads, 1, dim) for x in rows):
        raise RuntimeError("nested SDPA changed the Decode batch geometry")
    observer = _observer.get()
    if observer is not None:
        def shapes(tensor):
            return tuple(tuple(item.shape) for item in tensor.unbind())
        scores = heads * sum(lengths)
        record = dict(phase="decode", indices=bucket.indices, owner_ids=physical,
            positions=tuple(s-1 for s in lengths), batch_size=n,
            q_lengths=bucket.q_lengths, kv_lengths=lengths, q_shape=shapes(query),
            k_shape=shapes(key), v_shape=shapes(value), output_shape=shapes(output),
            mask_shape=None, groups=groups, mask_kind="nested", is_causal=False,
            scale=scale, backend=backend, q_padding_tokens=0, kv_padding_tokens=0,
            logical_score_elements=scores, physical_score_elements=scores,
            valid_score_elements=scores, extra_score_elements=0, kv_gather_bytes=gathered,
            kv_alignment_columns=0, gqa_expansion_bytes=0 if groups == 1 else
            2 * scores * dim * q.element_size(), mask_bytes=0, workspace_bytes=workspace_bytes)
        observer(record, query, key, value, None, output)
    return torch.stack(rows).transpose(1, 2)


def check_varlen_span(tokens, heads, dim):
    """Same packed offsets and grid limits as the pinned Native Flash ABI."""
    from .native_varlen_pack import SEQ32
    if (any(type(n) is not int or n <= 0 for n in (tokens, heads, dim))
            or tokens * heads * dim > SEQ32 or heads > 65535 or dim > 256 or dim % 8):
        raise ValueError("packed Prefill exceeds Flash index or head geometry")


def variable_suffix(bucket):
    """A shared causal diagonal cannot express different lengths of history."""
    return bucket.mask_kind == "suffix" and not aligned_suffix(bucket)


def _pack_heads(source, lengths, groups):
    # Trim before expansion. cat writes once from broadcast views into the
    # charged packed K or V tensor. No expanded rectangle or padded key rows.
    pieces = [item[:n].unsqueeze(2).expand(-1, -1, groups, -1)
              for item, n in zip(source.unbind(), lengths, strict=True)]
    return torch.cat(pieces).flatten(1, 2)


def _varlen_prefill(query, offsets, k, v, bucket, physical, groups, scale, workspace_bytes):
    """Submit one packed, bottom-right causal Flash call for the whole bucket."""
    from .native_varlen_abi import native_varlen_flash_op

    op = native_varlen_flash_op()
    lengths, visible = bucket.q_lengths, bucket.kv_lengths
    cu_q = tuple(accumulate(lengths, initial=0))
    cu_k = tuple(accumulate(visible, initial=0))
    q = torch.cat([query.narrow(0, offsets[i], n) for i, n in zip(bucket.indices, lengths, strict=True)])
    key = _pack_heads(k, visible, groups)
    value = _pack_heads(v, visible, groups)
    heads, dim = q.shape[1:]
    if (not q.is_contiguous() or q.size(0) != cu_q[-1]
            or any(t.shape != (cu_k[-1], heads, dim) or not t.is_contiguous() for t in (key, value))):
        raise RuntimeError("invalid packed Flash operands")
    if taps.enabled():
        for i, owner in enumerate(physical):
            span = slice(cu_k[i], cu_k[i+1])
            taps.gathered(owner, key[span].transpose(0,1)[None], value[span].transpose(0,1)[None], groups)
    # Two int32 arrays on host and device fit in the unused dense mask
    # allowance. The current stream orders the copy, launch and KV fence.
    cumulative = torch.tensor((cu_q, cu_k), dtype=torch.int32, device="cpu").to(q.device, non_blocking=True)
    output = op(q, key, value, cumulative[0], cumulative[1], bucket.max_q, bucket.max_kv,
                0., True, False, scale=scale)[0]
    if (output.shape != q.shape or output.dtype != q.dtype or output.device != q.device
            or not output.is_contiguous()):
        raise RuntimeError("unexpected packed Flash output")
    observer = _observer.get()
    if observer is not None:
        logical = heads*sum(x*y for x, y in zip(lengths, visible, strict=True))
        packed_bytes = 2*key.numel()*key.element_size()
        record = dict(phase="prefill", indices=bucket.indices, owner_ids=physical,
            positions=tuple(y-x for x, y in zip(lengths, visible, strict=True)), batch_size=len(physical),
            q_lengths=lengths, kv_lengths=visible, q_shape=tuple(q.shape), k_shape=tuple(key.shape),
            v_shape=tuple(value.shape), output_shape=tuple(output.shape), mask_shape=None, groups=groups,
            mask_kind="varlen_lower_right", is_causal=True, scale=scale, backend="flash",
            operator=VARLEN_OP, cu_q=cu_q, cu_k=cu_k, max_q=bucket.max_q, max_k=bucket.max_kv,
            q_padding_tokens=0, kv_padding_tokens=0, logical_score_elements=logical,
            physical_score_elements=logical, extra_score_elements=0, kv_alignment_columns=0,
            valid_score_elements=logical-heads*sum(x*(x-1)//2 for x in lengths),
            kv_gather_bytes=2*k.numel()*k.element_size(), packed_kv_bytes=packed_bytes,
            gqa_expansion_bytes=packed_bytes if groups > 1 else 0, mask_bytes=0, workspace_bytes=workspace_bytes)
        observer(record, q, key, value, None, output)
    return output


def _gather_checked(gather, bucket, query):
    n, s = len(bucket.indices), bucket.max_kv
    heads, dim = query.shape[1:]
    # Gather only once. Invalid page tails may contain NaNs before masking.
    k, v = gather(bucket)
    if (k.ndim != 4 or k.shape[:2] != (n, s) or k.shape[-1] != dim
            or k.shape != v.shape or k.shape[2] < 1 or heads % k.shape[2]
            or any(x.dtype != query.dtype or x.device != query.device or x.stride(-1) != 1 for x in (k, v))):
        raise ValueError("bucket Gather must return matching [B,S,KVH,D] tensors")
    return k, v, heads//k.shape[2]


def _one(query, offsets, bucket, gather, owners, phase, scale, workspace_bytes, *, visible=None,
         nested_decode=False, lower_right_prefill=False):
    ids = bucket.indices
    n, m, s = len(ids), bucket.max_q, bucket.max_kv
    heads, dim = query.shape[1:]
    starts = tuple(y-x for x, y in zip(bucket.q_lengths, bucket.kv_lengths))
    uniform = min(bucket.q_lengths) == m
    if visible is None and uniform and ids[-1]-ids[0]+1 == n:
        # Common equal-chunk and Decode paths need no padding or copy.
        q = query.narrow(0, offsets[ids[0]], n*m).unflatten(0, (n, m))
    else:
        pieces = [query.narrow(0, offsets[i], length) for i, length in zip(ids, bucket.q_lengths)]
        q = torch.stack(pieces) if uniform else torch.nn.utils.rnn.pad_sequence(pieces, batch_first=True)
    q = q.transpose(1, 2)
    k, v, groups = _gather_checked(gather, bucket, query)
    physical = tuple(owners[i] for i in ids)
    if nested_decode and bucket.mask_kind == "suffix":
        return _nested_decode(q, k, v, bucket, physical, groups, scale, workspace_bytes)
    gathered_bytes = 2*k.numel()*k.element_size()
    if bucket.kv_pad:
        if query.device.type != "cpu" or query.dtype != torch.bfloat16 or phase != "prefill":
            raise KVUnsupportedError("only CPU BF16 Prefill can align KV columns")
        s += bucket.kv_pad
        k = F.pad(k, (0, 0, 0, 0, 0, bucket.kv_pad))
        v = F.pad(v, (0, 0, 0, 0, 0, bucket.kv_pad))
    if groups > 1:
        k = k.repeat_interleave(groups, dim=2)
        v = v.repeat_interleave(groups, dim=2)
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    if taps.enabled():
        for i, (owner, length) in enumerate(zip(physical, bucket.kv_lengths)):
            # A split Prefill emits the full gathered history at its terminal rectangle.
            if visible is None or visible[ids[i]] == length:
                taps.gathered(owner, k[i:i+1, :, :length], v[i:i+1, :, :length], groups)
    kind = "lower_right" if lower_right_prefill and aligned_suffix(bucket) else bucket.mask_kind
    mask = _suffix_bias(bucket, q, starts) if kind == "suffix" else None
    causal = kind == "causal"
    backend, context = _backend(query.device, kind)
    with context:
        if kind == "lower_right":
            output = _lower_right_attention(q, k, v, scale)
        else:
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.,
                                                    is_causal=causal, scale=scale)
    if output.shape != q.shape or output.dtype != q.dtype or output.device != q.device:
        raise RuntimeError("SDPA returned different physical geometry")
    observer = _observer.get()
    if observer is not None:
        logical = heads*sum(x*y for x, y in zip(bucket.q_lengths, bucket.kv_lengths))
        record = dict(phase=phase, indices=ids, owner_ids=physical, positions=starts,
            batch_size=q.shape[0], q_lengths=bucket.q_lengths, kv_lengths=bucket.kv_lengths,
            q_shape=tuple(q.shape), k_shape=tuple(k.shape), v_shape=tuple(v.shape),
            output_shape=tuple(output.shape), mask_shape=None if mask is None else tuple(mask.shape),
            groups=groups, mask_kind=kind, is_causal=causal, scale=scale, backend=backend,
            q_padding_tokens=n*m-sum(bucket.q_lengths), kv_padding_tokens=n*s-sum(bucket.kv_lengths),
            logical_score_elements=logical, physical_score_elements=heads*n*m*s,
            valid_score_elements=logical-heads*sum(x*(x-1)//2 for x in bucket.q_lengths),
            extra_score_elements=heads*n*m*s-logical, kv_gather_bytes=gathered_bytes,
            kv_alignment_columns=bucket.kv_pad,
            gqa_expansion_bytes=0 if groups == 1 else 2*k.numel()*k.element_size(),
            mask_bytes=0 if mask is None else n*mask.stride(0)*mask.element_size(),
            workspace_bytes=workspace_bytes)
        observer(record, q, k, v, mask, output)
    return output.transpose(1, 2)


def execute_bucketed(query, buckets, gather, *, owner_ids, phase, scale=None, workspace_bytes=None,
                     nested_decode=False, lower_right_prefill=False, _observed_widths=None, _operators=None):
    """Apply the canonical plan to [sumQ,H,D]. gather(bucket) returns K,V in BSHD."""
    from .bucketed_kv import has_integral_spans

    owners, buckets = tuple(owner_ids), tuple(buckets)
    count = len(owners)
    if type(nested_decode) is not bool or nested_decode and (not query.is_cuda or phase != "decode"):
        raise ValueError("nested Decode requires an explicit CUDA Decode selection")
    if type(lower_right_prefill) is not bool or lower_right_prefill and (
            not query.is_cuda or phase != "prefill" or query.dtype != torch.bfloat16 or query.size(-1) % 8):
        raise ValueError("lower-right Prefill requires aligned CUDA BF16 heads")
    if lower_right_prefill:
        check_lower_right_flash()
    if (not count or len(set(owners)) != count or any(type(x) is not int or x < 0 for x in owners)
            or not callable(gather) or query.ndim != 3 or min(query.shape) < 1 or query.stride(-1) != 1
            or query.device.type not in ("cpu", "cuda") or not query.is_floating_point()
            or (query.is_cuda and query.dtype != torch.bfloat16)):
        raise ValueError("invalid packed Dense query or owners")
    q, s = [0]*count, [0]*count
    for bucket in buckets:
        if not has_integral_spans(bucket):
            raise ValueError("attention bucket spans must be host integers")
        for i, length, visible in zip(bucket.indices, bucket.q_lengths, bucket.kv_lengths, strict=True):
            if type(i) is not int or not 0 <= i < count or q[i]:
                raise ValueError("duplicate or unknown bucket owner")
            q[i], s[i] = length, visible
    if buckets != plan_buckets(q, s, phase=phase) or query.shape[0] != sum(q):
        raise ValueError("incomplete or noncanonical attention plan")
    if scale is None:
        scale = 1/math.sqrt(query.shape[-1])
    if type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("expected finite positive attention scale")
    if lower_right_prefill:
        for bucket in buckets:
            if variable_suffix(bucket):
                check_varlen_span(sum(bucket.kv_lengths), *query.shape[1:])
    offsets = [0]
    for length in q:
        offsets.append(offsets[-1]+length)
    result = [None]*count
    for bucket in buckets:
        if lower_right_prefill and variable_suffix(bucket):
            k, v, groups = _gather_checked(gather, bucket, query)
            ids = tuple(owners[i] for i in bucket.indices)
            packed = _varlen_prefill(query, offsets, k, v, bucket, ids, groups, float(scale), workspace_bytes)
            del k, v
            if _observed_widths is not None:
                _observed_widths.append(len(bucket.indices))
            if _operators is not None:
                _operators.append(VARLEN_OP)
            if len(buckets) == 1:
                return packed
            for i, piece in zip(bucket.indices, packed.split(bucket.q_lengths), strict=True):
                result[i] = piece
            continue
        values = _one(query, offsets, bucket, gather, owners, phase, float(scale), workspace_bytes,
                      nested_decode=nested_decode, lower_right_prefill=lower_right_prefill)
        if _observed_widths is not None:
            _observed_widths.append(values.shape[0])
        if _operators is not None:
            _operators.append(SDPA_OP)
        if len(buckets) == 1 and min(q) == bucket.max_q:
            return values.contiguous().view(query.shape)
        for row, i in enumerate(bucket.indices):
            result[i] = values[row, :q[i]]
    return torch.cat(result, dim=0)


def _run(request, phase, buckets, gather, provider, breakdown, nested_decode, lower_right_prefill):
    widths, operators = [], []
    output = execute_bucketed(request.query, buckets, gather, owner_ids=request.batch_view.request_ids,
                              phase=phase, scale=float(request.softmax_scale), workspace_bytes=breakdown["total_bytes"],
                              nested_decode=nested_decode, lower_right_prefill=lower_right_prefill,
                              _observed_widths=widths, _operators=operators)
    return _finish(output, widths, buckets, provider, phase, breakdown, operators=operators)


def operator_identity(operators):
    """Keep a homogeneous route scalar and preserve the ordered calls on a mixed route."""
    return operators[0] if len(set(operators)) == 1 else tuple(operators)


def _finish(output, widths, buckets, provider, phase, breakdown, *, operators=None):
    if operators is None:
        operators = [SDPA_OP]*len(buckets)
    if len(operators) != len(widths):
        raise KVUnsupportedError("unbound bucketed attention operators")
    if widths != [len(b.indices) for b in buckets]:
        raise KVUnsupportedError("physical SDPA widths differ from planned rectangles")
    return PagedAttentionOutput(output, None, dict(
        provider=provider, phase=phase, native_tick=BUCKETED_TICK, native_op=operator_identity(operators),
        attention_batch_sizes=tuple(widths), attention_batch_size=max(widths), attention_operator_calls=len(widths),
        workspace_bytes=breakdown["total_bytes"], workspace_breakdown=breakdown,
        full_kv_workspace=True, full_score_matrix=False))


def _run_cpu_prefill(request, rows, buckets, provider, breakdown):
    """Each physical rectangle reads checked live pages and writes disjoint output rows."""
    from .bucketed_kv import prepare_gather
    owners = request.batch_view.request_ids
    visible = tuple(row.visible_length for row in rows)
    query = request.query
    output = torch.empty_like(query)
    cursor = [row.query_start for row in rows]
    widths = []
    for bucket in buckets:
        selected = list(rows)
        for index, q, s in zip(bucket.indices, bucket.q_lengths, bucket.kv_lengths):
            row = rows[index]
            first = row.query_start + s-q-(row.visible_length-row.query_length)
            if first != cursor[index] or first+q > row.query_end or s > row.visible_length:
                raise KVUnsupportedError("CPU Prefill slice would repeat or omit live queries")
            page = request.page_size
            pages = tuple((pid, logical, min(n, s-logical*page))
                          for pid, logical, n in row.pages[:(s+page-1)//page])
            selected[index] = replace(row, query_start=first, query_end=first+q, pages=pages,
                                      visible_length=s, positions=row.positions[first-row.query_start:
                                                                                 first-row.query_start+q])
        result = _one(query, cursor, bucket, prepare_gather(request, selected), owners,
                      "prefill", float(request.softmax_scale), breakdown["total_bytes"], visible=visible)
        widths.append(result.shape[0])
        for offset, index in enumerate(bucket.indices):
            item = selected[index]
            output[item.query_start:item.query_end].copy_(result[offset, :item.query_length])
            cursor[index] = item.query_end
        del result
    if cursor != [row.query_end for row in rows]:
        raise KVUnsupportedError("CPU Prefill left uncomputed rows")
    return _finish(output, widths, buckets, provider, "prefill", breakdown)


def prepare_bucketed(request, rows, budget, phase, provider, *, nested_decode=False, lower_right_prefill=False):
    """Called after the exact dense ownership and absolute-position checks."""
    from .bucketed_kv import bucketed_breakdown, prepare_gather
    if type(nested_decode) is not bool or (nested_decode and (
            phase != "decode" or not request.query.is_cuda or request.query.dtype != torch.bfloat16)):
        raise KVUnsupportedError("nested Decode requires a CUDA BF16 Decode request")
    if type(lower_right_prefill) is not bool or (lower_right_prefill and (
            phase != "prefill" or not request.query.is_cuda or request.query.dtype != torch.bfloat16
            or request.head_dim % 8)):
        raise KVUnsupportedError("lower-right Prefill requires aligned CUDA BF16 heads")
    q = tuple(r.query_length for r in rows)
    s = tuple(r.visible_length for r in rows)
    buckets = plan_buckets(q, s, phase=phase)
    physical = buckets
    if request.query.device.type == "cpu" and request.query.dtype == torch.bfloat16:
        physical = cpu_prefill_buckets(buckets, phase=phase, prompts=getattr(request, "prompt_lengths", None))
    # Reserve the physical rectangle. The unexpanded padded K/V replace the
    # shorter pair before GQA, within gather_kv_bytes + gqa_expanded_kv_bytes.
    capacity = max(b.max_kv+b.kv_pad for b in physical)
    breakdown = bucketed_breakdown(len(rows), capacity, max(q), sum(q), request.num_query_heads,
                                   request.num_kv_heads, request.head_dim, request.key_pool_view.element_size(),
                                   request.page_size, nested_decode=nested_decode)
    if type(budget) is not int or budget < breakdown["total_bytes"]:
        raise KVUnsupportedError("bucketed SDPA " + phase + " workspace exceeds bound")
    if physical != buckets:
        return partial(_run_cpu_prefill, request, rows, physical, provider, breakdown)
    return partial(_run, request, phase, buckets, prepare_gather(request, rows), provider, breakdown,
                   nested_decode, lower_right_prefill)
