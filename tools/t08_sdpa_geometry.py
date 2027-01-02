"""Shared shape-only SDPA planning. No tensor, model, device, or launch dependencies."""
from math import sqrt
from types import SimpleNamespace


def _bucket(indices, qs, ss, factory=SimpleNamespace):
    ids = tuple(sorted(indices))
    q, s = tuple(qs[i] for i in ids), tuple(ss[i] for i in ids)
    # Full prompts can share an implicit upper-left triangle despite right
    # padding. A terminal Q1 can omit the mask only if all keys are live.
    kind = ("none" if max(q) == 1 and min(s) == max(s)
            else "causal" if q == s else "suffix")
    return factory(indices=ids, q_lengths=q, kv_lengths=s, max_q=max(q), max_kv=max(s),
                   mask_kind=kind, kv_pad=0)


def plan_buckets(query_lengths, sequence_lengths, *, phase, factory=SimpleNamespace):
    """Group by actual lengths, without rounding to fixed power-of-two bins.

    Bound both the padded Q/KV tokens (1.5x) and the rectangular score
    volume (1.75x). A single outlier cannot exceed twice the shortest
    dimension in its group. Planning is O(n log n) even for dynamic widths.
    """
    q, s = tuple(query_lengths), tuple(sequence_lengths)
    if (phase not in ("prefill", "decode") or not q or len(q) != len(s)
            or any(type(x) is not int or type(y) is not int or not 1 <= x <= y
                   or (phase == "decode" and (x != 1 or y < 2)) for x, y in zip(q, s))):
        raise ValueError("expected positive terminal spans and explicit Prefill or Q1 Decode")
    order = sorted(range(len(q)), key=q.__getitem__)
    buckets = []
    start = 0
    while start < len(q):
        stop = start+1
        while stop < len(q) and q[order[stop]] <= 2*q[order[start]]:
            stop += 1
        ids = []
        max_q = total_q = total_s = area = 0
        for i in sorted(order[start:stop], key=lambda j: (s[j], q[j], j)):
            b, m = len(ids)+1, max(max_q, q[i])
            if ids and (b > 65535 or s[i] > 2*s[ids[0]]
                        or 2*b*m > 3*(total_q+q[i]) or 2*b*s[i] > 3*(total_s+s[i])
                        or 4*b*m*s[i] > 7*(area+q[i]*s[i])):
                buckets.append(_bucket(ids, q, s, factory))
                ids = []
                max_q = total_q = total_s = area = 0
            ids.append(i)
            max_q = max(max_q, q[i])
            total_q += q[i]
            total_s += s[i]
            area += q[i]*s[i]
        buckets.append(_bucket(ids, q, s, factory))
        start = stop
    return tuple(buckets)


def _cpu_rectangle(indices, qs, ss, width, factory=SimpleNamespace):
    kind = ("none" if max(qs) == 1 and min(ss) == width
            else "causal" if qs == ss else "suffix")
    return factory(indices=indices, q_lengths=qs, kv_lengths=ss, max_q=max(qs), max_kv=max(ss),
                   mask_kind=kind, kv_pad=width-max(ss))


def _cpu_slices(bucket, prompts, factory=SimpleNamespace, unsupported=ValueError):
    """Respect the CPU BF16 reduction extent without exposing future keys.

    Suffix padding past a reduction boundary can change even the unmasked
    outputs. A partial chunk need only extend to the next 16-column group,
    capped by its real prompt. If that group straddles two different ends,
    let each shorter owner finish in the first rectangle. Longer owners
    contribute only a common, complete reduction prefix to that operation.
    Their remaining queries use their own KV extent in a second real batch.
    """
    ids, qs, ss = bucket.indices, bucket.q_lengths, bucket.kv_lengths
    ends = tuple(min(s+(-s) % 16, prompts[i]) for i, s in zip(ids, ss))
    if any(end < s for end, s in zip(ends, ss)):
        raise unsupported("prompt shorter than the visible CPU prefix")
    lo, hi = min(ends), max(ends)
    if lo == hi:
        return (_cpu_rectangle(ids, qs, ss, hi, factory),)
    if len(set(ends)) != 2 or len({s-q for s, q in zip(ss, qs)}) != 1:
        return (bucket,)
    upper = tuple(i for i, end in zip(ids, ends) if end == hi)
    # Keep whole 16-lane units, or an 8-lane half for a short first tile.
    boundary = lo-lo % 16 if lo >= 16 else lo-lo % 8
    start = ss[0]-qs[0]
    if len(upper) < 2 or not start < boundary < min(s for s, e in zip(ss, ends) if e == hi):
        return (bucket,)
    front = tuple(s if e == lo else boundary for s, e in zip(ss, ends))
    back = tuple(s for s, e in zip(ss, ends) if e == hi)
    return (_cpu_rectangle(ids, tuple(s-start for s in front), front, lo, factory),
            _cpu_rectangle(upper, tuple(s-boundary for s in back), back, hi, factory))


def cpu_prefill_buckets(buckets, *, phase, prompts=None, factory=SimpleNamespace, unsupported=ValueError):
    """No singleton splits or duplicated live queries. CUDA and Decode never enter."""
    if phase != "prefill":
        return buckets
    if prompts is None:
        prompts = {i: s for b in buckets for i, s in zip(b.indices, b.kv_lengths)}
    result = []
    for b in buckets:
        pieces = _cpu_slices(b, prompts, factory, unsupported)
        # Preserve the original token and area ceilings across the entire
        # logical bucket. Charge each physical Gather separately in the trace.
        q = sum(len(p.indices)*p.max_q for p in pieces)
        s = max(p.max_kv+p.kv_pad for p in pieces)
        area = sum(len(p.indices)*p.max_q*(p.max_kv+p.kv_pad) for p in pieces)
        if (2*q > 3*sum(b.q_lengths) or 2*len(b.indices)*s > 3*sum(b.kv_lengths)
                or 4*area > 7*sum(q*s for q, s in zip(b.q_lengths, b.kv_lengths))):
            pieces = (b,)
        result.extend(pieces)
    return tuple(result)


def _cpu_query_tile(length):
    # PyTorch 2.4 CPU FlashAttentionKernel.cpp selects by *call* width.
    return 32 if length < 192 else 64 if length < 768 else 256


def _cpu_prefill_padding(start, end, prompt, unsupported=ValueError):
    """Align CPU BF16 reduction shapes, including a partial final Q tile.

    A chunk and a whole prompt can select different query tile sizes. Copying
    a 33-row tail into a 33-row call splits it into 32 + 1, even when the
    whole call uses one 33-row tile. Use complete 32-row units for regular
    rows. Preserve a short terminal tile only if the whole call has one.
    """
    if type(prompt) is not int or not 0 <= start < end <= prompt:
        raise unsupported("inconsistent CPU prefill span")
    kv_pad = min((-end) % 512, prompt - end)
    tail = prompt % _cpu_query_tile(prompt)
    regular_end = prompt
    if 0 < tail < 32:
        regular_end = prompt - tail
        if end > regular_end:
            # Prepend complete tiles of the actual dispatch size. Rounding
            # up can cross a dispatch threshold, so recheck the result.
            prefix = max(0, regular_end - start)
            size = prefix + tail
            while True:
                tile = _cpu_query_tile(size)
                size = prefix + (-prefix) % tile + tail
                if _cpu_query_tile(size) == tile:
                    return size - (prompt - start), prompt - end, kv_pad
    limit = min(end + kv_pad, regular_end)
    width = end - start
    extra = min((-width) % 32, limit - width)
    right = min(extra, limit - end)
    return extra - right, right, kv_pad


def bucketed_breakdown(n, context, max_q, total_q, q_heads, kv_heads, head_dim, dtype_bytes, page_size,
                       *, nested_decode=False, check_packing=None, seq32=(1 << 31)-1, idx64=(1 << 63)-1):
    """Upper bound across all buckets, including prior outputs and allocator slack.

    Use the entire B x max(Q) and B x max(KV) rectangle even if a bucket
    splits. No budget discount for reuse or for masking an unpopulated lane.
    The CUDA route admits fused SDPA only, never the quadratic math backend.
    """
    if (type(nested_decode) is not bool or any(type(v) is not int or not 0 < v <= seq32 for v in
            (n, context, max_q, total_q, q_heads, kv_heads, head_dim, dtype_bytes, page_size))
            or q_heads % kv_heads or dtype_bytes not in (2, 4, 8) or max_q > context
            or not max(n, max_q) <= total_q <= n * max_q):
        raise ValueError("invalid bucketed attention dimensions")
    q, s = n * max_q, n * context
    if nested_decode:
        if check_packing is None:
            raise ValueError("nested Decode requires a packing validator")
        check_packing(n, context, (q_heads, kv_heads, head_dim), page_size)
        if (max_q != 1 or dtype_bytes != 2 or q_heads > 65535
                or s * q_heads * head_dim > seq32):
            raise ValueError("nested Decode requires bounded BF16 Q1 and int32 packed offsets")
    pages = n * ((context + page_size - 1) // page_size)
    if pages > seq32:
        raise ValueError("bucketed page indptr overflow")
    aligned = (context + 7) // 8 * 8
    # Counts are live bytes, not measured process/driver peaks. Include both
    # row-index operands, clamped positions, table lookup, padding and masks.
    parts = dict(
        metadata_bytes=16 * (9*n + 3 + 3*total_q + 7*pages),
        gather_index_bytes=8 * (pages + 2*n + 6*s + kv_heads + 2*s*kv_heads) + s,
        gather_kv_bytes=2 * s * kv_heads * head_dim * dtype_bytes,
        gqa_expanded_kv_bytes=2 * s * q_heads * head_dim * dtype_bytes,
        # Packed source and destination plus padded Q, operator output, and
        # both the gathered and inverse-permuted output copies.
        query_output_bytes=(2*total_q + 4*q) * q_heads * head_dim * dtype_bytes,
        mask_bytes=q * aligned * (2*dtype_bytes + 4),
        position_bytes=8 * (6*q + 3*s + 4*n),
        # Rounded softmax normalizers and FP32 accumulation scratch.
        operator_bytes=4 * q_heads * (n * ((max_q+127)//128*128) + q * head_dim),
    )
    if nested_decode:
        # Gather and both lists of expanded owner slices remain charged above.
        # Reserve separate contiguous nested K/V, Q, output and restacking
        # copies. Include size, stride and offset tables for four tensors and
        # their transposes, plus Q/K cumulative lengths, on host and device.
        parts.update(nested_kv_bytes=2 * s * q_heads * head_dim * dtype_bytes,
                     nested_query_output_bytes=4 * q * q_heads * head_dim * dtype_bytes,
                     nested_metadata_bytes=4 * 2 * 2 * 7 * n * 8 + 2 * 2 * (n + 1) * 4)
    explicit = sum(parts.values())
    guard = max(256 << 10, (explicit + 3) // 4)
    if explicit + guard > idx64:
        raise ValueError("bucketed attention workspace overflow")
    return dict(parts, allocator_guard_bytes=guard, total_bytes=explicit+guard)


def owner_fields(bucket, layer, phase, ids, h, kv):
    b = len(bucket.indices)
    return dict(layer=layer, phase=phase, owner_ids=[ids[j] for j in bucket.indices],
        positions=[s-q for s,q in zip(bucket.kv_lengths, bucket.q_lengths)], indices=bucket.indices,
        q_lengths=bucket.q_lengths, kv_lengths=bucket.kv_lengths, batch_size=b,
        groups=h//kv)


def rectangle_fields(bucket, h, kv, d, *, cpu, lower):
    b = len(bucket.indices)
    key_width = bucket.max_kv + bucket.kv_pad
    qshape, kshape = (b,h,bucket.max_q,d), (b,h,key_width,d)
    suffix = bucket.mask_kind == "suffix"
    masked = suffix and not lower
    logical = h * sum(x*y for x,y in zip(bucket.q_lengths, bucket.kv_lengths))
    scores = h * b * bucket.max_q * key_width
    return dict(q_shape=qshape, k_shape=kshape, v_shape=kshape, output_shape=qshape,
        mask_kind="lower_right" if lower else bucket.mask_kind, is_causal=bucket.mask_kind == "causal",
        mask_shape=(b,1,bucket.max_q,key_width) if masked else None, kv_alignment_columns=bucket.kv_pad,
        mask_bytes=b*bucket.max_q*((key_width+7)//8*8)*2 if masked else 0,
        q_padding_tokens=b*bucket.max_q-sum(bucket.q_lengths),
        kv_padding_tokens=b*key_width-sum(bucket.kv_lengths),
        logical_score_elements=logical, physical_score_elements=scores,
        valid_score_elements=logical-h*sum(x*(x-1)//2 for x in bucket.q_lengths),
        extra_score_elements=scores-logical, scale=1.0/sqrt(d),
        kv_gather_bytes=2*b*bucket.max_kv*kv*d*2,
        gqa_expansion_bytes=0 if h == kv else 2*b*key_width*h*d*2,
        backend="cpu" if cpu else "efficient" if masked else "flash")


def request_fields(layer, phase, owner, p, query_length, h, d, pad, provider, *, lower):
    s = p + query_length
    qshape, kshape = (1,h,query_length+pad[0]+pad[1],d), (1,h,s+pad[2],d)
    masked = bool(any(pad) or p and query_length>1 and not lower)
    fields = dict(point="rank_sdpa", layer=layer, phase=phase, owner_id=owner, start=p, length=query_length, visible=s,
                  masked=masked, is_causal=(p==0 and query_length>1 and not masked),
                  padding=pad, shape=qshape, q_shape=qshape, k_shape=kshape, v_shape=kshape,
                  dtype="torch.bfloat16", provider=provider)
    if lower:
        fields.update(mask_kind="lower_right", backend="flash", mask_bytes=0)
    return fields
