"""Independent replay of bucketed G4 SDPA. No torch, allocator or planner imports.

The legacy one-call-per-request route still uses d3_operand_proof. Here the
scheduler, the observed ATen parent, the CUDA backend, the pre-append KV
comparisons and the inverse output mapping must agree for every layer.
"""

from bisect import bisect_right
import math


_FLASH = "aten::_scaled_dot_product_flash_attention"
_EFFICIENT = "aten::_scaled_dot_product_efficient_attention"
_INNER = "aten::_flash_attention_forward"
_STREAMS = ("operands", "sdpa_events", "leaf_events", "operand_checks", "inverse_checks")


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _integer(x, low=1):
    return type(x) is int and x >= low


def _same(value, expected):
    # JSON bool and 1, or 1.0 and 1, cannot stand in for each other.
    if type(value) is not type(expected):
        return False
    if type(expected) is list:
        return len(value) == len(expected) and all(_same(x, y) for x, y in zip(value, expected))
    return value == expected


def _fields(row, **expected):
    for name, value in expected.items():
        _need(name in row and _same(row[name], value), "missing or different SDPA " + name)


def _work(step, geometry):
    _need(type(step) is dict and step.get("attention_mode") == "bucketed_sdpa",
          "expected the explicit bucketed SDPA route")
    _need(type(geometry) in (tuple, list) and len(geometry) == 3 and all(_integer(n) for n in geometry)
          and geometry[0] % geometry[1] == 0, "invalid query or KV head geometry")
    ids, q, s = (step.get(k) for k in ("owners", "input_lengths", "sequence_lengths"))
    _need(all(type(a) is list and a and all(_integer(x) for x in a) for a in (ids, q, s))
          and len(set(ids)) == len(ids) == len(q) == len(s)
          and all(n <= end for n, end in zip(q, s)), "invalid owner or row lengths")
    _fields(step, request_ids=ids, q_lengths=q)
    phase = step.get("phase")
    _need(phase == "prefill" or (phase == "decode" and max(q) == 1 and min(s) > 1),
          "invalid SDPA phase or decode lengths")
    starts = [end - n for end, n in zip(s, q)]
    if "start_positions" in step:
        _fields(step, start_positions=starts)
    positions = step.get("positions")
    _need(type(positions) is list and len(positions) == len(ids), "missing absolute query positions")
    for row, start, count in zip(positions, starts, q):
        _need(type(row) is list and len(row) == count
              and all(_integer(p, 0) and p == start + i for i, p in enumerate(row)),
              "query positions are not the terminal visible suffix")
    if "submitted" in step:
        submitted = step["submitted"]
        _need(type(submitted) is list and len(submitted) == len(ids)
              and all(type(row) is list and len(row) == n and all(_integer(t, 0) for t in row)
                      for row, n in zip(submitted, q)), "SDPA work differs from the submitted query count")
    return ids, q, s


def _buckets(q, s):
    """Recompute bucket membership from frozen logical rows, never the reported plan."""
    by_q = sorted(range(len(q)), key=q.__getitem__)
    lengths = [q[i] for i in by_q]
    first = 0
    while first < len(q):
        stop = bisect_right(lengths, 2 * lengths[first], lo=first)
        candidates = sorted(by_q[first:stop], key=s.__getitem__)  # stable tie break on Q, then row
        group = []
        token_q = token_s = area = max_q = 0
        for i in candidates:
            b = len(group) + 1
            height, width = max(max_q, q[i]), s[i]
            if group and (b > 65535 or width > 2 * s[group[0]]
                          or 2 * b * height > 3 * (token_q + q[i])
                          or 2 * b * width > 3 * (token_s + s[i])
                          or 4 * b * height * width > 7 * (area + q[i] * s[i])):
                yield sorted(group)
                group = []
                token_q = token_s = area = max_q = 0
            group.append(i)
            max_q = max(max_q, q[i])
            token_q += q[i]
            token_s += s[i]
            area += q[i] * s[i]
        yield sorted(group)
        first = stop


def _mask(q, s):
    if max(q) == 1 and min(s) == max(s):
        return "none"
    return "causal" if q == s else "suffix"


def _workspace(q, s, geometry, page_size):
    """Independent BF16 budget replay for the observed page geometry."""
    h, kv, d = geometry
    b, total = len(q), sum(q)
    m, n = b * max(q), b * max(s)
    _need(_integer(page_size) and page_size < 1 << 31, "missing or invalid page size")
    pages = b * ((max(s) + page_size - 1) // page_size)
    indices = 192 * b + 48 + 48 * total + 120 * pages + 73 * n + 8 * kv + 16 * n * kv + 48 * m
    payload = 4 * d * (n * (h + kv) + h * (total + 3 * m))
    bias = 64 * m * ((max(s) + 7) // 8)
    normalizers = 512 * h * b * ((max(q) + 127) // 128)
    live = indices + payload + bias + normalizers
    return live + max(256 << 10, (live + 3) // 4)


def _stream(step, key, layer):
    rows = step.get(key)
    _need(type(rows) is list and rows, "missing SDPA stream " + key)
    previous = -1
    selected = []
    for row in rows:
        _need(type(row) is dict and _integer(row.get("layer"), 0) and row["layer"] >= previous,
              "unattributed or reordered SDPA " + key)
        _need(row.get("fallback", False) is False, "unexpected physical attention fallback")
        previous = row["layer"]
        if previous == layer:
            selected.append(row)
    return selected


def _leaf(leaves, offset, layer, qkv, backend):
    op = _EFFICIENT if backend == "efficient" else _FLASH
    _need(offset < len(leaves), "missing physical SDPA implementation")
    leaf = leaves[offset]
    _fields(leaf, layer=layer, op=op, shapes=qkv, sdpa_input=qkv)
    _need("flash_parent" not in leaf, "unexpected nested SDPA implementation")
    offset += 1
    # The pinned Flash path can also expose its inner BTHD operation.
    if offset < len(leaves) and leaves[offset].get("op") == _INNER:
        _need(op == _FLASH, "inner Flash under a non-Flash operation")
        transposed = [[b, t, h, d] for b, h, t, d in qkv]
        _fields(leaves[offset], layer=layer, flash_parent=True, shapes=transposed + [[], []], sdpa_input=qkv)
        offset += 1
    return offset, leaf["shapes"][0][0]


def verify_tick(step, layer, geometry):
    """Return CUDA leaf widths, in invocation order. Never derive widths from a route label."""
    _need(_integer(layer, 0), "invalid SDPA layer")
    ids, q, s = _work(step, geometry)
    heads, kv_heads, dim = geometry
    groups = heads // kv_heads
    buckets = list(_buckets(q, s))
    records, parents, leaves, comparisons, inverse = (_stream(step, key, layer) for key in _STREAMS)
    _need(len(records) == len(parents) == len(comparisons) == len(buckets) and len(inverse) == 1,
          "missing or extra SDPA calls, comparisons or output mappings")
    _fields(inverse[0], layer=layer, matches=[True] * len(ids))
    bound = _workspace(q, s, geometry, step.get("page_size"))
    seen = set()
    widths = []
    cursor = 0
    for indices, record, parent, check in zip(buckets, records, parents, comparisons, strict=True):
        owners = [ids[i] for i in indices]
        rows = [q[i] for i in indices]
        spans = [s[i] for i in indices]
        starts = [s[i] - q[i] for i in indices]
        b, height, width = len(indices), max(rows), max(spans)
        qkv = [[b, heads, t, dim] for t in (height, width, width)]
        kind = _mask(rows, spans)
        mask = [b, 1, height, width] if kind == "suffix" else None
        backend = "efficient" if mask else "flash"
        logical = heads * sum(n * end for n, end in zip(rows, spans))
        valid = logical - heads * sum(n * (n - 1) // 2 for n in rows)
        physical = heads * b * height * width
        _fields(record, layer=layer, phase=step["phase"], leaf="bucketed_gather_sdpa", verified=True,
                indices=indices, owner_ids=owners, owners=owners, q_lengths=rows, kv_lengths=spans,
                positions=starts, batch_size=b, qkv=qkv, q_shape=qkv[0], k_shape=qkv[1],
                v_shape=qkv[2], output_shape=qkv[0], mask_shape=mask, groups=groups,
                mask_kind=kind, is_causal=kind == "causal", dropout_p=0.0, enable_gqa=False,
                backend=backend, workspace_bytes=bound,
                q_padding_tokens=b * height - sum(rows), kv_padding_tokens=b * width - sum(spans),
                logical_score_elements=logical, valid_score_elements=valid,
                physical_score_elements=physical, extra_score_elements=physical - logical,
                kv_gather_bytes=4 * b * width * kv_heads * dim,
                gqa_expansion_bytes=4 * b * width * heads * dim if groups > 1 else 0,
                mask_bytes=2 * b * height * ((width + 7) // 8 * 8) if mask else 0)
        scale = record.get("scale")
        _need(type(scale) is float and math.isclose(scale, 1 / math.sqrt(dim), rel_tol=1e-12),
              "wrong or missing physical attention scale")
        _fields(parent, layer=layer, qkv=qkv, mask=mask or [])
        _fields(check, layer=layer, owners=owners, matches=[[True] * 4 for _ in owners])
        cursor, actual = _leaf(leaves, cursor, layer, qkv, backend)
        widths.append(actual)
        for owner, start, count in zip(record["owners"], record["positions"], record["q_lengths"]):
            for position in range(start, start + count):
                _need((owner, position) not in seen, "duplicate logical query")
                seen.add((owner, position))
    _need(cursor == len(leaves), "extra SDPA implementation or fallback")
    _need(seen == {(rid, p) for rid, row in zip(ids, step["positions"]) for p in row},
          "missing or wrongly attributed query")
    return widths


def verify_steps(steps, layers, geometry):
    """Validate all streams and layers, including cross-tick position continuity."""
    _need(type(steps) is list and steps and _integer(layers), "missing SDPA work")
    result, next_position = [], {}
    for tick, step in enumerate(steps):
        ids, q, s = _work(step, geometry)
        _fields(step, tick=tick)
        for owner, size, stop in zip(ids, q, s):
            _need(next_position.get(owner, 0) + size == stop, "gap or overlap in query history")
            next_position[owner] = stop
        for key in _STREAMS:
            rows = step.get(key)
            _need(type(rows) is list and len(rows) >= layers and
                  all(type(x) is dict and _integer(x.get("layer"), 0) and x["layer"] < layers for x in rows),
                  "unbound physical attention layer")
        result.append([verify_tick(step, layer, geometry) for layer in range(layers)])
    return result
