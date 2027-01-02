"""Bounded HND Gather for the explicit bucketed Native route.

Ownership holds all selected page generations pinned until the caller's CUDA
event completes. The Gather has no private stream, persistent buffers or cache.
"""
from dataclasses import dataclass, replace

import torch

from ...kv.errors import KVUnsupportedError
from ...kv.slot_mapping import validate_disjoint_pools, validate_pool_extent
from .native_varlen_pack import IDX64, SEQ32, validate_packing_shape


def bucketed_breakdown(n, context, max_q, total_q, q_heads, kv_heads, head_dim, dtype_bytes, page_size,
                       *, nested_decode=False):
    from tools.t08_sdpa_geometry import bucketed_breakdown as shared
    return shared(n, context, max_q, total_q, q_heads, kv_heads, head_dim, dtype_bytes, page_size,
                  nested_decode=nested_decode, check_packing=validate_packing_shape, seq32=SEQ32, idx64=IDX64)


def bucketed_workspace(n, context, max_q, total_q, q_heads, kv_heads, head_dim, dtype_bytes, page_size,
                       *, nested_decode=False):
    return bucketed_breakdown(n, context, max_q, total_q, q_heads, kv_heads, head_dim,
                              dtype_bytes, page_size, nested_decode=nested_decode)["total_bytes"]


def _require(condition, reason):
    if not condition:
        raise KVUnsupportedError(reason)


@dataclass(frozen=True)
class _PinnedRows:
    handles: tuple
    owners: tuple
    layer: int
    ownership: object
    pinset: object


def _live_binding(request):
    bound = getattr(request, "workspace", None)
    device = request.key_pool_view.device
    if bound is None and device.type == "cpu":
        return
    _require(type(bound) is _PinnedRows, "missing pinned bucket owners")
    state = bound.ownership
    if state is None and device.type == "cpu":
        return
    _require(state is not None and state.attention_pins[bound.layer] is bound.pinset
             and len(bound.pinset) == len(bound.handles)
             and all(a is b for a, b in zip(bound.pinset, bound.handles)),
             "bucket attention pins changed or released")
    if device.type == "cuda":
        _require(state.device == device and state._attention_streams.get(bound.layer)
                 == torch.cuda.current_stream(device), "missing or changed bucket attention stream")


def bind_bucket_pages(request, owners, handles, layer, *, ownership=None):
    """Join the private dense batch to its exact generation-checked pins."""
    batch = request.batch_view
    _require(batch.layer == layer and tuple(x.request_id for x in owners) == batch.request_ids
             and tuple(x.layer_lengths[layer] for x in owners) == batch.host_sequence_lengths,
             "bucket owner or layer changed")
    expected = tuple(h for owner, length in zip(owners, batch.host_sequence_lengths, strict=True)
                     for h in owner.block_table.handles[:(length + request.page_size - 1) // request.page_size])
    _require(len(expected) == len(handles) and all(a is b for a, b in zip(expected, handles)),
             "bucket selection differs from live handles")
    pins = ownership.attention_pins[layer] if ownership is not None else None
    request = replace(request, workspace=_PinnedRows(expected, batch.request_ids, layer, ownership, pins))
    _live_binding(request)
    return request


def _snapshot(request):
    """One checked metadata readback for both views, generations and append slots."""
    b = request.batch_view
    n = b.batch_size
    length = b.host_sequence_lengths
    _require(type(length) is tuple and len(length) == n and n > 0 and b.page_size == request.page_size
             and type(b.page_size) is int and b.page_size > 0
             and all(type(x) is int and 0 < x <= SEQ32 for x in length), "missing bounded bucket lengths")
    pages = sum((s + b.page_size - 1) // b.page_size for s in length)
    _require(pages <= request.key_pool_view.shape[0], "bucket page extent exceeds pool")
    tokens = request.query.shape[0]
    slots = b.slot_mapping
    _require(slots.token_count in (0, tokens), "bucket slot count")
    vectors = [(b.query_indptr, n+1), (b.query_lengths, n), (b.sequence_lengths, n),
               (b.query_positions, tokens), (b.tail_valid_tokens, n),
               (b.block_table_indptr, n+1), (b.flat_block_table, pages),
               (b.flat_logical_block_ids, pages), (b.flat_page_valid_tokens, pages),
               (request.block_table_indptr, n+1), (request.flat_block_table, pages),
               (request.logical_block_ids, pages), (request.page_valid_tokens, pages),
               (slots.page_ids, slots.token_count), (slots.offsets, slots.token_count)]
    if request.workspace is not None:
        vectors.append((getattr(b, "flat_page_generations", None), pages))
    unique = {}
    for t, count in vectors:
        _require(isinstance(t, torch.Tensor) and t.shape == (count,) and t.layout == torch.strided
                 and t.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                 and t.device == request.query.device,
                 "invalid bucket metadata vector")
        unique[id(t)] = t
    packed = torch.cat([t.to(dtype=torch.int64) for t in unique.values()]).tolist()
    data, cursor = {}, 0
    for key, t in unique.items():
        stop = cursor + t.numel()
        data[key] = tuple(packed[cursor:stop])
        cursor = stop

    def read_vector(tensor, count, name):
        values = data.get(id(tensor))
        _require(values is not None and len(values) == count, "unbound bucket " + name)
        return values

    return read_vector


def bucketed_rows(request):
    """Snapshot only under current ownership. Do not cache across calls or epochs."""
    from .reference import _gather_sdpa_rows, CPUChunkedPrefillInput
    from .abi import PagedAttentionInput

    chunk = (type(request) is CPUChunkedPrefillInput and request.query.device.type == "cpu"
             and request.query.dtype == torch.bfloat16)
    _require((type(request) is PagedAttentionInput or chunk) and request.return_logsumexp is False
             and request.query.dtype == request.key_pool_view.dtype
             and request.output_dtype == request.kv_dtype, "requires exact dense bucket input")
    _live_binding(request)
    read = _snapshot(request)
    rows = _gather_sdpa_rows(request, exact_dense=True, read_vector=read)
    bound = request.workspace
    if bound is not None:
        batch = request.batch_view
        generations = getattr(batch, "flat_page_generations", None)
        _require(type(bound) is _PinnedRows and bound.owners == batch.request_ids
                 and batch.layer == bound.layer and generations is not None
                 and generations.dtype == torch.int64 and generations.shape == (len(bound.handles),)
                 and read(generations, len(bound.handles), "generations") == tuple(h.generation for h in bound.handles)
                 and tuple(p for row in rows for p, _, _ in row.pages) == tuple(h.page_id for h in bound.handles),
                 "stale or unbound bucket page generation")
    # Most attention metadata has empty slots (writes have already been
    # validated separately). If supplied, require every terminal position.
    slots = request.batch_view.slot_mapping
    if slots.token_count:
        expected = [(row.pages[pos // request.page_size][0], pos % request.page_size)
                    for row in rows for pos in row.positions]
        _require(all(t.dtype in (torch.int32, torch.int64) and t.shape == (len(expected),)
                     for t in (slots.page_ids, slots.offsets)), "invalid bucket append mapping")
        actual = list(zip(read(slots.page_ids, len(expected), "slots"),
                          read(slots.offsets, len(expected), "offsets"), strict=True))
        _require(actual == expected, "bucket append mapping is not a terminal span")
    return rows


def has_integral_spans(bucket):
    # A dataclass comparison alone admits scalar aliases such as 1.0 and True.
    return (type(bucket.max_q) is type(bucket.max_kv) is type(bucket.kv_pad) is int
            and type(bucket.q_lengths) is type(bucket.kv_lengths) is tuple
            and all(type(x) is int for x in bucket.q_lengths + bucket.kv_lengths))


def prepare_gather(request, rows):
    """Build a call-local reader of checked rows. No CPU loop over live tokens.

    Flatten only HND's contiguous last dimension. Each bucket has one int64
    index shared by the K and V reads. Padding indexes the owner's last *live*
    token, never an invalid tail, page zero or a neighbouring request.
    """
    key, value = request.key_pool_view, request.value_pool_view
    _live_binding(request)
    heads, page, dim = request.num_kv_heads, request.page_size, request.head_dim
    _require(rows and key.ndim == 4 and key.shape == value.shape
             and key.shape[1:] == (heads, page, dim)
             and key.device == value.device and key.dtype == value.dtype
             and key.device.type in ("cpu", "cuda") and key.is_floating_point()
             and (not key.is_cuda or key.dtype == torch.bfloat16)
             and all(x.layout == torch.strided and x.is_contiguous() for x in (key, value)),
             "expected matching contiguous HND page pools")
    validate_pool_extent(key.shape[0], heads, page, dim, key.element_size())
    validate_disjoint_pools(key, value)
    seen, ids, spans, queries = set(), [], [], []
    for row in rows:
        s, q = row.visible_length, row.query_length
        _require(type(s) is type(q) is int and 1 <= q <= s <= SEQ32
                 and len(row.pages) == (s + page - 1) // page, "invalid bucket page count")
        pages = []
        for block, (p, logical, valid) in enumerate(row.pages):
            _require(type(p) is type(logical) is type(valid) is int and 0 <= p < len(key)
                     and logical == block and valid == min(page, s - block * page),
                     "invalid bucket page or tail")
            _require(p not in seen, "bucket owners share a physical page")
            seen.add(p)
            pages.append(p)
        ids.append(tuple(pages))
        spans.append(s)
        queries.append(q)
    device = key.device
    stream = torch.cuda.current_stream(device) if key.is_cuda else None

    def gather(bucket):
        _live_binding(request)
        indices = bucket.indices
        _require(type(indices) is tuple and indices and len(set(indices)) == len(indices)
                 and all(type(i) is int and 0 <= i < len(ids) for i in indices),
                 "missing or duplicate bucket owner")
        lengths = tuple(spans[i] for i in indices)
        q = tuple(queries[i] for i in indices)
        _require(has_integral_spans(bucket)
                 and lengths == bucket.kv_lengths and bucket.q_lengths == q
                 and bucket.max_kv == max(lengths) and bucket.max_q == max(q),
                 "bucket lengths changed after admission")
        if stream is not None:
            _require(torch.cuda.current_stream(device) == stream, "bucket stream changed")
            key.record_stream(stream)
            value.record_stream(stream)
        b, s = len(indices), max(lengths)
        blocks = (s + page - 1) // page
        # A compact B x (1 + pages) descriptor from the frozen snapshot. No
        # mutable page-table dereference after validation or per-token H2D.
        table = [(spans[i], *ids[i], *([ids[i][-1]] * (blocks-len(ids[i])))) for i in indices]
        descriptor = torch.tensor(table, dtype=torch.int64, device="cpu").to(device, non_blocking=True)
        length = descriptor[:, :1]
        pos = torch.arange(s, dtype=torch.int64, device=device).unsqueeze(0)
        safe = torch.minimum(pos, length - 1)
        physical = descriptor[:, 1:].gather(1, safe // page)
        base = physical.mul_(heads * page).add_(safe.remainder(page))
        head_offsets = torch.arange(heads, dtype=torch.int64, device=device).mul_(page)
        index = (base.unsqueeze(-1) + head_offsets).reshape(-1)
        invalid = (pos >= length).view(b, s, 1, 1) if min(lengths) < s else None

        def read(pool):
            out = torch.index_select(pool.view(-1, dim), 0, index).view(b, s, heads, dim)
            if invalid is not None:
                out.masked_fill_(invalid, 0)
            return out

        return read(key), read(value)

    return gather
