"""Dense Q1 Native varlen packing. Host metadata is checked under caller-owned pins."""
from dataclasses import dataclass, fields
import math
from itertools import accumulate

B, PAGE, HKV, HQ, D, MAX_VISIBLE = 2, 16, 8, 32, 128, 64
SEQ32, IDX64 = (1 << 31)-1, (1 << 63)-1
HND = (HKV * PAGE * D, PAGE * D, D, 1)


@dataclass(frozen=True)
class DensePages:
    indptr: tuple
    physical: tuple
    logical: tuple
    valid: tuple


@dataclass(frozen=True)
class Snapshot:
    request_ids: tuple
    host_query: tuple
    host_sequence: tuple
    observed_query: tuple
    observed_sequence: tuple
    query_indptr: tuple
    positions: tuple
    tails: tuple
    append_pages: tuple
    append_offsets: tuple
    batch: DensePages
    selected: DensePages
    exact: bool
    selection: str


@dataclass(frozen=True)
class Lookup:
    flat: tuple
    q_indptr: tuple
    k_indptr: tuple
    max_k: int
    geometry: tuple = (HQ, HKV, D)
    page_size: int = PAGE

    def metrics(self):
        repeated = len(self.flat) * self.geometry[2] * 2 * 2
        descriptor = len(self.flat) * 8
        seq = 4 * (len(self.q_indptr) + len(self.k_indptr))
        return {
            "repeated_kv_payload_bytes": repeated,
            "row_index_bytes": descriptor,
            "cu_seqlens_bytes": seq,
            "known_packing_bytes": repeated + descriptor + seq,
            "compact_kv_temporary_bytes": 0,
            "full_kv_workspace": True,
            "gathers_full_visible_kv": True,
            "kernel_and_allocator_scratch_included": False,
        }


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integers(value, expected, label):
    require(type(value) is tuple and len(value) == expected
            and all(type(x) is int for x in value), f"bad {label} integer tuple")
    return value


def validate_packing_shape(rows, max_visible, geometry, page_size):
    require(type(rows) is int and 1 <= rows < SEQ32, "invalid bounded row count")
    require(type(max_visible) is int and 2 <= max_visible <= SEQ32, "invalid visible bound")
    integers(geometry, 3, "head geometry")
    h, k, d = geometry
    require(0 < k <= h <= SEQ32 and h % k == 0, "invalid query/KV head grouping")
    # BF16, no kernel-side padding adapter. The pinned Flash2 CUDA fwd ABI
    # uses aligned, at-most-256-wide heads. Do not infer GPU qualification.
    require(0 < d <= 256 and d % 8 == 0, "Flash BF16 requires aligned head dimension <= 256")
    require(type(page_size) is int and 1 <= page_size <= SEQ32, "invalid page size")


def workspace_requirement(sizes, geometry, page_size, *, replicas=1):
    """Explicit temporary tensors + conservative metadata/operator allowance.
    Not physical allocator/driver peak or proof of native kernel internals.
    """
    h, _, d = geometry
    n, total = len(sizes)*replicas, sum(sizes)*replicas
    pages = sum((s + page_size-1)//page_size for s in sizes)*replicas
    # BF16 repeated K and V; one int64 flattened gather; two int32 offsets.
    pack = total*h*(4*d+8) + (n+1)*8
    # All host-ABI metadata conversions and concatenation, worst non-aliasing.
    metadata = 16*(9*n+3+6*pages)
    # Output, LSE (rounded query block), RNG and allocator alignment slack.
    aux = n*h*(2*d+128*4) + 65536
    return pack + metadata + aux


def _check_budget(sizes, geometry, page_size, workspace_bytes):
    require(sum(sizes) <= SEQ32, "packed int32 sequence total overflow")
    if workspace_bytes is not None:
        require(type(workspace_bytes) is int and 0 < workspace_bytes <= IDX64
                and workspace_requirement(sizes,geometry,page_size) <= workspace_bytes,
                "packed decode exceeds explicit workspace budget")


def validate_dense_snapshot(snap, pool_pages, *, rows=B, max_visible=MAX_VISIBLE,
                            geometry=(HQ, HKV, D), page_size=PAGE, workspace_bytes=None):
    """Check every row before constructing row indices for either pool."""
    validate_packing_shape(rows, max_visible, geometry, page_size)
    B, PAGE = rows, page_size
    require(type(snap) is Snapshot, "protected Snapshot required")
    require(type(pool_pages) is int and 1 <= pool_pages <= IDX64 // (geometry[1] * PAGE * geometry[2] * 2),
            "invalid or overflowing pool capacity")
    require(snap.exact is True and snap.selection == "dense", "requires exact dense selection")
    for name in ("request_ids", "host_query", "host_sequence", "observed_query",
                 "observed_sequence", "positions", "tails"):
        integers(getattr(snap, name), B, name)
    # The existing host attention ABI normally carries empty SlotMapping
    # (append is separate and protected by Ownership). Never fabricate it.
    append_size = 0 if snap.append_pages == () and snap.append_offsets == () else B
    integers(snap.append_pages, append_size, "append pages")
    integers(snap.append_offsets, append_size, "append offsets")
    require(len(set(snap.request_ids)) == B and all(i >= 0 for i in snap.request_ids),
            f"requires {B} distinct request IDs")
    require(snap.host_query == snap.observed_query == (1,)*B,
            f"requires exactly {B} Q1 rows")
    require(integers(snap.query_indptr, B+1, "query indptr") == tuple(range(B+1)), "bad Q1 boundaries")
    sizes = snap.host_sequence
    require(snap.observed_sequence == sizes and all(2 <= s <= max_visible for s in sizes),
            f"causal decode requires existing visible KV, strictly bounded to {max_visible}")
    _check_budget(sizes,geometry,PAGE,workspace_bytes)
    require(snap.positions == tuple(s-1 for s in sizes), "requires terminal positions")
    lengths = tuple((s + PAGE - 1) // PAGE for s in sizes)
    ptr = tuple(accumulate((0, *lengths)))
    require(type(snap.batch) is type(snap.selected) is DensePages, "requires both page snapshots")
    for view in (snap.batch, snap.selected):
        require(integers(view.indptr, B+1, "page indptr") == ptr, "bad dense page boundaries")
        for name in ("physical", "logical", "valid"):
            integers(getattr(view, name), ptr[-1], name)
    require(snap.batch == snap.selected, "selected pages differ from validated batch")
    p = snap.selected
    require(len(set(p.physical)) == len(p.physical) and all(0 <= page < pool_pages for page in p.physical),
            "out-of-range or shared physical pages")
    for r, (size, count, a, b) in enumerate(zip(sizes, lengths, ptr, ptr[1:])):
        tail = size - PAGE*(count-1)
        require(p.logical[a:b] == tuple(range(count)), "bad dense logical coverage")
        require(p.valid[a:b] == (PAGE,)*(count-1)+(tail,) and snap.tails[r] == tail,
                "bad page validity/tail")
        if append_size:
            require(snap.append_pages[r] == p.physical[b-1] and snap.append_offsets[r] == tail-1,
                    "pending terminal append does not match selected page/offset")
    return sizes,ptr,p


def build_lookup(snap, pool_pages, *, rows=B, max_visible=MAX_VISIBLE,
                 geometry=(HQ,HKV,D), page_size=PAGE, workspace_bytes=None):
    """Validate fresh already-protected host facts, then produce bounded rows."""
    sizes,ptr,p=validate_dense_snapshot(snap,pool_pages,rows=rows,max_visible=max_visible,
                                      geometry=geometry,page_size=page_size,workspace_bytes=workspace_bytes)
    HQ,HKV,_=geometry
    PAGE=page_size
    index = []
    for a,b in zip(ptr,ptr[1:]):
        for page, valid in zip(p.physical[a:b], p.valid[a:b]):
            for position in range(valid):
                index.extend((page*HKV + h//(HQ//HKV))*PAGE+position for h in range(HQ))
    total = sum(sizes)
    require(total <= SEQ32 and len(index) == HQ*total
            and 0 <= min(index) <= max(index) < pool_pages*HKV*PAGE,
            "bad packed bounds")
    return Lookup(tuple(index), tuple(range(rows+1)), tuple(accumulate((0,*sizes))), max(sizes),geometry,page_size)


def _check_buffers(key, value, data_ptr):
    kp, vp = data_ptr(key), data_ptr(value)
    size = math.prod(key.shape) * 2
    require(kp > 0 and vp > 0 and kp % 16 == vp % 16 == 0
            and (kp + size <= vp or vp + size <= kp), "unaligned or overlapping K/V views")


def snapshot_from_protected_request(torch, request, device, *, rows=B, max_visible=MAX_VISIBLE,
                                    geometry=(HQ, HKV, D),page_size=PAGE,workspace_bytes=None):
    """Read checked metadata from an actual pinned PagedAttentionInput.

    Caller must hold Ownership/Location page pins and producer-readiness fences
    on the current stream, and confirm this is the approved *host* execution
    boundary (not DevicePagedAttentionInput). This is not an ownership guard.
    Validates every metadata shape before one bounded host readback.
    """
    validate_packing_shape(rows,max_visible,geometry,page_size)
    B, PAGE = rows,page_size
    batch, selected = request.batch_view, request.selected_pages
    require((request.page_size, request.num_query_heads, request.num_kv_heads,
             request.head_dim, batch.page_size) == (PAGE, *geometry, PAGE)
            and all(type(x) is int for x in (request.page_size, request.num_query_heads,
                    request.num_kv_heads, request.head_dim, batch.page_size)),
            "bad request geometry")
    require(request.causal is True and request.return_logsumexp is False
            and request.kv_dtype == request.output_dtype == "bf16"
            and type(request.softmax_scale) is float
            and request.softmax_scale == 1.0 / math.sqrt(geometry[2]),
            "requires canonical causal BF16 decode without LSE")
    require(selected.exact is True and selected.selection_name == "dense",
            "requires exact dense selected metadata")
    ids = integers(batch.request_ids, B, "request IDs")
    sizes = integers(batch.host_sequence_lengths, B, "host sequence length")
    require(all(2 <= s <= max_visible for s in sizes), "unbounded host lengths")
    _check_budget(sizes,geometry,PAGE,workspace_bytes)
    queries = integers(batch.host_query_lengths, B, "host query length")
    require(queries == (1,)*B, "not Q1 decode")
    n_pages = sum((s+PAGE-1)//PAGE for s in sizes)

    expected = (batch.block_table_indptr, batch.flat_block_table,
                batch.flat_logical_block_ids, batch.flat_page_valid_tokens)
    observed = (selected.block_table_indptr, selected.flat_page_ids,
                selected.logical_block_ids, selected.page_valid_tokens)
    aliases = all(a is b for a,b in zip(expected,observed))
    slots = batch.slot_mapping
    append_size = 0 if slots.page_ids.shape == slots.offsets.shape == (0,) else B
    metadata = [
        (batch.query_lengths,B,"query lengths"),
        (batch.sequence_lengths,B,"sequence lengths"),
        (batch.query_indptr,B+1,"query indptr"),
        (batch.query_positions,B,"positions"),
        (batch.tail_valid_tokens,B,"tails"),
        (slots.page_ids,append_size,"append page IDs"),
        (slots.offsets,append_size,"append offsets"),
    ]
    for vectors in ((expected,) if aliases else (expected,observed)):
        metadata.extend((t,B+1 if f.name == "indptr" else n_pages,f.name)
                        for f,t in zip(fields(DensePages),vectors))
    for t,length,label in metadata:
        require(isinstance(t, torch.Tensor) and t.shape == (length,)
                and t.dtype in (torch.int32, torch.int64) and t.device == device
                and t.layout == torch.strided, f"bad {label} tensor metadata")
    values = torch.cat([t.to(dtype=torch.int64) for t,_,_ in metadata]).tolist()
    chunks, cursor = [], 0
    for _,length,_ in metadata:
        chunks.append(tuple(values[cursor:cursor+length]))
        cursor += length
    batch_pages = DensePages(*chunks[7:11])
    selected_pages = batch_pages if aliases else DensePages(*chunks[11:15])
    return Snapshot(ids,queries,sizes,*chunks[:7],batch_pages,selected_pages,
                    selected.exact,selected.selection_name)


def prepare_protected_snapshot(request, *, expected_device, host_abi_type, rows=B, max_visible=MAX_VISIBLE,
                               geometry=(HQ, HKV, D),page_size=PAGE,workspace_bytes=None):
    """Read the checked pair ABI under the coordinator's original ownership pins."""
    import torch
    validate_packing_shape(rows,max_visible,geometry,page_size)
    B, PAGE = rows,page_size
    require(type(request) is host_abi_type and not hasattr(request,"validate_device_decode"),
            "requires exact host ABI request type")
    device = torch.device(expected_device)
    require(device.type in ("cpu","cuda") and (device.type == "cpu" or device.index is not None),
            "explicit CPU test or selected CUDA device required")
    query, key, value = request.query, request.key_pool_view, request.value_pool_view
    require(all(isinstance(x,torch.Tensor) and x.device == device
                and x.dtype == torch.bfloat16 and x.layout == torch.strided
                for x in (query,key,value)), "expected BF16 Q and K/V on the same device")
    heads, kv_heads, dim = geometry
    hnd = (kv_heads * PAGE * dim, PAGE * dim, dim, 1)
    require(query.shape == (B,heads,dim) and query.is_contiguous(), "bad Q1 packed shape/stride")
    require(key.ndim == value.ndim == 4 and key.shape == value.shape
            and tuple(key.shape[1:]) == (kv_heads,PAGE,dim)
            and key.stride() == value.stride() == hnd, "bad HND K/V shape or strides")
    _check_buffers(key,value,lambda t:t.data_ptr())
    return snapshot_from_protected_request(torch,request,device,rows=B,max_visible=max_visible,geometry=geometry,
                                           page_size=PAGE,workspace_bytes=workspace_bytes)


def prepare_lookup_torch(request, *, expected_device, host_abi_type, rows=B, max_visible=MAX_VISIBLE,
                         geometry=(HQ,HKV,D),page_size=PAGE,workspace_bytes=None):
    """Prepare torch operands without invoking Flash or selecting a fallback."""
    snap=prepare_protected_snapshot(request,expected_device=expected_device,host_abi_type=host_abi_type,
                                   rows=rows,max_visible=max_visible,geometry=geometry,
                                   page_size=page_size,workspace_bytes=workspace_bytes)
    return build_lookup(snap,request.key_pool_view.shape[0],rows=rows,max_visible=max_visible,
                        geometry=geometry,page_size=page_size,workspace_bytes=workspace_bytes)


def pack_torch_operands(request, lookup):
    """Copy only the snapshot validated by prepare_lookup_torch under pins."""
    import torch
    query, key, value = request.query, request.key_pool_view, request.value_pool_view
    device = query.device
    HQ, _, D = lookup.geometry
    idx = torch.tensor(lookup.flat,dtype=torch.int64,device=device)
    k,v = (x.view(-1,D).index_select(0,idx).view(-1,HQ,D) for x in (key,value))
    # One lookup allocation supplies both reads; the pointers are row delimiters,
    # not page IDs, and use exactly the int32 ABI required by Torch2.4.1.
    q_cu,k_cu = (torch.tensor(x,dtype=torch.int32,device=device)
                 for x in (lookup.q_indptr, lookup.k_indptr))
    return (query,k,v,q_cu,k_cu,1,lookup.max_k), lookup.metrics()
