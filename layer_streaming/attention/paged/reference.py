"""Explicit V1 reference providers.

`reference_paged_exact` is a two-pass page-wise FP32 implementation and never
gathers complete KV or constructs a complete score matrix.  The legacy gather
provider remains available only by its explicit diagnostic name.
"""

from ... import diagnostic_taps as taps
from ...device_domains import TORCH_LEGACY_SMS
from dataclasses import dataclass, field
from functools import partial
import math
import time

import torch
import torch.nn.functional as F

from ...kv.errors import KVUnsupportedError
from .abi import PagedAttentionInput, PagedAttentionOutput
from .base import PagedAttentionBackend
from .capability import PagedAttentionCapability
from .workspace import PagedWorkspaceEstimate
from .native_varlen_pack import dense_page_span


SDPA_ALLOCATOR_GUARD_MIN_BYTES = 256 * 1024
SDPA_TICK = "requestwise_gather_sdpa"
SDPA_OP = "aten::scaled_dot_product_attention"
SDPA_ALLOCATOR_GUARD_NUMERATOR = 1
SDPA_ALLOCATOR_GUARD_DENOMINATOR = 4


@dataclass(frozen=True)
class WindowedReferenceInput(PagedAttentionInput):
    """CPU-only visibility bound. The provider V1 input ABI stays unchanged."""
    causal_window: int = field(kw_only=True)


@dataclass(frozen=True)
class CPUChunkedPrefillInput(PagedAttentionInput):
    """Only prompt lengths cross a chunk boundary. Future tokens stay unavailable."""
    prompt_lengths: tuple = field(kw_only=True)


def _cpu_query_tile(length):
    from tools.t08_sdpa_geometry import _cpu_query_tile as shared
    return shared(length)


def _cpu_prefill_padding(start, end, prompt):
    from tools.t08_sdpa_geometry import _cpu_prefill_padding as shared
    return shared(start, end, prompt, KVUnsupportedError)


@dataclass(frozen=True)
class _GatherSDPARow:
    query_start: int
    query_end: int
    positions: tuple
    visible_length: int
    pages: tuple
    implicit_causal: bool
    sdpa_mask: bool
    build_mask: bool
    left: int = 0
    right: int = 0
    kv_pad: int = 0

    @property
    def physical_queries(self):
        return self.query_length + self.left + self.right

    @property
    def query_length(self):
        return self.query_end - self.query_start


def _gather_i64_vector(tensor, size, name):
    if tensor.shape != (size,) or tensor.dtype not in {
        torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
    }:
        raise KVUnsupportedError("gather SDPA requires an integer {} vector".format(name))
    return tuple(tensor.tolist())


def _check_dense_gather(request, query_lengths, blocks, physical, logical, valid, *,
                        read_vector=_gather_i64_vector):
    """Selected pages must agree with the caller-pinned batch, including owner boundaries."""
    batch = request.batch_view
    ids = batch.request_ids
    if (request.causal is not True or request.selected_pages.exact is not True
            or request.selected_pages.selection_name != "dense"
            or request.page_size != batch.page_size or request.page_size < 1
            or len(set(ids)) != len(ids)
            or any(type(owner) is not int or owner < 0 for owner in ids)
            or read_vector(batch.query_lengths, len(ids), "query length") != query_lengths):
        raise KVUnsupportedError("native-prefill requires canonical dense requests and lengths")
    # The usual dense views alias. Only read an additional vector on mismatch
    # of object identity, preserving support for equivalent separate tensors.
    for source, selected, snapshot in (
            (batch.block_table_indptr, request.block_table_indptr, blocks),
            (batch.flat_block_table, request.flat_block_table, physical),
            (batch.flat_logical_block_ids, request.logical_block_ids, logical),
            (batch.flat_page_valid_tokens, request.page_valid_tokens, valid)):
        if source is not selected and read_vector(source, len(snapshot), "batch page") != snapshot:
            raise KVUnsupportedError("native-prefill selected pages differ from the owner's batch")
    return read_vector(batch.tail_valid_tokens, len(ids), "tail length")


def _gather_sdpa_rows(request, *, exact_dense=False, page_local_phase=None, read_vector=_gather_i64_vector):
    """Snapshot the actual positions and selected logical spans once per attention."""
    request.validate()
    if page_local_phase is not None:
        # Reject a multi-page request before copying its logical spans to host.
        counts = request.block_table_indptr[1:] - request.block_table_indptr[:-1]
        if request.return_logsumexp or bool(torch.any(counts != 1)):
            raise KVUnsupportedError(
                "page_local_sdpa rejected {}: multi_page_or_logsumexp requires "
                "an explicitly authorized reference provider".format(page_local_phase)
            )
    batch_size = request.batch_view.batch_size
    n_query, n_page = request.query.shape[0], request.flat_block_table.numel()
    offsets = read_vector(request.query_indptr, batch_size + 1, "query indptr")
    blocks = read_vector(request.block_table_indptr, batch_size + 1, "page indptr")
    lengths = read_vector(request.sequence_lengths, batch_size, "sequence length")
    positions = read_vector(request.query_positions, n_query, "query position")
    physical = read_vector(request.flat_block_table, n_page, "physical page")
    logical = read_vector(request.logical_block_ids, n_page, "logical page")
    valid = read_vector(request.page_valid_tokens, n_page, "valid token count")
    if (not batch_size or offsets[0] != 0 or offsets[-1] != n_query
            or blocks[0] != 0 or blocks[-1] != n_page):
        raise KVUnsupportedError("gather SDPA has incomplete row boundaries")
    advertised_query = request.batch_view.host_query_lengths
    advertised_sequence = request.batch_view.host_sequence_lengths
    if advertised_query is None:
        advertised_query = read_vector(
            request.batch_view.query_lengths, batch_size, "query length",
        )
    if (tuple(right - left for left, right in zip(offsets, offsets[1:])) != advertised_query
            or (advertised_sequence is not None and lengths != advertised_sequence)):
        raise KVUnsupportedError("gather SDPA row boundaries do not match workload lengths")
    page_size = int(request.page_size)
    if exact_dense:
        tails = _check_dense_gather(request, advertised_query, blocks, physical, logical, valid,
                                    read_vector=read_vector)
    rows = []
    for i, length in enumerate(lengths):
        start, end = offsets[i:i + 2]
        left, right = blocks[i:i + 2]
        if not (0 <= start < end <= n_query and end - start <= length
                and 0 <= left < right <= n_page):
            raise KVUnsupportedError("gather SDPA has invalid row bounds")
        pos = positions[start:end]
        if any(not 0 <= p < length for p in pos):
            raise KVUnsupportedError("gather SDPA query position outside visible KV")
        pages = tuple(zip(physical[left:right], logical[left:right], valid[left:right]))
        if exact_dense:
            count, tail = dense_page_span(length, page_size)
            if not (
                right - left == count and tails[i] == tail
                and logical[left:right] == tuple(range(count))
                and valid[left:right] == (page_size,) * (count - 1) + (tail,)
                and len(set(physical[left:right])) == count
                and pos == tuple(range(length - (end - start), length))
            ):
                raise KVUnsupportedError(
                    "native-prefill requires unique physical slots, a canonical dense "
                    "prefix/tail and terminal query positions"
                )
        if (len(set(logical[left:right])) != len(pages)
                or any(not (0 <= page < request.key_pool_view.shape[0] and block >= 0
                            and 0 < count <= page_size and block * page_size + count <= length)
                       for page, block, count in pages)):
            raise KVUnsupportedError("gather SDPA has invalid selected page spans")

        # Physical slot order is irrelevant. Implicit causal SDPA is legal only
        # when both the packed Query order and the gathered logical keys are
        # exactly [0..S-1]. The Q=1 fast path only needs every key to be visible.
        cursor = 0
        prefix = True
        for _, block, count in pages:
            prefix = prefix and block * page_size == cursor
            cursor += count
        canonical = prefix and cursor == length and pos == tuple(range(length))
        last_key = max(block * page_size + count - 1 for _, block, count in pages)
        first_key = min(block * page_size for _, block, _ in pages)
        causal = bool(request.causal)
        if causal and min(pos) < first_key:
            raise KVUnsupportedError("gather SDPA query has no visible selected KV")
        windowed = isinstance(request, WindowedReferenceInput) and length >= request.causal_window
        sdpa_mask = causal and (windowed or not (canonical or (len(pos) == 1 and pos[0] >= last_key)))
        left = right = kv_pad = 0
        if isinstance(request, CPUChunkedPrefillInput):
            if (not prefix or cursor != length or not causal or request.return_logsumexp
                    or len(request.prompt_lengths) != batch_size
                    or pos != tuple(range(length - len(pos), length))):
                raise KVUnsupportedError("CPU chunk requires a contiguous dense prompt prefix")
            left, right, kv_pad = _cpu_prefill_padding(pos[0], length, request.prompt_lengths[i])
            sdpa_mask = sdpa_mask or bool(left or right or kv_pad)
        rows.append(_GatherSDPARow(
            start, end, pos, length, pages, causal and canonical and not sdpa_mask and len(pos) > 1,
            sdpa_mask, sdpa_mask or (causal and request.return_logsumexp), left, right, kv_pad,
        ))
    return tuple(rows)


def _requestwise_suffix(row, phase):
    """Select a true terminal chunk from an admitted exact dense snapshot."""
    suffix = 1 < row.query_length < row.visible_length
    if (row.left or row.right or row.kv_pad
            or row.sdpa_mask is not suffix or row.build_mask is not suffix
            or row.implicit_causal is not (row.query_length == row.visible_length > 1)
            or (phase != "prefill" and row.query_length != 1)
            or row.positions != tuple(range(row.visible_length-row.query_length, row.visible_length))):
        raise KVUnsupportedError("requestwise suffix Flash requires canonical unpadded dense rows")
    return suffix


def _continuation_layout(row, phase):
    """Validate terminal positions before choosing an implementation."""
    if phase not in ("prefill", "decode") or row.query_length >= row.visible_length:
        raise KVUnsupportedError("continuation requires a phase and existing history")
    return _requestwise_suffix(row, phase)


def _continuation_bias(row, phase):
    """The ordinary dense operator needs no mask for one fully visible row."""
    if _continuation_layout(row, phase):
        from torch.nn.attention.bias import causal_lower_right
        return causal_lower_right(row.query_length, row.visible_length)
    return None


@dataclass(frozen=True)
class _PackedSuffix:
    """The cumulative offsets own the physical rows. The visible prefix bounds Flash LSE."""
    queries: int
    visible: int
    heads: int
    dim: int
    operator: object

    @property
    def receipt(self):
        return dict(cu_q=[0, self.queries], cu_k=[0, self.visible], max_q=self.visible,
                    max_k=self.visible, lse_bytes=4 * self.visible * self.heads)

    def workspace(self, breakdown):
        # The admitted math envelope already includes promoted QKV and scores.
        # Flash uses them mutually exclusively with a Q pack, LSE, cu arrays
        # and scalar state. K/V are expanded directly in the operator layout.
        packed = dict(query_pack_bytes=2 * self.queries * self.heads * self.dim,
                      cumulative_bytes=16, flash_lse_bytes=self.receipt["lse_bytes"], rng_state_bytes=16)
        extra = sum(packed.values())
        explicit = breakdown["explicit_bytes"] + extra
        guard = max(SDPA_ALLOCATOR_GUARD_MIN_BYTES,
                    (explicit * SDPA_ALLOCATOR_GUARD_NUMERATOR + SDPA_ALLOCATOR_GUARD_DENOMINATOR - 1)
                    // SDPA_ALLOCATOR_GUARD_DENOMINATOR)
        return dict(breakdown, **packed, explicit_bytes=explicit, sdpa_allocator_guard_bytes=guard,
                    row_explicit_bytes=breakdown["row_explicit_bytes"] + extra, total_bytes=explicit + guard)

    def apply(self, query, key, value, scale):
        packed = tuple(t[0].transpose(0, 1) for t in (query, key, value))
        q, k, v = packed
        h, d, n = self.heads, self.dim, self.visible
        if (q.shape != (self.queries, h, d) or any(
                x.shape != (n, h, d) or not x.is_contiguous() for x in (k, v))):
            raise KVUnsupportedError("causal suffix differs from admitted packed operands")
        q = q.clone(memory_format=torch.contiguous_format)
        layout = self.receipt
        cu = torch.tensor((layout["cu_q"], layout["cu_k"]), dtype=torch.int32,
                          device="cpu").to(q.device, non_blocking=True)
        # Real query positions are [n-Q,n). Causal varlen is bottom-right
        # aligned by the two *actual* lengths, including the Q=1 case.
        y, lse, *_ = self.operator(q, k, v, cu[0], cu[1], n, n, 0., True, False, scale=scale)
        # A contiguous narrow can still retain a larger allocation than the ABI
        # reserves. Check host storage metadata, without reading device values.
        if (y.shape != q.shape or y.dtype != q.dtype or y.device != q.device or not y.is_contiguous()
                or y.untyped_storage().nbytes() != y.numel() * y.element_size()
                or lse.shape != (1, h, n) or lse.dtype != torch.float32 or lse.device != q.device
                or lse.untyped_storage().nbytes() != layout["lse_bytes"]):
            raise RuntimeError("unexpected packed causal Flash output")
        return y.transpose(0, 1).unsqueeze(0)


def _pack_suffix_heads(pages, groups):
    # Expand after physical tail trimming. Keep a single KHD allocation
    # alongside the gathered KV heads, even for MQA and non-contiguous pages.
    native = torch.cat(pages, dim=1).transpose(0, 1)
    expanded = native.unsqueeze(2).expand(-1, -1, groups, -1).contiguous().flatten(1, 2)
    return expanded.transpose(0, 1).unsqueeze(0)


@dataclass(frozen=True)
class _Continuation:
    launch: object
    packed: object
    reason: object

    def __call__(self):
        return self.launch()


def _causal_prefix_plan(request, row):
    """Only an admitted singleton BF16 Prefill suffix may use the pinned ABI."""
    from .bucketed_sdpa import check_varlen_span
    from .native_varlen_abi import native_varlen_flash_op
    try:
        check_varlen_span(row.visible_length, request.num_query_heads, request.head_dim)
    except ValueError as exc:
        return None, str(exc)
    if (torch.version.cuda != "12.1" or torch.__version__ != "2.4.1+cu121"
            or not torch.backends.cuda.flash_sdp_enabled()
            or torch.cuda.get_device_capability(request.query.device)[0] < 8):
        return None, "outside pinned causal Flash device, runtime or precision contract"
    # Once selected, a missing ABI or failed launch is a failure, never a retry.
    return _PackedSuffix(row.query_length, row.visible_length, request.num_query_heads,
                         request.head_dim, native_varlen_flash_op()), None


def _build_explicit_causal_mask(key_positions, query_positions, window=None):
    keys = key_positions.view(1, 1, 1, -1)
    queries = query_positions.view(1, 1, -1, 1)
    visible = keys <= queries
    if window is not None:
        visible.logical_and_(keys > queries - window)
    return visible


def _gather_sdpa_workspace_breakdown(
    *,
    batch_size,
    max_sequence_length,
    max_query_length,
    total_query_tokens,
    num_query_heads,
    num_kv_heads,
    head_dim,
    dtype_bytes,
    explicit_mask,
    return_logsumexp=False,
    padded_query_tokens=0,
    packed_tokens=0,
    windowed=False,
):
    """Conservative local peak contract for the gather-SDPA provider.

    The explicit terms mirror allocations in ``_execute``: concatenated K/V,
    GQA-expanded K/V, accumulated output, and the chunked-prefill position/mask
    tensors.  SDPA has backend-dependent opaque storage and the CUDA caching
    allocator rounds transient blocks.  An SM86 length-128 smoke measured
    153,088 bytes beyond the 917,504 explicit full-prefill bytes (16.7%).  The
    provider therefore reserves 25% with a 256 KiB floor.  This is a bounded,
    provider-local guard rather than the planner's unrelated global margin.
    """

    batch_size = int(batch_size)
    sequence = int(max_sequence_length)
    query = int(max_query_length)
    total_query = int(total_query_tokens)
    query_heads = int(num_query_heads)
    kv_heads = int(num_kv_heads)
    dim = int(head_dim)
    element = int(dtype_bytes)
    values = (
        batch_size,
        sequence,
        query,
        total_query,
        query_heads,
        kv_heads,
        dim,
        element,
    )
    if any(value <= 0 for value in values):
        raise ValueError("gather SDPA workspace geometry must be positive")
    # torch.cat materializes native KV before repeat_interleave expands heads.
    gather_kv = sequence * kv_heads * dim * element * 2
    expanded_kv = sequence * query_heads * dim * element * 2
    output = total_query * query_heads * dim * element
    query_scratch = int(padded_query_tokens) * query_heads * dim * element
    # Individual K position ranges, concatenated K positions and the exact
    # query position snapshot can coexist while constructing the mask.
    positions = (sequence * 2 + query) * 8 if explicit_mask else 0
    mask = query * sequence if explicit_mask else 0
    score_matrix = (
        query * sequence * query_heads * 4
        if return_logsumexp
        else 0
    )
    # Windowing materializes a second comparison and the lower row bound.
    window_scratch = mask + query * 8 if explicit_mask and windowed else 0
    logsumexp = total_query * query_heads * 4 if return_logsumexp else 0
    explicit = (
        gather_kv
        + expanded_kv
        + output
        + query_scratch
        + window_scratch
        + positions
        + mask
        + score_matrix
        + logsumexp
    )
    phases = {}
    if packed_tokens:
        # In inference the owner temporaries are gone before the final cats.
        # Slices still retain the *physical* SDPA outputs. Only logical rows
        # are copied into the packed output and optional packed LSE.
        retained = output + logsumexp
        packed = packed_tokens * query_heads * (
            dim * element + (4 if return_logsumexp else 0)
        )
        phases = {"row_explicit_bytes": explicit, "merge_explicit_bytes": retained + packed}
        if return_logsumexp:
            # The value and position buffers have been released before matmul.
            # Its two FP32 inputs can coexist with the original key and scores.
            promoted = (query + sequence) * query_heads * dim * 4
            phases["lse_explicit_bytes"] = retained + mask + score_matrix + max(
                expanded_kv // 2 + promoted, score_matrix,
            )
        explicit = max(phases.values())
    fractional_guard = (
        explicit * SDPA_ALLOCATOR_GUARD_NUMERATOR
        + SDPA_ALLOCATOR_GUARD_DENOMINATOR
        - 1
    ) // SDPA_ALLOCATOR_GUARD_DENOMINATOR
    guard = max(SDPA_ALLOCATOR_GUARD_MIN_BYTES, fractional_guard)
    return {
        "gather_kv_bytes": int(gather_kv),
        "gqa_expanded_kv_bytes": int(expanded_kv),
        "output_bytes": int(output),
        **({"padded_query_bytes": query_scratch} if query_scratch else {}),
        "positions_bytes": int(positions),
        "mask_bytes": int(mask),
        "score_matrix_bytes": int(score_matrix),
        "logsumexp_bytes": int(logsumexp),
        **({"window_scratch_bytes": window_scratch} if window_scratch else {}),
        **phases,
        "explicit_bytes": int(explicit),
        "sdpa_allocator_guard_bytes": int(guard),
        "total_bytes": int(explicit + guard),
        "explicit_mask": bool(explicit_mask),
        "guard_fraction": (
            float(SDPA_ALLOCATOR_GUARD_NUMERATOR)
            / float(SDPA_ALLOCATOR_GUARD_DENOMINATOR)
        ),
        "guard_floor_bytes": int(SDPA_ALLOCATOR_GUARD_MIN_BYTES),
    }


def _output_dtype(name, fallback):
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(str(name), fallback)


class ReferencePagedExactBackend(PagedAttentionBackend):
    name = "reference_paged_exact"
    _PAGE_SIZES = (16, 32)
    # Keep the FP32 reduction order independent of physical page geometry.
    _REDUCTION_TILE = math.gcd(*_PAGE_SIZES)
    is_reference = True

    def capability(self):
        return PagedAttentionCapability(
            provider_name=self.name,
            provider_version="1",
            provider_abi=1,
            architectures=("cpu", *TORCH_LEGACY_SMS),
            dtypes=("bf16", "fp16"),
            page_sizes=self._PAGE_SIZES,
            head_dims=(),
            supports_mha=True,
            supports_gqa=True,
            supports_mqa=True,
            supports_decode=True,
            supports_prefill=True,
            supports_ragged_batch=True,
            supports_partial_tail=True,
            supports_cuda_graph=False,
            numerical_contract_version=2,
            requires_full_kv_workspace=False,
            requires_full_score_matrix=False,
            qualification_status="numerically_qualified",
        )

    def estimate_workspace(self, request):
        del request
        return PagedWorkspaceEstimate(0, "page_local", False, False, False)

    def estimate_workspace_shape(self, shape):
        self.validate_shape(shape)
        return PagedWorkspaceEstimate(0, "page_local", False, False, False)

    def _visible_tiles(self, request, start, end, position):
        for block in range(start, end):
            valid = int(request.page_valid_tokens[block].item())
            if valid <= 0:
                break
            first = 0
            if request.causal:
                logical = int(request.logical_block_ids[block].item())
                valid = min(valid, position + 1 - logical * int(request.page_size))
                if isinstance(request, WindowedReferenceInput):
                    first = max(0, position + 1 - request.causal_window - logical * int(request.page_size))
            page = int(request.flat_block_table[block].item())
            for offset in range(0, valid, self._REDUCTION_TILE):
                end_offset = min(valid, offset + self._REDUCTION_TILE)
                if first < end_offset:
                    yield page, slice(max(first, offset), end_offset)

    def _execute(self, request, phase):
        request.validate()
        started = time.perf_counter()
        query = request.query
        batch = request.batch_view
        output = torch.empty_like(
            query,
            dtype=_output_dtype(request.output_dtype, query.dtype),
        )
        logsumexp = (
            torch.empty(
                (query.shape[0], query.shape[1]),
                dtype=torch.float32,
                device=query.device,
            )
            if request.return_logsumexp
            else None
        )
        groups = int(request.num_query_heads) // int(request.num_kv_heads)
        for batch_index in range(batch.batch_size):
            query_start = int(batch.query_indptr[batch_index].item())
            query_end = int(batch.query_indptr[batch_index + 1].item())
            block_start = int(request.block_table_indptr[batch_index].item())
            block_end = int(request.block_table_indptr[batch_index + 1].item())
            for query_index in range(query_start, query_end):
                query_position = int(batch.query_positions[query_index].item())
                for query_head in range(int(request.num_query_heads)):
                    kv_head = query_head // groups
                    query_vector = query[query_index, query_head].float()
                    global_max = torch.tensor(
                        -float("inf"), dtype=torch.float32, device=query.device
                    )
                    # Pass one computes the exact global normalization maximum
                    # while keeping only one fixed-size page score vector.
                    for page_id, tile in self._visible_tiles(
                        request, block_start, block_end, query_position
                    ):
                        keys = request.key_pool_view[
                            page_id, kv_head, tile, :
                        ].float()
                        scores = torch.mv(keys, query_vector) * float(
                            request.softmax_scale
                        )
                        global_max = torch.maximum(global_max, scores.max())
                    if not torch.isfinite(global_max):
                        raise RuntimeError("query has no visible KV page")
                    denominator = torch.zeros((), dtype=torch.float32, device=query.device)
                    numerator = torch.zeros(
                        (int(request.head_dim),),
                        dtype=torch.float32,
                        device=query.device,
                    )
                    # Pass two uses the fixed global maximum, eliminating
                    # page-order rescaling error from the old online backend.
                    for page_id, tile in self._visible_tiles(
                        request, block_start, block_end, query_position
                    ):
                        keys = request.key_pool_view[
                            page_id, kv_head, tile, :
                        ].float()
                        values = request.value_pool_view[
                            page_id, kv_head, tile, :
                        ].float()
                        scores = torch.mv(keys, query_vector) * float(
                            request.softmax_scale
                        )
                        weights = torch.exp(scores - global_max)
                        denominator += weights.sum()
                        numerator += torch.mv(values.transpose(0, 1), weights)
                    output[query_index, query_head].copy_(
                        (numerator / denominator).to(output.dtype)
                    )
                    if logsumexp is not None:
                        logsumexp[query_index, query_head] = (
                            torch.log(denominator) + global_max
                        )
        return PagedAttentionOutput(
            output=output,
            logsumexp=logsumexp,
            provider_metrics={
                "provider": self.name,
                "phase": phase,
                "wall_ms": (time.perf_counter() - started) * 1000.0,
                "workspace_bytes": 0,
                "full_kv_workspace": False,
                "full_score_matrix": False,
            },
        )

    def decode(self, request):
        if request.batch_view.max_query_length != 1:
            raise ValueError("decode requires one query token per request")
        return self._execute(request, "decode")

    def prefill(self, request):
        return self._execute(request, "prefill")


class PageLocalSDPABackend(ReferencePagedExactBackend):
    """Use native SDPA within one resident page; reject unsupported requests."""

    name = "page_local_sdpa"
    is_reference = False

    def capability(self):
        base = super().capability()
        return PagedAttentionCapability(
            provider_name=self.name,
            provider_version="1",
            provider_abi=base.provider_abi,
            architectures=base.architectures,
            dtypes=base.dtypes,
            page_sizes=base.page_sizes,
            head_dims=base.head_dims,
            supports_mha=True,
            supports_gqa=True,
            supports_mqa=True,
            supports_decode=True,
            supports_prefill=True,
            supports_ragged_batch=True,
            supports_partial_tail=True,
            supports_cuda_graph=False,
            numerical_contract_version=3,
            requires_full_kv_workspace=False,
            requires_full_score_matrix=False,
            qualification_status="experimental",
        )

    def estimate_workspace(self, request):
        request.validate()
        # GQA expansion and opaque SDPA scratch are bounded by one page.
        expanded = (2 * request.page_size * request.num_query_heads
                    * request.head_dim * request.key_pool_view.element_size())
        return PagedWorkspaceEstimate(
            expanded + SDPA_ALLOCATOR_GUARD_MIN_BYTES,
            "one_page_sdpa_guarded", False, False, False,
        )

    def estimate_workspace_shape(self, shape):
        self.validate_shape(shape)
        expanded = (2 * shape.page_size * shape.num_query_heads
                    * shape.head_dim * shape.dtype_bytes)
        return PagedWorkspaceEstimate(
            expanded + SDPA_ALLOCATOR_GUARD_MIN_BYTES,
            "one_page_sdpa_guarded", False, False, False,
        )

    def _execute(self, request, phase):
        rows = _gather_sdpa_rows(request, page_local_phase=phase)
        groups = request.num_query_heads // request.num_kv_heads
        outputs = []
        for row in rows:
            start, end = row.query_start, row.query_end
            page_id, logical, valid = row.pages[0]
            key = request.key_pool_view[page_id, :, :valid, :]
            value = request.value_pool_view[page_id, :, :valid, :]
            key = key.unsqueeze(0).repeat_interleave(groups, dim=1)
            value = value.unsqueeze(0).repeat_interleave(groups, dim=1)
            query = request.query[start:end].transpose(0, 1).unsqueeze(0)
            mask = None
            if row.sdpa_mask:
                positions = request.query_positions[start:end]
                key_positions = logical * request.page_size + torch.arange(
                    valid, device=query.device)
                mask = _build_explicit_causal_mask(key_positions, positions)
            output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=0.0,
                is_causal=row.implicit_causal,
                scale=float(request.softmax_scale),
            )
            outputs.append(output.squeeze(0).transpose(0, 1))
        return PagedAttentionOutput(
            output=torch.cat(outputs, dim=0).to(
                _output_dtype(request.output_dtype, request.query.dtype)),
            logsumexp=None,
            provider_metrics={
                "provider": self.name, "phase": phase,
                "workspace_bytes": self.estimate_workspace(request).bytes,
                "full_kv_workspace": False, "full_score_matrix": False,
            },
        )


class LegacyGatherSDPAReferenceBackend(PagedAttentionBackend):
    name = "legacy_gather_sdpa_reference"
    is_reference = True

    def capability(self):
        base = ReferencePagedExactBackend().capability()
        return PagedAttentionCapability(
            provider_name=self.name,
            provider_version="1",
            provider_abi=base.provider_abi,
            architectures=base.architectures,
            dtypes=base.dtypes,
            page_sizes=base.page_sizes,
            head_dims=base.head_dims,
            supports_mha=True,
            supports_gqa=True,
            supports_mqa=True,
            supports_decode=True,
            supports_prefill=True,
            supports_ragged_batch=True,
            supports_partial_tail=True,
            supports_cuda_graph=False,
            numerical_contract_version=1,
            requires_full_kv_workspace=True,
            requires_full_score_matrix=False,
            qualification_status="experimental",
        )

    def _workspace_breakdown(self, request, rows):
        physical = sum(row.physical_queries for row in rows)
        # Sliced outputs retain their backing storage until the final cat.
        padded_query = max((r.physical_queries for r in rows if r.left or r.right), default=0)
        breakdown = _gather_sdpa_workspace_breakdown(
            batch_size=len(rows),
            max_sequence_length=max(row.visible_length + row.kv_pad for row in rows),
            max_query_length=max(row.physical_queries for row in rows),
            total_query_tokens=physical,
            num_query_heads=request.num_query_heads,
            num_kv_heads=request.num_kv_heads,
            head_dim=request.head_dim,
            dtype_bytes=request.key_pool_view.element_size(),
            explicit_mask=any(row.build_mask for row in rows),
            return_logsumexp=request.return_logsumexp,
            padded_query_tokens=padded_query,
            packed_tokens=sum(row.query_length for row in rows),
            windowed=isinstance(request, WindowedReferenceInput),
        )
        return breakdown

    def estimate_workspace(self, request):
        rows = _gather_sdpa_rows(request)
        breakdown = self._workspace_breakdown(request, rows)
        return PagedWorkspaceEstimate(
            breakdown["total_bytes"],
            "full_layer_kv_sdpa_guarded",
            True,
            True,
            bool(request.return_logsumexp),
        )

    def estimate_workspace_shape(self, shape):
        self.validate_shape(shape)
        # PagedWorkspaceShape does not carry query length or phase.  Reserve
        # the worst representable query length and an explicit chunked mask;
        # runtime request estimates can omit it for true Full Prefill.
        breakdown = _gather_sdpa_workspace_breakdown(
            batch_size=shape.batch_size,
            max_sequence_length=shape.max_sequence_length,
            max_query_length=shape.max_sequence_length,
            total_query_tokens=(
                int(shape.batch_size) * int(shape.max_sequence_length)
            ),
            num_query_heads=shape.num_query_heads,
            num_kv_heads=shape.num_kv_heads,
            head_dim=shape.head_dim,
            dtype_bytes=shape.dtype_bytes,
            explicit_mask=True,
            return_logsumexp=False,
            padded_query_tokens=(shape.max_sequence_length if
                                 type(self) is LegacyGatherSDPAReferenceBackend and shape.dtype == "bf16" else 0),
            packed_tokens=int(shape.batch_size) * int(shape.max_sequence_length),
            windowed=type(self) is LegacyGatherSDPAReferenceBackend,
        )
        return PagedWorkspaceEstimate(
            breakdown["total_bytes"],
            "full_layer_kv_sdpa_guarded",
            True,
            True,
            False,
        )

    def _execute(self, request, phase, *, checked_rows=None, execution=None, position_bias=None,
                 packed_suffix=None):
        if (request.query.device.type == "cpu" and type(self) is LegacyGatherSDPAReferenceBackend
                and getattr(self, "_pipeline_cpu_buckets", None) is not None):
            from .bucketed_kv import bucketed_rows
            from .bucketed_sdpa import prepare_bucketed
            bound = self._pipeline_cpu_buckets
            bound.verify_cpu_attention(bound.kv_runtime)
            if bound.capability.execution.nested_decode is not False:
                raise KVUnsupportedError("nested Decode is unavailable for CPU reference")
            if getattr(bound.capability.execution, "lower_right_prefill", False) is not False:
                raise KVUnsupportedError("lower-right Prefill is unavailable for CPU reference")
            if getattr(bound.capability.execution, "requestwise_suffix_flash", False) is not False:
                raise KVUnsupportedError("requestwise suffix Flash is unavailable for CPU reference")
            if request.workspace is None or checked_rows is not None or execution is not None:
                raise KVUnsupportedError("CPU bucketed reference requires pinned, admitted page owners")
            return prepare_bucketed(request, bucketed_rows(request),
                                    bound.attention_budget(phase), phase, self.name, nested_decode=False)()
        rows = _gather_sdpa_rows(request) if checked_rows is None else checked_rows
        workspace_breakdown = self._workspace_breakdown(request, rows)
        if packed_suffix is not None:
            if (phase != "prefill" or checked_rows is None or execution is not None or len(rows) != 1
                    or position_bias is not None or request.return_logsumexp):
                raise KVUnsupportedError("invalid packed causal continuation")
            workspace_breakdown = packed_suffix.workspace(workspace_breakdown)
        outputs = []
        widths = []
        lse_outputs = []
        groups = request.num_query_heads // request.num_kv_heads
        suffix_policy = getattr(execution, "requestwise_suffix_flash", False)
        if suffix_policy and (checked_rows is None or not request.query.is_cuda):
            raise KVUnsupportedError("requestwise suffix Flash needs a prepared CUDA snapshot")

        def append_owner(owner_index, row):
            # A profiler can keep deleted locals in the frame snapshot.
            # End each owner's frame before gathering again or merging outputs.
            keys = []
            values = []
            # A suffix uses its actual absolute query positions. Q=1 at the
            # tail sees all keys. A complete prompt uses implicit causality.
            padded = row.left or row.right or row.kv_pad
            suffix = suffix_policy and row.sdpa_mask
            key_positions = ([] if row.build_mask and not padded and not suffix
                             and position_bias is None and packed_suffix is None else None)
            for page_id, logical, valid in row.pages:
                keys.append(request.key_pool_view[page_id, :, :valid, :])
                values.append(request.value_pool_view[page_id, :, :valid, :])
                if key_positions is not None:
                    key_positions.append(torch.arange(
                        logical * request.page_size,
                        logical * request.page_size + valid,
                        device=request.query.device,
                    ))
            if row.kv_pad:
                # Zero lanes are synthetic. No reads past the last committed KV.
                zeros = keys[0].new_zeros(request.num_kv_heads, row.kv_pad, request.head_dim)
                keys.append(zeros)
                values.append(zeros)
            if packed_suffix is not None:
                key = _pack_suffix_heads(keys, groups)
                value = _pack_suffix_heads(values, groups)
            else:
                key = torch.cat(keys, dim=1).unsqueeze(0).repeat_interleave(groups, dim=1)
                value = torch.cat(values, dim=1).unsqueeze(0).repeat_interleave(groups, dim=1)
            if taps.enabled():
                logical = row.visible_length
                taps.gathered(request.batch_view.request_ids[owner_index],
                              key[:, :, :logical], value[:, :, :logical], groups)
            query = request.query[row.query_start:row.query_end].transpose(0, 1).unsqueeze(0)
            mask = position_bias
            if padded:
                if row.left or row.right:
                    query = F.pad(query, (0, 0, row.left, row.right))
                positions = torch.arange(row.positions[0] - row.left, row.visible_length + row.right,
                                         device=query.device)
                columns = torch.arange(row.visible_length + row.kv_pad, device=query.device)
                mask = _build_explicit_causal_mask(columns, positions)
                mask[..., row.visible_length:] = False
            elif key_positions is not None:
                positions = torch.tensor(row.positions, dtype=torch.int64, device=query.device)
                mask = _build_explicit_causal_mask(torch.cat(key_positions), positions,
                                                   getattr(request, "causal_window", None))
            if packed_suffix is not None:
                output = packed_suffix.apply(query, key, value, float(request.softmax_scale))
            elif suffix:
                from .bucketed_sdpa import _backend, _lower_right_attention
                backend, scope = _backend(query.device, "lower_right")
                with scope:
                    output = _lower_right_attention(query, key, value, float(request.softmax_scale))
                if output.shape != query.shape or output.dtype != query.dtype or output.device != query.device:
                    raise RuntimeError("requestwise suffix Flash returned incorrect physical geometry")
            else:
                output = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=mask if row.sdpa_mask else None,
                    dropout_p=0.0,
                    is_causal=row.implicit_causal,
                    scale=float(request.softmax_scale),
                )
            if taps.enabled():
                from ...parallel_topology import _observed_attention_layer
                layer = _observed_attention_layer.get()
                if layer is not None:
                    taps.emit("rank_sdpa", tensor=output, layer=layer, phase=phase,
                              owner_id=request.batch_view.request_ids[owner_index],
                              q_shape=tuple(query.shape), k_shape=tuple(key.shape), v_shape=tuple(value.shape),
                              start=row.positions[0], length=row.query_length, visible=row.visible_length,
                              padding=(row.left, row.right, row.kv_pad),
                              is_causal=row.implicit_causal or packed_suffix is not None,
                              masked=row.sdpa_mask and not suffix and packed_suffix is None, provider=self.name,
                              **(dict(mask_kind="varlen_lower_right", backend="flash", mask_bytes=0,
                                      packed=packed_suffix.receipt) if packed_suffix is not None else
                                 dict(mask_kind="lower_right", backend=backend, mask_bytes=0) if suffix else {}))
            if row.left or row.right:
                output = output[:, :, row.left:row.left + row.query_length]
            if execution is not None:
                widths.append(query.shape[0])
            outputs.append(output.squeeze(0).transpose(0, 1))
            # Drop per-owner buffers before LSE, the next owner and final cat.
            # This applies to both Gather providers, without changing SDPA.
            del keys, values, value, key_positions
            if row.kv_pad:
                del zeros
            if padded:
                del columns, positions
            elif row.build_mask and not suffix and position_bias is None and packed_suffix is None:
                del positions
            if request.return_logsumexp:
                scores = torch.matmul(query.float(), key.float().transpose(-1, -2))
                scores *= float(request.softmax_scale)
                if request.causal:
                    scores.masked_fill_(~mask, -float("inf"))
                lse_outputs.append(torch.logsumexp(scores, dim=-1).squeeze(0).transpose(0, 1))
                del scores
            del query, key, mask

        for owner_index, row in enumerate(rows):
            append_owner(owner_index, row)
        observed = {}
        if execution is not None:
            width, calls = execution.operator_shape(phase, request.batch_view.batch_size)
            if len(widths) != calls or any(actual != width for actual in widths):
                raise KVUnsupportedError("Gather SDPA calls differ from the phase plan")
            observed = dict(native_tick=SDPA_TICK, native_op=SDPA_OP,
                            attention_batch_size=widths[0], attention_operator_calls=len(widths))
        if packed_suffix is not None:
            from .native_varlen_abi import VARLEN_OP
            observed.update(native_op=VARLEN_OP, position_bias="varlen_lower_right",
                            packed=packed_suffix.receipt)
        if position_bias is not None:
            observed["position_bias"] = "causal_lower_right"
        return PagedAttentionOutput(
            output=torch.cat(outputs, dim=0),
            logsumexp=(torch.cat(lse_outputs, dim=0) if lse_outputs else None),
            provider_metrics={
                **observed,
                "provider": self.name,
                "phase": phase,
                "workspace_bytes": workspace_breakdown["total_bytes"],
                "workspace_breakdown": workspace_breakdown,
                "full_kv_workspace": True,
                "full_score_matrix": bool(request.return_logsumexp),
            },
        )

    def decode(self, request):
        return self._execute(request, "decode")

    def prefill(self, request):
        return self._execute(request, "prefill")


class GatherSDPAPrefillBackend(LegacyGatherSDPAReferenceBackend):
    """Explicit first-stage Prefill provider using gathered KV and SDPA.

    This provider is intentionally opt-in until real 70B memory and latency
    qualification completes.  Unlike the legacy diagnostic provider it does
    not advertise Decode and is not labeled as a numerical reference path.
    """

    name = "gather_sdpa_prefill"
    is_reference = False
    workload_kinds = ("full_prefill", "chunked_prefill")

    def capability(self):
        base = super().capability()
        return PagedAttentionCapability(
            provider_name=self.name,
            provider_version="1",
            provider_abi=base.provider_abi,
            architectures=base.architectures,
            dtypes=base.dtypes,
            page_sizes=base.page_sizes,
            head_dims=base.head_dims,
            supports_mha=True,
            supports_gqa=True,
            supports_mqa=True,
            supports_decode=False,
            supports_prefill=True,
            supports_ragged_batch=True,
            supports_partial_tail=True,
            supports_cuda_graph=False,
            numerical_contract_version=base.numerical_contract_version,
            requires_full_kv_workspace=True,
            requires_full_score_matrix=False,
            qualification_status="experimental",
        )

    def estimate_ragged_prefill_bound(self,n,context,max_q,total_q,q_heads,kv_heads,head_dim,dtype_bytes):
        # Physical leaf executes one owner at a time, retaining packed output.
        # This is a conservative aggregate envelope, not N full KV copies.
        breakdown=_gather_sdpa_workspace_breakdown(batch_size=n,max_sequence_length=context,
            max_query_length=min(max_q,total_q),total_query_tokens=total_q,num_query_heads=q_heads,
            num_kv_heads=kv_heads,head_dim=head_dim,dtype_bytes=dtype_bytes,explicit_mask=True,
            return_logsumexp=False)
        # This phase bound already includes the final packed copy below.
        # Previous owner outputs survive until final cat. A masked SDPA may
        # select math, materialising scores/softmax and promoted inputs. These
        # are software reserves; backend allocator peak requires measurement.
        q=min(max_q,total_q)
        resident_output=total_q*q_heads*head_dim*dtype_bytes
        promoted_qkv=4*(2*context+q)*q_heads*head_dim
        previous_kv=context*q_heads*head_dim*dtype_bytes*2
        math_scores=4*4*q_heads*q*context
        return breakdown["total_bytes"]+resident_output+previous_kv+promoted_qkv+math_scores

    def prepare_budgeted_ragged_prefill(self,request,budget):
        return self.prepare_budgeted_dense(request, budget, phase="prefill")

    @staticmethod
    def _check_owner_pages(rows):
        physical=[physical for row in rows for physical,_,_ in row.pages]
        if len(set(physical)) != len(physical):
            raise KVUnsupportedError("request-private ragged Prefill owners share a physical page")

    def _validate_dense_budget(self, request, rows, phase, budget):
        required=self.estimate_ragged_prefill_bound(len(rows),max(r.visible_length for r in rows),
            max(r.query_length for r in rows),sum(r.query_length for r in rows),request.num_query_heads,
            request.num_kv_heads,request.head_dim,request.key_pool_view.element_size())
        if type(budget) is not int or required > budget:
            raise KVUnsupportedError("actual Gather SDPA " + phase + " workspace exceeds bound")

    @staticmethod
    def require_dense_owner(request):
        """The paged dispatcher and a standalone preparation admit the same ABI."""
        if (type(request) is not PagedAttentionInput or request.return_logsumexp is not False
                or request.batch_view.batch_size != 1 or not request.query.is_cuda
                or request.query.dtype != torch.bfloat16
                or request.key_pool_view.dtype != request.query.dtype
                or request.value_pool_view.dtype != request.query.dtype
                or request.kv_dtype != "bf16" or request.output_dtype != "bf16"):
            raise KVUnsupportedError("expected one dense BF16 GPU owner")

    def prepare_continuation(self, request, budget, *, phase):
        """Bind the absolute causal triangle for one exact, unpadded GPU owner.

        At query index i the last visible key is (K - Q) + i. Prefill
        keeps the prefix causal even for Q=1. Decode sees every key.
        """
        self.require_dense_owner(request)
        rows = _gather_sdpa_rows(request, exact_dense=True)
        row, = rows
        self._check_owner_pages(rows)
        self._validate_dense_budget(request, rows, phase, budget)
        _continuation_layout(row, phase)
        plan, reason = _causal_prefix_plan(request, row) if phase == "prefill" else (None, None)
        if plan is not None:
            if plan.workspace(self._workspace_breakdown(request, rows))["total_bytes"] > budget:
                raise KVUnsupportedError("packed causal suffix exceeds admitted workspace")
            bias = None
        else:
            bias = _continuation_bias(row, phase)
        run = partial(self._execute, request, phase, checked_rows=rows, position_bias=bias, packed_suffix=plan)
        return _Continuation(run, plan, reason)

    def prepare_budgeted_dense(self, request, budget, *, phase, execution=None):
        # This bound has neither synthetic columns nor an LSE projection.
        if type(request) is not PagedAttentionInput or request.return_logsumexp is not False:
            raise KVUnsupportedError("native Gather budget requires plain dense input without LSE")
        mode = getattr(execution, "attention_mode", "requestwise")
        if type(mode) is not str or mode not in ("requestwise", "bucketed_sdpa"):
            raise KVUnsupportedError("unknown explicit Gather attention mode")
        bucketed = mode == "bucketed_sdpa"
        nested = getattr(execution, "nested_decode", False)
        lower_right = getattr(execution, "lower_right_prefill", False)
        suffix = getattr(execution, "requestwise_suffix_flash", False)
        if type(suffix) is not bool or (suffix and (
                bucketed or not request.query.is_cuda or request.query.dtype != torch.bfloat16
                or request.query.size(-1) % 8 or torch.cuda.get_device_capability(request.query.device) != (8, 9))):
            raise KVUnsupportedError("requestwise suffix Flash requires aligned sm89 CUDA BF16 SDPA")
        if type(lower_right) is not bool or (lower_right and (not bucketed or not request.query.is_cuda
                                                             or request.query.dtype != torch.bfloat16)):
            raise KVUnsupportedError("lower-right Prefill requires CUDA BF16 bucketed SDPA")
        if type(nested) is not bool or (nested and (not bucketed or not request.query.is_cuda
                                                   or request.query.dtype != torch.bfloat16)):
            raise KVUnsupportedError("nested Decode requires explicit CUDA BF16 bucketed SDPA")
        if bucketed:
            from .bucketed_kv import bucketed_rows
            rows = bucketed_rows(request)
        else:
            rows=_gather_sdpa_rows(request,exact_dense=True)
        if phase not in ("prefill", "decode") or (
                phase == "decode" and any(r.query_length != 1 or r.visible_length < 2 for r in rows)):
            raise KVUnsupportedError("expected terminal Q1 per Decode owner")
        self._check_owner_pages(rows)
        if bucketed:
            from .bucketed_sdpa import prepare_bucketed
            return prepare_bucketed(request, rows, budget, phase, self.name,
                                    nested_decode=nested and phase == "decode",
                                    lower_right_prefill=lower_right and phase == "prefill")
        self._validate_dense_budget(request, rows, phase, budget)
        if suffix:
            from .bucketed_sdpa import check_lower_right_flash
            # Validate the entire group before launching the first owner's SDPA.
            # Keep the original explicit-mask bound, even without a mask tensor.
            for row in rows:
                _requestwise_suffix(row, phase)
            check_lower_right_flash()
        return partial(self._execute,request,phase,checked_rows=rows,execution=execution)

    def prepare_exact_dense_prefill(self, request):
        """Prepare Native's explicit Prefill using one existing metadata snapshot."""
        rows = _gather_sdpa_rows(request, exact_dense=True)
        return partial(self._execute, request, "prefill", checked_rows=rows)

    def decode(self, request):
        del request
        raise KVUnsupportedError(
            "gather_sdpa_prefill does not implement decode"
        )


# Compatibility aliases for pre-RC imports.  These aliases expose attention
# methods only; append/copy moved to PagedKVKernelBackend.
