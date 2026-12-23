"""Explicit V1 reference providers.

`reference_paged_exact` is a two-pass page-wise FP32 implementation and never
gathers complete KV or constructs a complete score matrix.  The legacy gather
provider remains available only by its explicit diagnostic name.
"""

from ...device_domains import TORCH_LEGACY_SMS
from dataclasses import dataclass
from functools import partial
import math
import time

import torch
import torch.nn.functional as F

from ...kv.errors import KVUnsupportedError
from .abi import PagedAttentionOutput
from .base import PagedAttentionBackend
from .capability import PagedAttentionCapability
from .workspace import PagedWorkspaceEstimate


SDPA_ALLOCATOR_GUARD_MIN_BYTES = 256 * 1024
SDPA_ALLOCATOR_GUARD_NUMERATOR = 1
SDPA_ALLOCATOR_GUARD_DENOMINATOR = 4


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

    @property
    def query_length(self):
        return self.query_end - self.query_start


def _gather_i64_vector(tensor, size, name):
    if tensor.shape != (size,) or tensor.dtype not in {
        torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
    }:
        raise KVUnsupportedError("gather SDPA requires an integer {} vector".format(name))
    return tuple(tensor.tolist())


def _gather_sdpa_rows(request, *, exact_dense=False):
    """Snapshot the actual positions and selected logical spans once per attention."""
    request.validate()
    batch_size = request.batch_view.batch_size
    n_query, n_page = request.query.shape[0], request.flat_block_table.numel()
    offsets = _gather_i64_vector(request.query_indptr, batch_size + 1, "query indptr")
    blocks = _gather_i64_vector(request.block_table_indptr, batch_size + 1, "page indptr")
    lengths = _gather_i64_vector(request.sequence_lengths, batch_size, "sequence length")
    positions = _gather_i64_vector(request.query_positions, n_query, "query position")
    physical = _gather_i64_vector(request.flat_block_table, n_page, "physical page")
    logical = _gather_i64_vector(request.logical_block_ids, n_page, "logical page")
    valid = _gather_i64_vector(request.page_valid_tokens, n_page, "valid token count")
    if (not batch_size or offsets[0] != 0 or offsets[-1] != n_query
            or blocks[0] != 0 or blocks[-1] != n_page):
        raise KVUnsupportedError("gather SDPA has incomplete row boundaries")
    advertised_query = request.batch_view.host_query_lengths
    advertised_sequence = request.batch_view.host_sequence_lengths
    if advertised_query is None:
        advertised_query = _gather_i64_vector(
            request.batch_view.query_lengths, batch_size, "query length",
        )
    if (tuple(right - left for left, right in zip(offsets, offsets[1:])) != advertised_query
            or (advertised_sequence is not None and lengths != advertised_sequence)):
        raise KVUnsupportedError("gather SDPA row boundaries do not match workload lengths")
    page_size = int(request.page_size)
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
            count = (length + page_size - 1) // page_size
            tail = length - page_size * (count - 1)
            if not (
                right - left == count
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
        sdpa_mask = causal and not (canonical or (len(pos) == 1 and pos[0] >= last_key))
        rows.append(_GatherSDPARow(
            start, end, pos, length, pages, causal and canonical and len(pos) > 1,
            sdpa_mask, sdpa_mask or (causal and request.return_logsumexp),
        ))
    return tuple(rows)


def _build_explicit_causal_mask(key_positions, query_positions):
    return key_positions.view(1, 1, 1, -1) <= query_positions.view(
        1, 1, -1, 1
    )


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
    # Individual K position ranges, concatenated K positions and the exact
    # query position snapshot can coexist while constructing the mask.
    positions = (sequence * 2 + query) * 8 if explicit_mask else 0
    mask = query * sequence if explicit_mask else 0
    score_matrix = (
        query * sequence * query_heads * 4
        if return_logsumexp
        else 0
    )
    logsumexp = total_query * query_heads * 4 if return_logsumexp else 0
    explicit = (
        gather_kv
        + expanded_kv
        + output
        + positions
        + mask
        + score_matrix
        + logsumexp
    )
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
        "positions_bytes": int(positions),
        "mask_bytes": int(mask),
        "score_matrix_bytes": int(score_matrix),
        "logsumexp_bytes": int(logsumexp),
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
            if request.causal:
                logical = int(request.logical_block_ids[block].item())
                valid = min(valid, position + 1 - logical * int(request.page_size))
            page = int(request.flat_block_table[block].item())
            for offset in range(0, valid, self._REDUCTION_TILE):
                yield page, slice(offset, min(valid, offset + self._REDUCTION_TILE))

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
        request.validate()
        batch = request.batch_view
        counts = request.block_table_indptr[1:] - request.block_table_indptr[:-1]
        if request.return_logsumexp or bool(torch.any(counts != 1)):
            raise KVUnsupportedError(
                "page_local_sdpa rejected {}: multi_page_or_logsumexp requires "
                "an explicitly authorized reference provider".format(phase)
            )
        groups = request.num_query_heads // request.num_kv_heads
        outputs = []
        for index in range(batch.batch_size):
            start = int(batch.query_indptr[index].item())
            end = int(batch.query_indptr[index + 1].item())
            block = int(request.block_table_indptr[index].item())
            page_id = int(request.flat_block_table[block].item())
            logical = int(request.logical_block_ids[block].item())
            valid = int(request.page_valid_tokens[block].item())
            key = request.key_pool_view[page_id, :, :valid, :]
            value = request.value_pool_view[page_id, :, :valid, :]
            key = key.unsqueeze(0).repeat_interleave(groups, dim=1)
            value = value.unsqueeze(0).repeat_interleave(groups, dim=1)
            query = request.query[start:end].transpose(0, 1).unsqueeze(0)
            positions = batch.query_positions[start:end]
            full_prefill = (
                end - start == valid
                and logical == 0
                and bool(torch.equal(positions, torch.arange(valid, device=positions.device)))
            )
            simple_decode = (
                end - start == 1 and not full_prefill
                and int(positions[0].item()) >= logical * request.page_size + valid - 1
            )
            mask = None
            if request.causal and not (full_prefill or simple_decode):
                key_positions = logical * request.page_size + torch.arange(
                    valid, device=query.device)
                mask = _build_explicit_causal_mask(key_positions, positions)
            output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=0.0,
                is_causal=bool(request.causal and full_prefill and valid > 1),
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
        return _gather_sdpa_workspace_breakdown(
            batch_size=len(rows),
            max_sequence_length=max(row.visible_length for row in rows),
            max_query_length=max(row.query_length for row in rows),
            total_query_tokens=sum(row.query_length for row in rows),
            num_query_heads=request.num_query_heads,
            num_kv_heads=request.num_kv_heads,
            head_dim=request.head_dim,
            dtype_bytes=request.key_pool_view.element_size(),
            explicit_mask=any(row.build_mask for row in rows),
            return_logsumexp=request.return_logsumexp,
        )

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
        )
        return PagedWorkspaceEstimate(
            breakdown["total_bytes"],
            "full_layer_kv_sdpa_guarded",
            True,
            True,
            False,
        )

    def _execute(self, request, phase, *, checked_rows=None):
        rows = _gather_sdpa_rows(request) if checked_rows is None else checked_rows
        workspace_breakdown = self._workspace_breakdown(request, rows)
        outputs = []
        lse_outputs = []
        groups = request.num_query_heads // request.num_kv_heads
        for row in rows:
            keys = []
            values = []
            key_positions = [] if row.build_mask else None
            for page_id, logical, valid in row.pages:
                keys.append(request.key_pool_view[page_id, :, :valid, :])
                values.append(request.value_pool_view[page_id, :, :valid, :])
                if key_positions is not None:
                    key_positions.append(torch.arange(
                        logical * request.page_size,
                        logical * request.page_size + valid,
                        device=request.query.device,
                    ))
            key = torch.cat(keys, dim=1).unsqueeze(0).repeat_interleave(groups, dim=1)
            value = torch.cat(values, dim=1).unsqueeze(0).repeat_interleave(groups, dim=1)
            query = request.query[row.query_start:row.query_end].transpose(0, 1).unsqueeze(0)
            mask = None
            if key_positions is not None:
                positions = torch.tensor(row.positions, dtype=torch.int64, device=query.device)
                mask = _build_explicit_causal_mask(torch.cat(key_positions), positions)
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask if row.sdpa_mask else None,
                dropout_p=0.0,
                is_causal=row.implicit_causal,
                scale=float(request.softmax_scale),
            )
            outputs.append(output.squeeze(0).transpose(0, 1))
            if request.return_logsumexp:
                scores = torch.matmul(query.float(), key.float().transpose(-1, -2))
                scores *= float(request.softmax_scale)
                if request.causal:
                    scores.masked_fill_(~mask, -float("inf"))
                lse_outputs.append(torch.logsumexp(scores, dim=-1).squeeze(0).transpose(0, 1))
        return PagedAttentionOutput(
            output=torch.cat(outputs, dim=0),
            logsumexp=(torch.cat(lse_outputs, dim=0) if lse_outputs else None),
            provider_metrics={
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
        rows=_gather_sdpa_rows(request,exact_dense=True)
        physical=[physical for row in rows for physical,_,_ in row.pages]
        if len(set(physical)) != len(physical):
            raise KVUnsupportedError("request-private ragged Prefill owners share a physical page")
        required=self.estimate_ragged_prefill_bound(len(rows),max(r.visible_length for r in rows),
            max(r.query_length for r in rows),sum(r.query_length for r in rows),request.num_query_heads,
            request.num_kv_heads,request.head_dim,request.key_pool_view.element_size())
        if required>budget:
            raise KVUnsupportedError("actual ragged Prefill workspace exceeds bound")
        return partial(self._execute,request,"prefill",checked_rows=rows)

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
