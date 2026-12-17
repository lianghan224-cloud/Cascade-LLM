"""Optional SM86 paged BF16 kernels, using Cascade's validated dense page tables."""

from functools import lru_cache
from importlib.metadata import distribution, version

import torch

from ...kv.errors import KVUnsupportedError
from .abi import PagedAttentionOutput
from .base import PagedAttentionBackend
from .capability import PagedAttentionCapability
from .workspace import PagedWorkspaceEstimate


@lru_cache(maxsize=1)
def flash2_kernel():
    if version("vllm") != "0.10.1":
        raise KVUnsupportedError("BF16 provider requires the qualified vLLM 0.10.1 CUDA operators")
    if torch.__version__ == "2.7.1+cu126":
        # The pinned Linux wheel exposes these operators without an engine.
        dist = distribution("vllm")
        for lib in ("_C", "vllm_flash_attn/_vllm_fa2_C"):
            torch.ops.load_library(str(dist.locate_file(f"vllm/{lib}.abi3.so")))
        return _paged_varlen
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    return flash_attn_varlen_func


def _paged_varlen(*, q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k,
                  max_seqlen_k, causal, block_table, fa_version, softmax_scale, window_size):
    if fa_version != 2 or not causal or window_size != (-1, -1):
        raise KVUnsupportedError("expected full causal FlashAttention2")
    torch.ops._vllm_fa2_C.varlen_fwd(
        q, k, v, out, cu_seqlens_q, torch.zeros_like(cu_seqlens_q), seqused_k,
        None, block_table, None, max_seqlen_q, max_seqlen_k, 0.0, softmax_scale,
        False, True, -1, -1, 0.0, False, None)


def dense_ranges(request, *, expected_geometry=(32, 8, 128)):
    """Accept only dense, contiguous logical pages and a strictly causal suffix."""
    batch = request.batch_view
    if request.value_pool_view.dtype != torch.bfloat16:
        raise KVUnsupportedError("expected BF16 values")
    for vector in (request.flat_block_table, request.block_table_indptr,
                   request.logical_block_ids, request.page_valid_tokens,
                   batch.sequence_lengths, batch.query_lengths, batch.query_indptr,
                   request.query_positions):
        if vector.ndim != 1 or vector.dtype not in (torch.int32, torch.int64):
            raise KVUnsupportedError("expected integer page and token vectors")
    if not request.causal or request.return_logsumexp or not request.selected_pages.exact:
        raise KVUnsupportedError("FlashAttention2 requires exact dense causal attention")
    if request.selected_pages.selection_name != "dense":
        raise KVUnsupportedError("sparse selection is not supported")
    if request.query.dtype != torch.bfloat16 or request.key_pool_view.dtype != torch.bfloat16:
        raise KVUnsupportedError("expected BF16 query and KV")
    geometry = (request.num_query_heads, request.num_kv_heads, request.head_dim)
    if geometry != expected_geometry:
        kind = "MHA" if expected_geometry[0] == expected_geometry[1] else "GQA"
        raise KVUnsupportedError("unsupported {} geometry".format(kind))
    if request.page_size != 16 or not 1 <= batch.batch_size <= 16:
        raise KVUnsupportedError("invalid block size or batch size")
    for actual, expected in (
        (request.flat_block_table, batch.flat_block_table),
        (request.block_table_indptr, batch.block_table_indptr),
        (request.logical_block_ids, batch.flat_logical_block_ids),
        (request.page_valid_tokens, batch.flat_page_valid_tokens),
    ):
        if not torch.equal(actual, expected):
            raise KVUnsupportedError("selected page mapping does not match dense batch")
    lengths = batch.host_sequence_lengths or tuple(batch.sequence_lengths.tolist())
    queries = batch.host_query_lengths or tuple(batch.query_lengths.tolist())
    if tuple(batch.sequence_lengths.tolist()) != lengths or tuple(batch.query_lengths.tolist()) != queries:
        raise KVUnsupportedError("lengths do not match host metadata")
    boundaries, qbound = batch.block_table_indptr.tolist(), batch.query_indptr.tolist()
    physical = request.flat_block_table.tolist()
    logical = request.logical_block_ids.tolist()
    valid = request.page_valid_tokens.tolist()
    positions = request.query_positions.tolist()
    if not (len(lengths) == len(queries) == batch.batch_size
            and len(boundaries) == len(qbound) == batch.batch_size + 1
            and len(logical) == len(valid) == len(physical)
            and len(positions) == request.query.shape[0]):
        raise KVUnsupportedError("incomplete or oversized batch metadata")
    if (boundaries[0] != 0 or boundaries[-1] != len(physical) or qbound[0] != 0
            or qbound[-1] != request.query.shape[0]
            or any(p < 0 or p >= request.key_pool_view.shape[0] for p in physical)):
        raise KVUnsupportedError("page table outside KV pool")
    rows = []
    for index, (n, q) in enumerate(zip(lengths, queries)):
        left, right = boundaries[index:index + 2]
        start, end = qbound[index:index + 2]
        count = (n + 15) // 16
        if not (1 <= q <= min(n, 512) and n <= 16384 and right - left == count
                and end - start == q and logical[left:right] == list(range(count))
                and valid[left:right] == [16] * (count - 1) + [n - 16 * (count - 1)]
                and positions[start:end] == list(range(n - q, n))):
            raise KVUnsupportedError("non-dense table, invalid causal positions or unsupported length")
        rows.append((start, end, left, right, n))
    return rows


class Flash2PagedBF16(PagedAttentionBackend):
    """Execute one independent attention shape per sequence on existing paged KV."""

    name = "flash2_paged_bf16"
    # Bound includes one FP32 split accumulation tile per split, LSE, page metadata
    # and output for one active sequence. Keep the budget independent of context.
    scratch_limit = 256 * 1024 ** 2

    def capability(self):
        return PagedAttentionCapability(
            provider_name=self.name, provider_version="1", provider_abi=1,
            architectures=("sm86",), dtypes=("bf16",), page_sizes=(16,), head_dims=(128,),
            supports_mha=False, supports_gqa=True, supports_mqa=False,
            supports_decode=True, supports_prefill=True, supports_ragged_batch=True,
            supports_partial_tail=True, supports_cuda_graph=False,
            numerical_contract_version=1, requires_full_kv_workspace=False,
            requires_full_score_matrix=False, qualification_status="experimental")

    def estimate_workspace_shape(self, shape):
        self.validate_shape(shape)
        if (shape.batch_size > 16 or shape.max_sequence_length > 16384
                or (shape.num_query_heads, shape.num_kv_heads) != (32, 8)):
            raise KVUnsupportedError("outside the qualified FlashAttention2 geometry")
        return PagedWorkspaceEstimate(self.scratch_limit, self.name, False, False, False)

    def estimate_workspace(self, request):
        return PagedWorkspaceEstimate(self.scratch_limit, self.name, False, False, False)

    def _execute(self, request, phase):
        request.validate()
        rows = dense_ranges(request)
        kernel = flash2_kernel()
        output = torch.empty_like(request.query)
        # Only transpose the two page dimensions. The backend consumes strides
        # directly; there is no full KV gather and no per-request copy of the pool.
        key = request.key_pool_view.transpose(1, 2)
        value = request.value_pool_view.transpose(1, 2)
        for i, (start, end, left, right, n) in enumerate(rows):
            table = request.flat_block_table[left:right].to(torch.int32).reshape(1, -1)
            ptr = request.query_indptr[i:i + 2].to(torch.int32) - start
            used = request.sequence_lengths[i:i + 1].to(torch.int32)
            kernel(q=request.query[start:end], k=key, v=value, out=output[start:end],
                   cu_seqlens_q=ptr, max_seqlen_q=end - start, seqused_k=used,
                   max_seqlen_k=n, causal=True, block_table=table, fa_version=2,
                   softmax_scale=float(request.softmax_scale), window_size=(-1, -1))
        return PagedAttentionOutput(output, None, dict(
            provider=self.name, phase=phase, workspace_bytes=self.scratch_limit,
            full_kv_workspace=False, full_score_matrix=False, requestwise_calls=len(rows)))

    def prefill(self, request):
        return self._execute(request, "prefill")

    def decode(self, request):
        return self._execute(request, "decode")
