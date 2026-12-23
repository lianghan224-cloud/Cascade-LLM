"""Exact softmax over a bounded selected tiered-KV working set.

The provider deliberately loads one selected layer page at a time.  It uses a
two-pass softmax (global maximum, then numerator/denominator) so the complete
KV sequence never has to be materialized on the compute device.  The caller's
``page_loader`` owns residency, migration fences, and the compute pin for the
duration of each yielded page.
"""

from contextlib import contextmanager
import time

import torch

from .abi import PagedAttentionOutput


def _output_dtype(name, fallback):
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(str(name), fallback)


class TieredStreamingExactAttention:
    """Torch attention whose resident selected working set is one page.

    Dense Selection is exact over the complete context.  RGKV Selection is
    exact over its selected logical pages but intentionally sparse relative to
    the request.  Residency streaming must support both; quality qualification
    remains the Selection policy's responsibility.
    """

    name = "tiered_streaming_exact_torch"

    def execute(self, request, page_loader, page_metadata=None):
        batch = request.batch_view
        if batch.batch_size != 1:
            raise NotImplementedError(
                "tiered streaming exact attention currently supports batch 1"
            )
        # Explicit FP32 operands alone do not protect einsum under autocast.
        with torch.autocast(device_type=request.query.device.type, enabled=False):
            return self._execute_fp32(request, page_loader, page_metadata)

    def execute_ragged_dense(self,request,page_loader,entries,owners,scope):
        """Research-only. Validate all owner and position spans before any pin."""
        from .tiered_ragged_research import _Scope
        from itertools import accumulate
        if type(scope) is not _Scope or scope._identity[4] is not self:
            raise ValueError("tiered ragged computation needs its explicitly bound scope")
        scope.check()
        b=request.batch_view
        ids=tuple(st.request_id for st in owners)
        lengths=b.host_query_lengths; seq=b.host_sequence_lengths; p=request.page_size
        scope.guard(owners,lengths)
        if (ids!=b.request_ids or type(seq) is not tuple or len(seq)!=len(owners)
                or type(b.layer) is not int or not 0<=b.layer<scope.runtime.layer_count
                or tuple(st.layer_lengths[b.layer] for st in owners)!=seq
                or (not scope.is_sparse and (request.selected_pages.exact is not True or request.selected_pages.selection_name!="dense"))
                or request.causal is not True
                or any(type(s) is not int or not q<=s<=scope.plan.max_context_tokens for s,q in zip(seq,lengths))):
            raise ValueError("tiered dense row order, selection or length changed")
        qptr=tuple(accumulate((0,*lengths))); counts=tuple((s+p-1)//p for s in seq)
        full_pptr=tuple(accumulate((0,*counts)))
        if scope.is_sparse:
            from ...kv.selection.ragged_sparse import validate_receipt
            counts=validate_receipt(scope.runtime,request.selected_pages,owners,b.layer,seq,entries)
        pptr=tuple(accumulate((0,*counts)))
        positions=tuple(x for s,q in zip(seq,lengths) for x in range(s-q,s))
        # Single bounded host bridge on CUDA. Verify lengths and ordinal
        # before staging; neither a corrupted ptr nor a long tail controls allocation.
        fields=((b.query_indptr,qptr), (b.query_lengths,lengths), (b.sequence_lengths,seq),
                (b.query_positions,positions), (request.block_table_indptr,pptr), (b.block_table_indptr,full_pptr),
                (b.tail_valid_tokens,tuple((s-1)%p+1 for s in seq)))
        if any(t.ndim != 1 or t.numel() != len(expected) or t.dtype not in (torch.int32,torch.int64)
               or t.device != request.query.device for t,expected in fields):
            raise ValueError("invalid dense tiered metadata geometry or placement")
        actual = torch.cat(tuple(t.to(torch.int64) for t,_ in fields))
        expected = tuple(v for _, field in fields for v in field)
        if (tuple(actual.tolist()) != expected or int(request.query.shape[0])!=qptr[-1]
                or tuple(request.query.shape[1:])!=(scope.runtime.num_query_heads,scope.runtime.head_dim)
                or (request.num_query_heads,request.num_kv_heads,request.head_dim,request.page_size) !=
                   (scope.runtime.num_query_heads,scope.runtime.num_kv_heads,scope.runtime.head_dim,scope.runtime.page_size)
                or request.query.device!=scope.runtime.device or request.query.dtype!=scope.runtime.dtype
                or request.softmax_scale != scope.runtime.softmax_scale or pptr[-1]!=len(entries)):
            raise ValueError("invalid dense tiered batch offsets, logical positions or operands")
        bridge_bytes = 8*len(expected) if actual.device.type=="cuda" else 0
        del actual
        handles=set()
        for r,owner in enumerate(owners):
            for j,entry in enumerate(entries[pptr[r]:pptr[r+1]]):
                handle=entry.handle
                logical=entry.logical_block_id
                if ((not scope.is_sparse and logical!=j) or not 0<=logical<len(owner.block_table.handles)
                        or handle!=owner.block_table.handles[logical]
                        or entry.valid_tokens!=min(p,seq[r]-p*logical) or handle.identity() in handles):
                    raise ValueError("wrong owner, duplicate page, sparse selection or incorrect tail")
                handles.add(handle.identity())
        workspace=scope.require_workspace(lengths,request.return_logsumexp)
        # State and accumulators belong to exactly one row; no full KV buffer
        # and no query/score padding to the batch maximum.
        with torch.autocast(device_type=request.query.device.type,enabled=False):
            output=torch.empty_like(request.query,dtype=_output_dtype(request.output_dtype,request.query.dtype))
            lse=(torch.empty(request.query.shape[:2],device=request.query.device,dtype=torch.float32)
                 if request.return_logsumexp else None)
            metadata=tuple((e.logical_block_id,e.valid_tokens) for e in entries)
            for r in range(len(owners)):
                a,z=qptr[r:r+2];lo,hi=pptr[r:r+2]
                row=self._execute_fp32(request,lambda i,lo=lo:page_loader(lo+i),metadata[lo:hi],
                                       query_span=slice(a,z),count=hi-lo,
                                       pv_weight_rounding=scope.plan.pv_weight_rounding)
                output[a:z].copy_(row.output)
                if lse is not None:lse[a:z].copy_(row.logsumexp)
                del row
        return PagedAttentionOutput(output,lse,dict(provider=self.name,actual_attention_provider=self.name,
            **({"pv_weight_rounding": scope.plan.pv_weight_rounding} if scope.plan.pv_weight_rounding != "fp32" else {}),
            phase="tiered_streaming",native_tick=(request.selected_pages.selection_name+"_two_pass" if scope.is_sparse else "tiered_dense_ragged_two_pass"),attention_batch_size=len(ids),
            request_ids=ids,query_tokens=lengths,page_counts=counts,streamed_page_visits=2*len(entries),
            workspace_bytes=workspace,workspace_is_estimate=True,
            validation_metadata_d2h_bytes=bridge_bytes, validation_metadata_host_bridges=int(bool(bridge_bytes)),
            finite_row_scalar_readbacks=len(owners) if request.query.device.type=="cuda" else 0,full_kv_workspace=False,full_score_matrix=False,
            resident_working_set_pages=1,streaming_passes=2,selection_exact=request.selected_pages.exact,
            selection=request.selected_pages.selection_name, selected_request_pages=request.selected_pages.metadata.get("request_pages")))

    def _execute_fp32(self, request, page_loader, page_metadata, *, query_span=None,count=None,
                      pv_weight_rounding="fp32"):
        batch = request.batch_view
        page_count = int(request.flat_block_table.numel()) if count is None else count
        if page_count <= 0:
            raise RuntimeError("tiered attention selection is empty")
        if page_metadata is not None and len(page_metadata) != page_count:
            raise ValueError("tiered page metadata does not align with selection")

        started = time.perf_counter()
        query = (request.query if query_span is None else request.query[query_span]).float()
        query_positions = (batch.query_positions if query_span is None else batch.query_positions[query_span]).to(
            device=query.device, dtype=torch.long
        )
        query_count, query_heads, head_dim = query.shape
        groups = int(request.num_query_heads) // int(request.num_kv_heads)
        global_max = torch.full(
            (query_count, query_heads),
            -float("inf"),
            dtype=torch.float32,
            device=query.device,
        )

        def scores_for(index, key):
            if page_metadata is None:
                logical = int(request.logical_block_ids[index].item())
                valid = int(request.page_valid_tokens[index].item())
            else:
                logical, valid = page_metadata[index]
                logical, valid = int(logical), int(valid)
            if valid <= 0 or valid > int(request.page_size):
                raise ValueError("selected tiered page has invalid valid_tokens")
            if tuple(key.shape) != (
                int(request.num_kv_heads),
                int(request.page_size),
                int(request.head_dim),
            ):
                raise ValueError("tiered key page has invalid HND geometry")
            expanded = key[:, :valid, :].float().repeat_interleave(groups, dim=0)
            scores = torch.einsum("qhd,htd->qht", query, expanded)
            scores.mul_(float(request.softmax_scale))
            if request.causal:
                key_positions = torch.arange(
                    logical * int(request.page_size),
                    logical * int(request.page_size) + valid,
                    dtype=torch.long,
                    device=query.device,
                )
                visible = key_positions.view(1, 1, -1) <= query_positions.view(
                    -1, 1, 1
                )
                scores.masked_fill_(~visible, -float("inf"))
            return scores, valid

        # Pass 1 establishes one exact normalization maximum across all waves.
        for index in range(page_count):
            with page_loader(index) as payload:
                key, _ = payload
                scores, _ = scores_for(index, key)
                global_max = torch.maximum(global_max, scores.amax(dim=-1))
        if not bool(torch.isfinite(global_max).all()):
            raise RuntimeError("one or more queries have no visible tiered KV page")

        denominator = torch.zeros_like(global_max)
        numerator = torch.zeros(
            (query_count, query_heads, head_dim),
            dtype=torch.float32,
            device=query.device,
        )
        # Pass 2 reloads bounded waves and accumulates the exact softmax sum.
        for index in range(page_count):
            with page_loader(index) as payload:
                key, value = payload
                if query_span is not None and (key.shape!=value.shape or key.dtype!=request.query.dtype
                        or value.dtype!=key.dtype or key.device!=query.device or value.device!=key.device):
                    raise ValueError("tiered page payload layout or placement changed")
                scores, valid = scores_for(index, key)
                weights = torch.exp(scores - global_max.unsqueeze(-1))
                values = value[:, :valid, :].float().repeat_interleave(
                    groups, dim=0
                )
                denominator.add_(weights.sum(dim=-1))
                if pv_weight_rounding == "bf16_exp":
                    # FP32 denominator is untouched. Round only this tile,
                    # then perform each PV product / accumulation in FP32.
                    weights = weights.to(torch.bfloat16).float()
                numerator.add_(torch.einsum("qht,htd->qhd", weights, values))

        output = (numerator / denominator.unsqueeze(-1)).to(
            _output_dtype(request.output_dtype, request.query.dtype)
        )
        lse = (
            torch.log(denominator) + global_max
            if request.return_logsumexp
            else None
        )
        element_size = query.element_size()
        workspace_bytes = (
            global_max.numel()
            + denominator.numel()
            + numerator.numel()
            + query_count * query_heads * int(request.page_size)
        ) * element_size
        return PagedAttentionOutput(
            output=output,
            logsumexp=lse,
            provider_metrics={
                "provider": self.name,
                "phase": "tiered_streaming",
                "wall_ms": (time.perf_counter() - started) * 1000.0,
                "workspace_bytes": int(workspace_bytes),
                "full_kv_workspace": False,
                "full_score_matrix": False,
                "resident_working_set_pages": 1,
                "streaming_passes": 2,
                "streamed_page_visits": 2 * page_count,
                "selection_exact": bool(request.selected_pages.exact),
            },
        )
