"""Explicit experimental width-4 short Decode; lower widths keep Native B1/B2."""
from dataclasses import replace
from functools import partial

import torch

from .abi import PagedAttentionInput, PagedAttentionOutput
from . import native_flash_sdpa_b2 as b2
from .native_flash_sdpa_b2_pack import D, HKV, HQ, PAGE, MAX_VISIBLE
from .native_flash_sdpa_b2_pack import prepare_lookup_torch, pack_torch_operands

NAME = "native_flash_sdpa_decode_b4_short"
ROWS = 4
WORKSPACE_BYTES = 16 << 20  # admission bound only; not a measured CUDA peak
_LOWER = b2.NativeFlashSDPAB2DecodeBackend()


class NativeFlashSDPAB4ShortBackend(b2.NativeFlashSDPAB2DecodeBackend):
    name = NAME
    lower = _LOWER
    phase_separated_native_b4 = True
    workspace_bytes = WORKSPACE_BYTES
    admission_profile = replace(
        b2.NativeFlashSDPAB2DecodeBackend.admission_profile,
        decode_provider=NAME, workspace_bytes=WORKSPACE_BYTES,
        operand_layout="repeat_kv_packed_b4_short",
    )

    def _b4_batch(self, batch):
        rows = batch.host_query_lengths
        sizes = batch.host_sequence_lengths
        self._check(
            batch.batch_size == ROWS and type(rows) is tuple and len(rows) == ROWS
            and all(type(q) is int and q == 1 for q in rows)
            and type(sizes) is tuple and len(sizes) == ROWS
            and all(type(s) is int and 2 <= s <= MAX_VISIBLE for s in sizes),
            "requires exactly four cached Q1 rows with visible context 2..64",
        )

    def admit_append(self, requests, query_lengths):
        if len(requests) in (1, 2):
            return super().admit_append(requests, query_lengths)
        self._check(
            len(requests) == ROWS and query_lengths == (1,)*ROWS
            and len({state.request_id for state in requests}) == ROWS,
            "four-row append needs distinct cached Q1 requests; width 3 is not a route",
        )
        for state in requests:
            pending = state.pending_append
            start = state.sequence_length if pending is None else pending.start
            self._check(start >= 1, "four-row append never mixes Prefill and Decode")
            # The existing Native per-row limits and transaction checks.
            self.singleton.admit_append((state,),(1,))

    def admit_attention(self, batch, query, device, causal, return_logsumexp, workload, page_count):
        if batch.batch_size in (1, 2):
            return super().admit_attention(
                batch,query,device,causal,return_logsumexp,workload,page_count)
        self._b4_batch(batch)
        self._check(workload == "decode" and causal is True and not return_logsumexp
                    and query.device == device and query.dtype == torch.bfloat16
                    and query.shape == (ROWS,HQ,D), "B4 accepts causal Q1 Decode only")

    def validate_profile_request(self, request, architecture=None):
        self._check(type(request) is PagedAttentionInput, "requires exact Host PagedAttentionInput")
        if request.batch_view.batch_size in (1, 2):
            return super().validate_profile_request(request,architecture)
        self._b4_batch(request.batch_view)
        geom = (request.num_query_heads,request.num_kv_heads,request.head_dim,request.page_size)
        self._check(architecture in (None,self._bound_target().sm) and all(type(x) is int for x in geom)
                    and geom == (HQ,HKV,D,PAGE), "unsupported architecture or geometry")

    def decode_route(self, request):
        if request.batch_view.batch_size in (1,2):
            return super().decode_route(request)
        self._b4_batch(request.batch_view)
        return "native_packed_varlen_b4",b2.VARLEN_OP

    def prepare_decode(self, request):
        self._bound_target()
        if type(request) is PagedAttentionInput and request.batch_view.batch_size in (1,2):
            return partial(self._decode_lower, self.lower.prepare_decode(request))
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self._check_execution_device(request.query.device)
        self.admit_attention(request.batch_view,request.query,request.query.device,
                             request.causal,request.return_logsumexp,"decode",
                             request.key_pool_view.shape[0])
        op = b2.native_varlen_flash_op()
        lookup = prepare_lookup_torch(request,expected_device=request.query.device,
                                      host_abi_type=PagedAttentionInput,rows=ROWS)
        return partial(self._decode_four,request,lookup,op)

    def _decode_lower(self, bound):
        result = bound()
        evidence = dict(result.provider_metrics)
        evidence.setdefault("actual_attention_provider", self.lower.name)
        evidence["provider"] = self.name
        return PagedAttentionOutput(result.output,result.logsumexp,evidence)

    def _decode_four(self, request, lookup, op):
        (q,k,v,cu_q,cu_k,max_q,max_k),metrics = pack_torch_operands(request,lookup)
        output, *_ = op(q,k,v,cu_q,cu_k,max_q,max_k,0.0,False,False,
                        scale=float(request.softmax_scale))
        self._check(output.shape == q.shape and output.dtype == q.dtype
                    and output.device == q.device and output.is_contiguous(),
                    "unexpected Native Flash varlen output")
        return PagedAttentionOutput(
            output,None,dict(
                metrics,provider=self.name,phase="decode",native_op=b2.VARLEN_OP,
                native_tick="native_packed_varlen_b4",workspace_bytes=self.workspace_bytes,
                full_score_matrix=False,attention_operator_calls=1,attention_batch_size=ROWS,
                native_operand_layout=self.admission_profile.operand_layout,
            ),
        )
