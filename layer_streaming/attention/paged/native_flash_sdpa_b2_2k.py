"""Opt-in Native two-request Decode, with the already-bounded 2K singleton."""
from dataclasses import replace
from functools import partial

import torch

from . import native_flash_sdpa_b2 as b2
from .abi import PagedAttentionInput, PagedAttentionOutput
from .native_flash_sdpa import NativeFlashSDPA2KDecodeBackend, OP_NAME, validate_native_flash_profile
from .native_flash_sdpa_b2_pack import D, HKV, HQ, PAGE, pack_torch_operands, prepare_lookup_torch

NAME = "native_flash_sdpa_decode_b2_2k"
MAX_PREFILL = 2048
MAX_VISIBLE = 2050
MAX_RESERVATION = 2051
MIN_USABLE_PAGES = 2 * ((MAX_RESERVATION + PAGE - 1) // PAGE)
# Independent admission allowances, not measured CUDA peaks. Model activations,
# KV pool, pinned weights and the normal margin are separate.
DECODE_WORKSPACE_BYTES = 128 << 20
PREFILL_WORKSPACE_BYTES = 128 << 20
_SINGLE_2K = NativeFlashSDPA2KDecodeBackend()


class NativeFlashSDPAB2_2KDecodeBackend(b2.NativeFlashSDPAB2DecodeBackend):
    name = NAME
    singleton = _SINGLE_2K
    phase_separated_native_b2_2k = True
    workspace_bytes = DECODE_WORKSPACE_BYTES
    prefill_workspace_bytes = PREFILL_WORKSPACE_BYTES
    max_visible_length = MAX_VISIBLE
    max_request_length = MAX_RESERVATION
    max_full_prefill = MAX_PREFILL
    admission_profile = replace(
        _SINGLE_2K.admission_profile, decode_provider=NAME,
        prefill_workloads=("full_prefill",), workspace_bytes=DECODE_WORKSPACE_BYTES,
        operand_layout="repeat_kv_packed_b2_2k",
    )

    def validate_profile(self, policy, prefill, device, geometry, allow_reference=False):
        self._check(policy.attention_backend == self.name, "wrong opt-in provider")
        validate_native_flash_profile(
            replace(policy, attention_backend=self.singleton.name), prefill, device, geometry, allow_reference,
            expected_geometry=self.geometry, check=self._check,
        )
        return b2.native_varlen_flash_op()

    def validate_page_capacity(self, page_count, reserved_free_pages):
        self._check(type(page_count) is int and type(reserved_free_pages) is int
                    and reserved_free_pages >= 0 and page_count - reserved_free_pages >= MIN_USABLE_PAGES,
                    "Native B2-2K requires at least 258 usable pages plus any pool reserve")

    def admit_append(self, requests, query_lengths):
        width = len(requests)
        self._check(width == len(query_lengths) in (1,2)
                    and all(type(q) is int and q > 0 for q in query_lengths)
                    and len({s.request_id for s in requests}) == width,
                    "Native B2-2K permits one full Prefill or distinct Q1 rows")
        for state,tokens in zip(requests,query_lengths):
            pending = state.pending_append
            start = state.sequence_length if pending is None else pending.start
            if start == 0:
                self._check(width == 1 and tokens <= MAX_PREFILL,
                            "Native B2-2K requires singleton full Prefill at most 2048")
            else:
                self._check(start > 0 and tokens == 1, "chunked or mixed Prefill unsupported")
            self.singleton.admit_append((state,),(tokens,))

    def _shape(self, batch):
        n = batch.batch_size
        sizes, queries = batch.host_sequence_lengths, batch.host_query_lengths
        self._check(n in (1,2) and type(sizes) is type(queries) is tuple
                    and len(sizes) == len(queries) == n
                    and all(type(s) is int and 1 <= s <= MAX_VISIBLE for s in sizes)
                    and all(type(q) is int and 1 <= q <= MAX_PREFILL for q in queries),
                    "Native B2-2K requires a 2050 visible / 2048 Prefill bounded host request")
        if n == 1 and sizes == queries:
            return "full_prefill"
        self._check(queries == (1,)*n and all(s >= 2 for s in sizes),
                    "Native B2-2K requires terminal Q1 Decode or singleton full Prefill")
        return "decode"

    def admit_attention(self, batch, query, device, causal, return_logsumexp, workload, page_count):
        self.validate_page_capacity(page_count,0)
        self._check(self._shape(batch)==workload, "wrong phase; no chunk, mixed work, or fallback")
        if batch.batch_size == 1:
            return self.singleton.admit_attention(
                batch,query,device,causal,return_logsumexp,workload,page_count)
        self._check(workload=="decode" and causal is True and return_logsumexp is False
                    and query.device==device and query.dtype==torch.bfloat16
                    and query.shape==(2,HQ,D), "Native B2-2K accepts two causal Q1 decode rows only")

    def validate_profile_request(self, request, architecture=None):
        self._bound_target()
        self._check(type(request) is PagedAttentionInput, "requires exact Host PagedAttentionInput")
        self.validate_page_capacity(request.key_pool_view.shape[0],0)
        self._shape(request.batch_view)
        if request.batch_view.batch_size==1:
            return self.singleton.validate_profile_request(request,architecture)
        geom = (request.num_query_heads,request.num_kv_heads,request.head_dim,request.page_size)
        self._check(architecture in (None,self._bound_target().sm) and all(type(x) is int for x in geom)
                    and geom==(HQ,HKV,D,PAGE), "unsupported Native B2-2K hardware or geometry")

    def decode_route(self, request):
        return (("planned_native_singleton",OP_NAME) if request.batch_view.batch_size==1 else
                ("native_packed_varlen_b2_2k",b2.VARLEN_OP))

    def prepare_decode(self, request):
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self._check_execution_device(request.query.device)
        self.admit_attention(request.batch_view,request.query,request.query.device,
                             request.causal,request.return_logsumexp,"decode",request.key_pool_view.shape[0])
        if request.batch_view.batch_size==1:
            return partial(self._decode_single,request)
        lookup=prepare_lookup_torch(request,expected_device=request.query.device,
                                   host_abi_type=PagedAttentionInput,max_visible=MAX_VISIBLE)
        return partial(self._decode_two,request,lookup,b2.native_varlen_flash_op())

    def _decode_single(self, request):
        result=self.singleton.decode(request)
        return PagedAttentionOutput(
            result.output,result.logsumexp,dict(
                result.provider_metrics,provider=self.name,actual_attention_provider=self.singleton.name,
                native_tick="planned_native_singleton",attention_operator_calls=1,attention_batch_size=1))

    def _decode_two(self, request, lookup, op):
        (q,k,v,cu_q,cu_k,max_q,max_k),metrics=pack_torch_operands(request,lookup)
        output,*_=op(q,k,v,cu_q,cu_k,max_q,max_k,0.0,False,False,scale=float(request.softmax_scale))
        self._check(output.shape==q.shape and output.dtype==q.dtype and output.device==q.device
                    and output.is_contiguous(),"unexpected Native Flash varlen output")
        return PagedAttentionOutput(
            output,None,dict(
                metrics,provider=self.name,actual_attention_provider=self.name,phase="decode",
                native_op=b2.VARLEN_OP,native_tick="native_packed_varlen_b2_2k",
                workspace_bytes=self.workspace_bytes,full_score_matrix=False,attention_operator_calls=1,
                attention_batch_size=2,native_operand_layout=self.admission_profile.operand_layout))
