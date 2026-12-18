"""Experimental short Native decode: planned singleton or packed BF16 B2."""
from dataclasses import replace
from functools import lru_cache, partial

import torch

from .abi import PagedAttentionInput, PagedAttentionOutput
from .native_flash_sdpa import (
    NATIVE_FLASH_SDPA_DECODE, OP_NAME as SINGLE_OP, NativeFlashSDPADecodeBackend, NativeFlashSDPAMHADecodeBackend,
    validate_native_flash_profile,
)
from .native_flash_sdpa_b2_pack import (
    D, HQ, MAX_VISIBLE, PAGE, prepare_lookup_torch,
    pack_torch_operands,
)

NAME = "native_flash_sdpa_decode_b2"
VARLEN_OP = "aten::_flash_attention_forward"
VARLEN_SCHEMA = (
    VARLEN_OP + "(Tensor query, Tensor key, Tensor value, Tensor? cum_seq_q, "
    "Tensor? cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, "
    "bool is_causal, bool return_debug_mask, *, float? scale=None, "
    "SymInt? window_size_left=None, SymInt? window_size_right=None, "
    "Tensor? seqused_k=None, Tensor? alibi_slopes=None) -> "
    "(Tensor output, Tensor softmax_logsumexp, Tensor philox_seed, "
    "Tensor philox_offset, Tensor debug_attn_mask)"
)
_SINGLE = NativeFlashSDPADecodeBackend()


@lru_cache(maxsize=1)
def native_varlen_flash_op():
    _SINGLE._check(torch.__version__ == "2.4.1+cu121" and torch.version.cuda == "12.1",
                   "requires pinned PyTorch 2.4.1+cu121 native Flash varlen ABI")
    try:
        op = torch.ops.aten._flash_attention_forward.default
        available = torch._C._dispatch_has_kernel_for_dispatch_key(VARLEN_OP, "CUDA")
        schema = str(op._schema)
    except (AttributeError, RuntimeError) as error:
        raise RuntimeError("pinned Native Flash varlen CUDA operator is unavailable") from error
    _SINGLE._check(available and schema == VARLEN_SCHEMA, "missing CUDA varlen op/schema")
    return op


class NativeFlashSDPAB2DecodeBackend(NativeFlashSDPADecodeBackend):
    name = NAME
    singleton = _SINGLE
    phase_separated_native_b2 = True
    admission_profile = replace(
        _SINGLE.admission_profile, decode_provider=NAME,
        prefill_workloads=("full_prefill",), operand_layout="repeat_kv_packed_b2",
    )

    def capability(self):
        return replace(super().capability(), supports_ragged_batch=True)

    def validate_profile(self, policy, prefill, device, geometry, allow_reference=False):
        self._check(policy.attention_backend == self.name, "wrong opt-in provider")
        validate_native_flash_profile(
            replace(policy, attention_backend=NATIVE_FLASH_SDPA_DECODE),
            prefill, device, geometry, allow_reference,
            expected_geometry=self.geometry, check=self._check,
        )
        return native_varlen_flash_op()

    def admit_append(self, requests, query_lengths):
        self._check(len(requests) == len(query_lengths) in (1, 2), "unsupported request count")
        if len(requests) == 2:
            self._check(query_lengths == (1, 1), "two-request append requires Decode Q=1")
            for state in requests:
                pending = state.pending_append
                start = state.sequence_length if pending is None else pending.start
                self._check(start >= 1, "B2 append never mixes Prefill with Decode")
        else:
            state = requests[0]
            pending = state.pending_append
            start = state.sequence_length if pending is None else pending.start
            self._check(start == 0 or query_lengths == (1,),
                        "short Native B2 only admits full Prefill or Q1 Decode")
        for state, tokens in zip(requests, query_lengths):
            self.singleton.admit_append((state,), (tokens,))

    def _b2_batch(self, batch):
        sizes = batch.host_sequence_lengths
        self._check(batch.batch_size == 2 and batch.host_query_lengths == (1, 1)
                    and type(sizes) is tuple and len(sizes) == 2
                    and all(type(n) is int and 2 <= n <= MAX_VISIBLE for n in sizes),
                    "requires two cached Q1 rows with terminal visible context 2..64")

    def admit_attention(self, batch, query, device, causal, return_logsumexp, workload, page_count):
        if batch.batch_size == 1:
            self._check(workload in ("full_prefill", "decode"), "chunked or mixed Prefill unsupported")
            return self.singleton.admit_attention(
                batch, query, device, causal, return_logsumexp, workload, page_count)
        self._b2_batch(batch)
        self._check(workload == "decode" and causal is True and not return_logsumexp
                    and query.device == device and query.dtype == torch.bfloat16
                    and query.shape == (2, self.geometry[0], self.geometry[2]), "B2 accepts causal Decode only")

    def validate_profile_request(self, request, architecture=None):
        self._check(type(request) is PagedAttentionInput, "requires exact Host PagedAttentionInput")
        if request.batch_view.batch_size == 1:
            return self.singleton.validate_profile_request(request, architecture)
        self._b2_batch(request.batch_view)
        self._check(architecture in (None, "sm86")
                    and (request.num_query_heads, request.num_kv_heads, request.head_dim,
                         request.page_size) == (*self.geometry, PAGE),
                    "unsupported architecture or geometry")

    def decode_route(self, request):
        return ("planned_native_singleton", SINGLE_OP) if request.batch_view.batch_size == 1 else (
            "native_packed_varlen_b2", VARLEN_OP)

    def prepare_decode(self, request):
        """Validate and freeze metadata inside the existing ownership pin scope."""
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self._check(torch.cuda.get_device_capability(request.query.device) == (8, 6),
                    "requires SM86")
        if request.batch_view.batch_size == 1:
            self._check(2 <= request.batch_view.host_sequence_lengths[0] <= MAX_VISIBLE,
                        "singleton Decode needs a cached prefix")
            return partial(self._decode_single, request)

        self.admit_attention(request.batch_view, request.query, request.query.device,
                             request.causal, request.return_logsumexp, "decode",
                             request.key_pool_view.shape[0])
        return self._prepare_pair(request)

    def _prepare_pair(self, request):
        op = native_varlen_flash_op()
        lookup = prepare_lookup_torch(request, expected_device=request.query.device,
                                      host_abi_type=PagedAttentionInput)
        return partial(self._decode_two, request, lookup, op)

    def decode(self, request):
        # Mirrors the dispatcher contract; actual cache pins are owned externally.
        request.validate()
        return self.prepare_decode(request)()

    def _decode_single(self, request):
        output = self.singleton.decode(request)
        return PagedAttentionOutput(
            output.output, output.logsumexp, dict(
                output.provider_metrics, provider=self.name,
                actual_attention_provider=self.singleton.name,
                native_tick="planned_native_singleton", attention_operator_calls=1,
                attention_batch_size=1,
            ),
        )

    def _decode_two(self, request, lookup, op):
        (q, k, v, cu_q, cu_k, max_q, max_k), metrics = pack_torch_operands(request, lookup)
        output, *_ = op(q, k, v, cu_q, cu_k, max_q, max_k, 0.0, False, False,
                        scale=float(request.softmax_scale))
        self._check(output.shape == q.shape and output.dtype == q.dtype
                    and output.device == q.device and output.is_contiguous(),
                    "unexpected Native Flash varlen output")
        return PagedAttentionOutput(
            output, None, dict(
                metrics, provider=self.name, phase="decode", native_op=VARLEN_OP,
                native_tick="native_packed_varlen_b2", workspace_bytes=self.workspace_bytes,
                full_score_matrix=False, attention_operator_calls=1, attention_batch_size=2,
                native_operand_layout=self.admission_profile.operand_layout,
            ),
        )


class NativeFlashSDPAMHASerialRowsBackend(NativeFlashSDPAB2DecodeBackend):
    """Numeric compact-MHA profile of the shared bounded serial row composer."""
    name = "native_flash_sdpa_decode_mha_serial_rows"
    singleton = NativeFlashSDPAMHADecodeBackend()
    requires_model_schedule_binding = True
    geometry = singleton.geometry
    tick = "native_serial_rows_b2"
    admission_profile = replace(
        singleton.admission_profile, decode_provider=name, prefill_workloads=("full_prefill",),
        operand_layout="compact_mha_serial_rows",
    )
    operand_layout = admission_profile.operand_layout

    def validate_profile(self, policy, prefill, device, geometry, allow_reference=False):
        self._check(policy.attention_backend == self.name, "wrong opt-in provider")
        return self.singleton.validate_profile(
            replace(policy, attention_backend=self.singleton.name), prefill, device, geometry, allow_reference)

    def admit_append(self, requests, query_lengths):
        self._check(len({s.request_id for s in requests}) == len(requests)
                    and all(type(q) is int and q > 0 for q in query_lengths),
                    "requires distinct request owners and positive integer lengths")
        return super().admit_append(requests, query_lengths)

    def decode_route(self, request):
        return ("planned_native_singleton" if request.batch_view.batch_size == 1 else self.tick), SINGLE_OP

    def _prepare_pair(self, request):
        from .native_serial_rows import prepare_serial_native_rows

        return prepare_serial_native_rows(request, singleton=self.singleton, provider=self, tick=self.tick)
