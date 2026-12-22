"""Experimental, bounded decode using the pinned PyTorch CUDA Flash SDPA op.

The existing Generic KV kernel and Ownership keep all writes, pins and fences.
This compute backend never selects an SDPA fallback or changes global flags.
"""

import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from types import MappingProxyType

import torch

from ...attention_target import AttentionTarget, LEGACY_SM
from ...kv.errors import KVUnsupportedError
from ...kv_policy import KVAccuracy, KVDataType, KVReusePolicy, KVSelectionPolicy, KVStoragePolicy
from .abi import PagedAttentionInput, PagedAttentionOutput
from .base import PagedAttentionBackend
from .capability import PagedAttentionCapability
from .flash2_bf16 import dense_ranges
from .workspace import PagedWorkspaceEstimate

_LEGACY_TARGET = AttentionTarget()

NATIVE_FLASH_SDPA_DECODE = "native_flash_sdpa_decode"
NATIVE_FLASH_SDPA_MHA_DECODE = "native_flash_sdpa_decode_mha"
NATIVE_FLASH_SDPA_DECODE_2K = "native_flash_sdpa_decode_2k"
MAX_SEQUENCE = 64
PREFILL = "gather_sdpa_prefill"
GEOMETRY = (32, 8, 128)
MHA_GEOMETRY = (16, 16, 128)
PAGE_SIZE = 16
# 64 * (BF16 compact + BF16 repeated KV) = 1.25 MiB. Reserve extra
# headroom for the native op output, LSE, CUDA temporaries and allocator.
WORKSPACE_BYTES = 4 * 1024 ** 2
OP_NAME = "aten::_scaled_dot_product_flash_attention"
OP_SCHEMA = (
    OP_NAME + "(Tensor query, Tensor key, Tensor value, float dropout_p=0., "
    "bool is_causal=False, bool return_debug_mask=False, *, float? scale=None) -> "
    "(Tensor output, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, "
    "SymInt max_q, SymInt max_k, Tensor philox_seed, Tensor philox_offset, "
    "Tensor debug_attn_mask)"
)

@dataclass(frozen=True)
class NativeFlashSDPAProfile:
    """Exact numeric admission; not a model or GPU qualification claim."""

    decode_provider: str
    geometry: tuple
    max_visible_length: int
    max_request_length: int
    workspace_bytes: int
    operand_layout: str
    page_size: int = PAGE_SIZE
    architecture: str = LEGACY_SM
    dtype: str = "bf16"
    kv_layout: str = "contiguous_hnd"
    prefill_provider: str = PREFILL
    prefill_workloads: tuple = ("full_prefill", "chunked_prefill")
    failure_fallback: bool = False

    def as_dict(self):
        return asdict(self)

    def phase_provider(self, workload):
        if workload == "decode":
            return self.decode_provider
        if workload in self.prefill_workloads:
            return self.prefill_provider
        return None

    def pool_strides(self):
        _, heads, dim = self.geometry
        return (heads * self.page_size * dim, self.page_size * dim, dim, 1)


# The 2K CLI may reserve one token more than the length of the visible prefix.
# Workspace entries are admission estimates (not measured memory).
NATIVE_FLASH_CAPABILITY_PROFILES = MappingProxyType({
    spec.decode_provider: spec for spec in (
        NativeFlashSDPAProfile(NATIVE_FLASH_SDPA_DECODE, GEOMETRY, MAX_SEQUENCE,
                               MAX_SEQUENCE, WORKSPACE_BYTES, "repeat_kv"),
        NativeFlashSDPAProfile(NATIVE_FLASH_SDPA_DECODE_2K, GEOMETRY, 2050, 2051,
                               64 * 1024 ** 2, "repeat_kv"),
        NativeFlashSDPAProfile(NATIVE_FLASH_SDPA_MHA_DECODE, MHA_GEOMETRY, MAX_SEQUENCE,
                               MAX_SEQUENCE, WORKSPACE_BYTES, "compact_mha_kv"),
    )
})


def _reject_unless(ok, reason):
    if not ok:
        raise KVUnsupportedError("{}: {}".format(NATIVE_FLASH_SDPA_DECODE, reason))

@lru_cache(maxsize=2)
def native_flash_op(*, pinned=True):
    """The exact experimental op is not a stable PyTorch public ABI."""
    _reject_unless(
        not pinned or (torch.__version__ == "2.4.1+cu121" and torch.version.cuda == "12.1"),
        "requires the pinned PyTorch 2.4.1+cu121 native Flash SDPA ABI",
    )
    try:
        op = torch.ops.aten._scaled_dot_product_flash_attention.default
        available = torch._C._dispatch_has_kernel_for_dispatch_key(OP_NAME, "CUDA")
        schema = str(op._schema)
    except (AttributeError, RuntimeError) as error:
        raise KVUnsupportedError("native CUDA Flash SDPA op is unavailable") from error
    _reject_unless(available and schema == OP_SCHEMA, "missing CUDA Flash SDPA op/schema")
    return op

def _check_device(device, target, check):
    check(device.type == "cuda" and target.matches(torch.cuda.get_device_capability(device)),
          "requires CUDA " + target.sm.upper())


def _resolve_op(target):
    # Historical profiles require the frozen build. An explicit experimental
    # B1 instance still requires the exact ATen schema and CUDA dispatch key.
    return native_flash_op() if target is None else native_flash_op(pinned=False)


def validate_native_flash_profile(policy, prefill_backend, device, geometry, allow_reference,
                                  *, expected_geometry=GEOMETRY, check=_reject_unless, target=None, _research_backend=None):
    """Shared static CLI/runtime preflight before either allocates model/KV memory."""
    profile = NATIVE_FLASH_CAPABILITY_PROFILES.get(policy.attention_backend)
    check(profile is not None and profile.geometry == expected_geometry,
          "native profile/provider does not match requested geometry")
    check(
        policy.storage == KVStoragePolicy.GPU and policy.accuracy == KVAccuracy.EXACT
        and policy.selection == KVSelectionPolicy.DENSE and policy.reuse == KVReusePolicy.REQUEST_ONLY
        and policy.dtype == KVDataType(profile.dtype) and not policy.experimental_dense_decode,
        "requires non-tiered dense exact request-only BF16 KV",
    )
    check(prefill_backend == profile.prefill_provider and not allow_reference,
                   "requires explicit gather_sdpa_prefill and no reference permission")
    check(tuple(geometry) == profile.geometry and policy.page_size == profile.page_size,
                   "requires page16 and {}/{}/{} {} geometry".format(
                       *expected_geometry,
                       "MHA" if expected_geometry[0] == expected_geometry[1] else "GQA",
                   ))
    device = torch.device(device)
    if _research_backend is not None:
        scope = _research_backend._research_scope
        plan = scope.checked(_research_backend)
        check(type(_research_backend) is NATIVE_FLASH_SDPA_PROFILES[profile.decode_provider]
              and target is None, "research leaf does not match the exact Native profile")
        plan.check_device(device)
        return native_flash_op()  # frozen build + dense CUDA kernel and schema
    if target is not None:
        check(type(target) is AttentionTarget and profile.decode_provider in
              (NATIVE_FLASH_SDPA_DECODE, NATIVE_FLASH_SDPA_MHA_DECODE),
              "experimental target only valid for short Native B1")
    _check_device(device, target or AttentionTarget(profile.architecture), check)
    return _resolve_op(target)

def validate_request_length(length, *, check=_reject_unless):
    check(type(length) is int and 1 <= length <= MAX_SEQUENCE,
          "request max_length must be an integer in [1, 64]")

def _integers(tensor, check):
    check(tensor.ndim == 1 and tensor.dtype in (torch.int32, torch.int64),
                   "expected integer decode metadata vector")
    return tuple(tensor.tolist())

class NativeFlashSDPADecodeBackend(PagedAttentionBackend):
    name = NATIVE_FLASH_SDPA_DECODE
    workload_kinds = ("decode",)
    admission_profile = NATIVE_FLASH_CAPABILITY_PROFILES[name]
    geometry = admission_profile.geometry
    max_visible_length = admission_profile.max_visible_length
    max_request_length = admission_profile.max_request_length
    workspace_bytes = admission_profile.workspace_bytes
    operand_layout = admission_profile.operand_layout

    def __init__(self, *, experimental_target=None):
        super().__init__()
        if experimental_target is not None:
            if (type(self) not in (NativeFlashSDPADecodeBackend, NativeFlashSDPAMHADecodeBackend)
                    or type(experimental_target) is not AttentionTarget):
                raise KVUnsupportedError("target override only supported for short Native B1")
            self.admission_profile = replace(self.admission_profile, architecture=experimental_target.sm)
        self._experimental_target = experimental_target

    _research_scope = None

    def _bound_target(self):
        if self._research_scope is not None:
            return self._research_scope.checked(self).target
        target = self._experimental_target or _LEGACY_TARGET
        self._check(self.admission_profile.architecture == target.sm, "Native target drift")
        return target

    def _check_execution_device(self, device):
        target = self._bound_target()
        if self._research_scope is not None:
            return self._research_scope.plan.check_device(device)
        self._check(target.matches(torch.cuda.get_device_capability(device)),
                    "requires CUDA " + target.sm.upper())

    def _check(self, ok, reason):
        if not ok:
            raise KVUnsupportedError("{}: {}".format(self.name, reason))

    def _metadata_integers(self, tensor):
        return _integers(tensor, self._check)

    @property
    def admission(self):
        return self

    def capability(self):
        return PagedAttentionCapability(
            provider_name=self.name, provider_version="1", provider_abi=1,
            architectures=(self.admission_profile.architecture,),
            dtypes=(self.admission_profile.dtype,), page_sizes=(self.admission_profile.page_size,),
            head_dims=(self.geometry[-1],),
            supports_mha=self.geometry[0] == self.geometry[1],
            supports_gqa=self.geometry[0] > self.geometry[1],
            supports_mqa=False, supports_decode=True, supports_prefill=False,
            supports_ragged_batch=False, supports_partial_tail=True,
            supports_cuda_graph=False, numerical_contract_version=1,
            requires_full_kv_workspace=True, requires_full_score_matrix=False,
            qualification_status="experimental",
        )

    def validate_profile(self, policy, prefill, device, geometry, allow_reference=False):
        self._check(policy.attention_backend == self.name, "native profile/provider does not match policy")
        self._bound_target()
        return validate_native_flash_profile(
            policy, prefill, device, geometry, allow_reference,
            expected_geometry=self.geometry, check=self._check, target=self._experimental_target,
            _research_backend=self if self._research_scope is not None else None,
        )

    def validate_runtime(self, runtime, allow_reference):
        self.validate_profile(
            runtime.policy, runtime.dispatcher.prefill_provider_name, runtime.device,
            (runtime.num_query_heads, runtime.num_kv_heads, runtime.head_dim), allow_reference,
        )
        self._check(runtime.dtype == torch.bfloat16
                       and runtime.softmax_scale == 1.0 / math.sqrt(self.geometry[-1]),
                       "requires BF16 tensors and canonical softmax scale")

    def validate_request_length(self, length):
        self._check(
            type(length) is int and 1 <= length <= self.max_request_length,
            "request max_length must be an integer in [1, {}]".format(self.max_request_length),
        )

    def admit_append(self, requests, query_lengths):
        self._check(len(requests) == len(query_lengths) == 1, "ragged append is unsupported")
        state, tokens = requests[0], query_lengths[0]
        pending = state.pending_append
        start = state.sequence_length if pending is None else pending.start
        self._check(pending is None or pending.token_count == tokens,
                       "append token count changed within the transaction")
        self._check(0 < tokens and start + tokens <= self.max_visible_length,
                       "append exceeds the bounded {}-token context".format(self.max_visible_length))

    def admit_stream(self, device):
        if self._research_scope is not None:
            self._research_scope.checked(self).check_device(device)
        self._check(device.type == "cuda", "requires CUDA " + self._bound_target().sm.upper())
        with torch.cuda.device(device):
            self._check(not torch.cuda.is_current_stream_capturing(),
                           "CUDA Graph capture is unsupported")

    def _visible_lengths(self, batch):
        self._check(batch.batch_size == 1, "ragged attention is unsupported")
        lengths = batch.host_sequence_lengths
        self._check(type(lengths) is tuple and len(lengths) == 1
                       and type(lengths[0]) is int and 1 <= lengths[0] <= self.max_visible_length,
                       "attention exceeds the bounded {}-token context".format(self.max_visible_length))
        return lengths

    def validate_profile_request(self, request, architecture=None):
        """Provider admission after frozen host ABI validation (no tensor reads)."""
        profile = self.admission_profile
        self._check(type(request) is PagedAttentionInput, "requires host-selected paged ABI")
        if architecture is not None:
            self._check(architecture == profile.architecture,
                        "requires CUDA {}".format(profile.architecture.upper()))
        geom = (request.num_query_heads, request.num_kv_heads, request.head_dim)
        self._check(
            all(type(x) is int for x in (*geom, request.page_size))
            and geom == profile.geometry and request.page_size == profile.page_size,
            "paged ABI geometry does not match native profile",
        )
        self._check(request.query.dtype == torch.bfloat16 and request.kv_dtype == profile.dtype
                    and request.output_dtype == profile.dtype
                    and request.softmax_scale == 1.0 / math.sqrt(profile.geometry[-1]),
                    "requires canonical scale and BF16 query/output/KV")
        lengths = self._visible_lengths(request.batch_view)
        batch = request.batch_view
        selected = request.selected_pages
        count = (lengths[0] + profile.page_size - 1) // profile.page_size
        page_vectors = (
            (selected.flat_page_ids, batch.flat_block_table, (count,)),
            (selected.block_table_indptr, batch.block_table_indptr, (2,)),
            (selected.logical_block_ids, batch.flat_logical_block_ids, (count,)),
            (selected.page_valid_tokens, batch.flat_page_valid_tokens, (count,)),
        )
        self._check(
            selected.exact is True and selected.selection_name == "dense"
            and all(a.shape == b.shape == shape and a.dtype in (torch.int32, torch.int64)
                    and b.dtype in (torch.int32, torch.int64)
                    and a.device == b.device == request.query.device
                    and (a is b or torch.equal(a, b)) for a, b, shape in page_vectors),
            "requires exact dense selected pages matching batch metadata",
        )
        self._check(
            request.key_pool_view.shape[0] > 0
            and all(t.layout == torch.strided and t.stride() == profile.pool_strides()
                    for t in (request.key_pool_view, request.value_pool_view)),
            "both KV pools must use contiguous HND strides",
        )

    def admit_attention(self, batch, query, device, causal, return_logsumexp, workload,
                        page_count):
        lengths = self._visible_lengths(batch)
        self._check(self.admission_profile.phase_provider(workload) is not None,
                       "short suffix is unsupported by the configured prefill provider")
        if workload == "decode":
            self._check(causal is True and not return_logsumexp
                           and batch.host_query_lengths == (1,)
                           and query.device == device and query.dtype == torch.bfloat16
                           and query.shape == (1, self.geometry[0], self.geometry[2]),
                           "requires one BF16 causal query and no LSE")
            seq = lengths[0]
            pages = (seq + PAGE_SIZE - 1) // PAGE_SIZE
            valid = (PAGE_SIZE,) * (pages - 1) + (seq - PAGE_SIZE * (pages - 1),)
            ids = self._metadata_integers(batch.flat_block_table)
            self._check(
                self._metadata_integers(batch.query_positions) == (seq - 1,)
                and self._metadata_integers(batch.query_lengths) == (1,)
                and self._metadata_integers(batch.sequence_lengths) == lengths
                and self._metadata_integers(batch.query_indptr) == (0, 1)
                and self._metadata_integers(batch.block_table_indptr) == (0, pages)
                and self._metadata_integers(batch.flat_logical_block_ids) == tuple(range(pages))
                and self._metadata_integers(batch.flat_page_valid_tokens) == valid
                and self._metadata_integers(batch.tail_valid_tokens) == (valid[-1],)
                and len(ids) == len(set(ids)) == pages and all(0 <= i < page_count for i in ids),
                "invalid terminal decode position or exact visible page metadata",
            )

    def estimate_workspace(self, request):
        return PagedWorkspaceEstimate(self.workspace_bytes, self.name, True, True, False)

    def decode(self, request):
        self._check(type(request) is PagedAttentionInput, "requires host-selected paged ABI")
        request.validate()
        # Direct backend calls have the same ABI/profile guard as dispatcher calls.
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self.admit_attention(request.batch_view, request.query, request.query.device,
                             request.causal, request.return_logsumexp, "decode",
                             request.key_pool_view.shape[0])
        self._check_execution_device(request.query.device)
        op = _resolve_op(self._experimental_target)
        rows = dense_ranges(request, expected_geometry=self.geometry,
                            page_size=self.admission_profile.page_size,max_batch=1,max_query=1,
                            max_visible=self.max_visible_length)
        self._check(len(rows) == 1 and rows[0][:2] == (0, 1), "requires one Decode row")
        physical = self._metadata_integers(request.flat_block_table)
        valid = self._metadata_integers(request.page_valid_tokens)
        self._check(len(set(physical)) == len(physical)
                       and self._metadata_integers(request.tail_valid_tokens) == (valid[-1],),
                       "duplicate physical page or invalid partial tail")
        seq = rows[0][-1]
        query = request.query.reshape(1, self.geometry[0], 1, self.geometry[2]).contiguous()
        query, key, value = self._prepare_operands(
            query, request.key_pool_view, request.value_pool_view, physical, valid, seq,
        )
        # The complete dense prefix ends at the query position. No mask is needed.
        # Invoke only the CUDA Flash op; never switch process-wide SDPA backend flags.
        output, *_ = op(query, key, value, dropout_p=0.0, is_causal=False,
                        return_debug_mask=False, scale=request.softmax_scale)
        self._check(output.shape == query.shape and output.dtype == query.dtype
                       and output.device == query.device and output.stride(-1) == 1,
                       "native CUDA Flash SDPA returned unexpected output")
        return PagedAttentionOutput(
            self._restore_query_layout(output).transpose(1, 2).reshape_as(request.query).contiguous(),
            None,
            {"provider": self.name, "phase": "decode", "native_op": OP_NAME,
             "workspace_bytes": self.workspace_bytes, "full_kv_workspace": True,
             "full_score_matrix": False, "requestwise_calls": 1,
             "native_operand_layout": self.operand_layout},
        )


    def _prepare_operands(self, query, key_pool, value_pool, physical, valid, seq):
        query_heads, kv_heads, dim = self.geometry

        def grouped(pool):
            compact = torch.cat([pool[p, :, :n, :] for p, n in zip(physical, valid)], dim=1)
            if query_heads == kv_heads:
                return compact.unsqueeze(0)  # Equal-head MHA, no GQA repeat.
            return compact[:, None].expand(kv_heads, query_heads // kv_heads,
                                           seq, dim).reshape(1, query_heads, seq, dim)
        return query, grouped(key_pool), grouped(value_pool)

    @staticmethod
    def _restore_query_layout(output):
        return output


class NativeFlashSDPA2KDecodeBackend(NativeFlashSDPADecodeBackend):
    """Same operator/layout; explicit, bounded 2048+2 visible-prefix profile."""

    name = NATIVE_FLASH_SDPA_DECODE_2K
    admission_profile = NATIVE_FLASH_CAPABILITY_PROFILES[name]
    max_visible_length = admission_profile.max_visible_length
    max_request_length = admission_profile.max_request_length
    workspace_bytes = admission_profile.workspace_bytes


class NativeFlashSDPAMHADecodeBackend(NativeFlashSDPADecodeBackend):
    """Opt-in short exact MHA profile; same native CUDA operator and guard."""

    name = NATIVE_FLASH_SDPA_MHA_DECODE
    admission_profile = NATIVE_FLASH_CAPABILITY_PROFILES[name]
    geometry = admission_profile.geometry
    operand_layout = admission_profile.operand_layout


NATIVE_FLASH_SDPA_PROFILES = {
    cls.name: cls for cls in (
        NativeFlashSDPADecodeBackend,
        NativeFlashSDPA2KDecodeBackend,
        NativeFlashSDPAMHADecodeBackend,
    )
}
