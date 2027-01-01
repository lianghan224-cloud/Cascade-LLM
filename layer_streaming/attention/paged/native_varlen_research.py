"""Explicit unqualified CUDA varlen Q1 route. Width is a dimension, not a kernel.

Caller owns KV pages, producer fences and completion. The provider never
interprets an ATen return as completion, retries a step or selects another op.
"""
import math
from dataclasses import dataclass, field, KW_ONLY, replace
from functools import partial
from types import MappingProxyType
import torch
from ...attention_target import AttentionTarget
from ...batch_schedule import BatchExecution
from ...kv.errors import KVUnsupportedError
from ...kv_policy import KVAccuracy, KVDataType, KVReusePolicy, KVSelectionPolicy, KVStoragePolicy
from .abi import PagedAttentionInput, PagedAttentionOutput
from .native_flash_sdpa import NativeFlashSDPAProfile, NativeFlashSDPADecodeBackend, PREFILL
from . import native_varlen_abi as abi
from .native_varlen_pack import (IDX64, SEQ32, pack_torch_operands, prepare_lookup_torch,
    validate_packing_shape, workspace_requirement, _check_buffers)
from .reference import GatherSDPAPrefillBackend, SDPA_OP, SDPA_TICK

NAME = "native_flash_sdpa_decode_varlen_research"
TICK = "native_packed_varlen"
LAYOUT = "repeat_kv_packed_varlen"
SDPA = "native_practical_sdpa"
SDPA_LAYOUT = "per_request_dense_gqa"


@dataclass(frozen=True)
class _DecodeProfile:
    layout: str
    requestwise: bool
    compact_output: bool


# Trusted in-tree registrations only. A new registration does not inherit
# another provider's qualification or make it part of the default registry.
DECODE_PROFILES = MappingProxyType({
    NAME: _DecodeProfile(LAYOUT, requestwise=False, compact_output=False),
    SDPA: _DecodeProfile(SDPA_LAYOUT, requestwise=True, compact_output=True),
})


def _validate_shared_shape(n, context, geometry, page_size):
    # Host ABI uses int32 positions, lengths and block-table indptr. The CUDA
    # writer uses grid.y for KV heads and a single thread group per head.
    if (type(n) is not int or not 1 <= n < SEQ32
            or type(context) is not int or not 2 <= context <= SEQ32
            or type(page_size) is not int or not 1 <= page_size <= SEQ32
            or n * ((context + page_size - 1) // page_size) > SEQ32
            or type(geometry) is not tuple or len(geometry) != 3
            or any(type(x) is not int or not 1 <= x <= SEQ32 for x in geometry)):
        raise ValueError("invalid Native dimensions or paged metadata index overflow")
    heads, kv_heads, dim = geometry
    if heads % kv_heads or kv_heads > 65535 or dim > 256:
        raise ValueError("unsupported Native head grouping or KV writer geometry")


@dataclass(frozen=True)
class NativeVarlenResearchPlan:
    target: AttentionTarget
    _: KW_ONLY
    device_index: int
    geometry: tuple
    page_size: int
    max_batch_requests: int
    max_visible_length: int
    workspace_bytes: int
    max_prefill_tokens: int | None = None
    # None retains the frozen singleton/full-Prefill service exactly. An integer
    # explicitly opts into a group/chunk ABI with a total query-token bound.
    max_prefill_batch_tokens: int | None = None
    provider: str = NAME
    attention_mode: str = "requestwise"
    nested_decode: bool = False
    lower_right_prefill: bool = False
    requestwise_suffix_flash: bool = False
    execution: BatchExecution = field(init=False)
    _profile: _DecodeProfile = field(init=False, repr=False)

    @property
    def layout(self):
        if self.attention_mode == "bucketed_sdpa":
            return "bucketed_dense_gqa"
        return self._profile.layout

    @property
    def prefill_workloads(self):
        return (("full_prefill","chunked_prefill","short_suffix") if self.max_prefill_batch_tokens is not None
                else ("full_prefill",))

    def __post_init__(self):
        if (type(self) is not NativeVarlenResearchPlan or type(self.target) is not AttentionTarget
                or type(self.device_index) is not int or self.device_index < 0
                or type(self.workspace_bytes) is not int or not 0 < self.workspace_bytes <= IDX64):
            raise ValueError("missing exact CUDA target and bounded workspace")
        if type(self.provider) is not str or self.provider not in DECODE_PROFILES:
            raise ValueError("unsupported Native attention profile")
        if (type(self.attention_mode) is not str or self.attention_mode not in ("requestwise", "bucketed_sdpa")
                or (self.attention_mode == "bucketed_sdpa" and self.provider != SDPA)):
            raise ValueError("bucketed_sdpa requires the explicit Native practical SDPA profile")
        if type(self.nested_decode) is not bool or (self.nested_decode and self.attention_mode != "bucketed_sdpa"):
            raise ValueError("nested Decode requires the explicit bucketed SDPA profile")
        profile = DECODE_PROFILES[self.provider]
        object.__setattr__(self, "_profile", profile)
        n,s = self.max_batch_requests,self.max_visible_length
        _validate_shared_shape(n, s, self.geometry, self.page_size)
        if type(self.lower_right_prefill) is not bool or (self.lower_right_prefill and (
                self.attention_mode != "bucketed_sdpa" or self.geometry[-1] % 8
                or self.max_prefill_batch_tokens is None)):
            raise ValueError("lower-right Prefill requires chunked bucketed SDPA and aligned Flash heads")
        if type(self.requestwise_suffix_flash) is not bool or (self.requestwise_suffix_flash and (
                self.provider != SDPA or self.attention_mode != "requestwise" or self.target.sm != "sm89"
                or self.geometry[-1] % 8 or self.geometry[0] > 65535 or self.max_prefill_batch_tokens is None)):
            raise ValueError("requestwise suffix Flash requires chunked practical SDPA and aligned sm89 heads")
        if self.max_prefill_tokens is not None and (
                type(self.max_prefill_tokens) is not int or not 1 <= self.max_prefill_tokens <= s):
            raise ValueError("full-prefill bound must fit visible context")
        if self.max_prefill_batch_tokens is not None and (
                type(self.max_prefill_batch_tokens) is not int or
                not max(self.max_prefill_tokens or s,n)<=self.max_prefill_batch_tokens<=n*(self.max_prefill_tokens or s)):
            raise ValueError("invalid aggregate ragged Prefill token budget")
        full = self.max_prefill_tokens or s
        ragged = self.max_prefill_batch_tokens is not None
        total = self.max_prefill_batch_tokens if ragged else full
        if total > SEQ32:
            raise ValueError("Prefill query indptr overflows int32")
        gather = GatherSDPAPrefillBackend()
        bucketed = self.attention_mode == "bucketed_sdpa"
        if bucketed:
            from .bucketed_kv import bucketed_workspace
            if self.geometry[-1] % 8 or self.geometry[0] > 65535:
                raise ValueError("bucketed CUDA SDPA requires aligned heads and bounded grid")
            decode = bucketed_workspace(n, s, 1, n, *self.geometry, 2, self.page_size,
                                        nested_decode=self.nested_decode)
            if decode > self.workspace_bytes:
                raise ValueError("worst admitted bucketed SDPA Decode exceeds workspace budget")
        elif profile.requestwise:
            # No cu_seqlens or packed KV tensor across requests on this route.
            decode = gather.estimate_ragged_prefill_bound(n, s, 1, n, *self.geometry, 2)
            if decode > self.workspace_bytes:
                raise ValueError("worst admitted SDPA Decode exceeds workspace budget")
        else:
            validate_packing_shape(n, s, self.geometry, self.page_size)
            decode = workspace_requirement((s,), self.geometry, self.page_size, replicas=n)
            if n*s > SEQ32 or n*s*self.geometry[0]*self.geometry[2] > SEQ32 or decode > self.workspace_bytes:
                raise ValueError("worst admitted varlen tick exceeds index or workspace budget")
        # A singleton full prompt cannot have a cached prefix. A chunk can
        # attend to the entire context even when its own query is very short.
        owners = n if ragged else 1
        if bucketed:
            prefill = bucketed_workspace(owners, s if ragged else full, full, total,
                                         *self.geometry, 2, self.page_size)
        else:
            prefill = gather.estimate_ragged_prefill_bound(
                owners, s if ragged else full, full, total, *self.geometry, 2)
        object.__setattr__(self, "execution", BatchExecution(
            compact_output=profile.compact_output, requestwise_decode=profile.requestwise and not bucketed,
            attention_mode=self.attention_mode, nested_decode=self.nested_decode,
            lower_right_prefill=self.lower_right_prefill,
            requestwise_suffix_flash=self.requestwise_suffix_flash,
            max_prefill_requests=owners, max_decode_requests=n,
            prefill_required_bytes=prefill, decode_required_bytes=decode,
            decode_reserved_bytes=self.workspace_bytes))

    def check_ordinal(self, device):
        device=torch.device(device)
        if device.type!="cuda" or device.index!=self.device_index:
            raise KVUnsupportedError("wrong CUDA ordinal for Native varlen research")
        return device

    def check_device(self, device):
        if not self.target.matches(torch.cuda.get_device_capability(self.check_ordinal(device))):
            raise KVUnsupportedError("wrong concrete GPU architecture for Native varlen research")

    def registry(self):
        from .dispatcher import PagedAttentionRegistry
        from ...kv.kernel_backend import TorchPagedKVKernelBackend
        from ...providers.base import PagedProviderBundle
        from ...kv.cuda_writer import NativeCUDAKVWriter, writer_identity
        r=PagedAttentionRegistry()
        pre=GatherSDPAPrefillBackend()
        if self.max_prefill_batch_tokens is not None:
            # Only this private registry gets the suffix ABI after exact
            # prefix, absolute positions and frozen workspace validation.
            pre.workload_kinds=self.prefill_workloads
        kv=NativeCUDAKVWriter(self.device_index, self.target.sm)
        for cap in (pre.capability(),kv.capability()):
            if (self.target.sm not in cap.architectures or self.page_size not in cap.page_sizes
                    or "bf16" not in cap.dtypes or (cap.head_dims and self.geometry[-1] not in cap.head_dims)):
                raise ValueError("Prefill or KV writer cannot serve research plan")
        node=NativeVarlenResearchBackend(self,pre)
        r.register(PagedProviderBundle(PREFILL,pre,TorchPagedKVKernelBackend()))
        r.register(PagedProviderBundle(self.provider,node,kv))
        r._native_batch_research_identity=(r,self,r.get(self.provider),r.get(PREFILL),
            (kv,kv._modules,writer_identity(self.target.sm)))
        return r

    def verify_registry(self, registry, decode, prefill):
        stamp=getattr(registry,"_native_batch_research_identity",())
        if (DECODE_PROFILES.get(self.provider) is not self._profile
                or decode!=self.provider or prefill!=PREFILL or len(stamp)!=5
                or stamp[0] is not registry or stamp[1] is not self
                or stamp[2] is not registry.get(self.provider) or stamp[3] is not registry.get(PREFILL)):
            raise ValueError("varlen research registry/plan changed")
        from ...kv.cuda_writer import verify_writer
        verify_writer(stamp[2].kv_kernel_backend,stamp[4],self.device_index,self.target.sm)
        if (type(stamp[3].attention_backend) is not GatherSDPAPrefillBackend or
                (self.max_prefill_batch_tokens is not None and stamp[3].attention_backend.workload_kinds!=self.prefill_workloads)):
            raise ValueError("bound Gather Prefill phase contract drifted")
        node=stamp[2].attention_backend
        if (type(node) is not NativeVarlenResearchBackend or type(node._research_scope) is not _Scope
                or node._research_scope.checked(node) is not self):
            raise ValueError("varlen research provider changed")

    def resolve_service(self, registry):
        from ...batch_service_plan import resolve_phased_batch_service
        return resolve_phased_batch_service(registry,decode=self.provider,prefill=PREFILL,research_plan=self)


@dataclass(frozen=True)
class _Scope:
    owner: object
    plan: NativeVarlenResearchPlan
    profile: NativeFlashSDPAProfile
    execution: BatchExecution

    def checked(self,node):
        if (node is not self.owner or type(node) is not NativeVarlenResearchBackend
                or node._research_scope is not self or node.plan is not self.plan
                or node.admission_profile is not self.profile or node.name!=self.plan.provider or node.geometry!=self.plan.geometry
                or node._experimental_target is not None or node.workspace_bytes!=self.plan.workspace_bytes
                or node.max_visible_length!=self.plan.max_visible_length or node.max_request_length!=self.plan.max_visible_length
                or DECODE_PROFILES.get(self.plan.provider) is not self.plan._profile
                or self.execution is not self.plan.execution
                or self.execution.attention_mode != self.plan.attention_mode
                or self.execution.nested_decode is not self.plan.nested_decode
                or self.execution.lower_right_prefill is not self.plan.lower_right_prefill
                or self.execution.requestwise_suffix_flash is not self.plan.requestwise_suffix_flash
                or self.execution.requestwise_decode != (self.plan._profile.requestwise
                                                        and self.plan.attention_mode == "requestwise")
                or node.operand_layout!=self.plan.layout
                or self.profile.operand_layout != self.plan.layout
                or node.prefill_workspace_bytes!=self.execution.prefill_required_bytes
                or node.max_full_prefill!=(self.plan.max_prefill_tokens or self.plan.max_visible_length)
                or node.decode_widths!=range(1,self.plan.max_batch_requests+1)):
            raise KVUnsupportedError("Native varlen instance no longer matches sealed research plan")
        return self.plan

class NativeVarlenResearchBackend(NativeFlashSDPADecodeBackend):
    name=NAME
    requires_model_schedule_binding=True
    prepare_route_before_dispatch=True

    def __init__(self,plan,prefill):
        if type(plan) is not NativeVarlenResearchPlan or type(prefill) is not GatherSDPAPrefillBackend:
            raise ValueError("requires explicit NativeVarlenResearchPlan and exact Gather Prefill")
        self.plan=plan
        self.name=plan.provider
        self._experimental_target=None
        self.geometry=plan.geometry
        self.max_request_length=self.max_visible_length=plan.max_visible_length
        self.workspace_bytes=plan.workspace_bytes
        self.max_full_prefill=plan.max_prefill_tokens or self.max_visible_length
        self.decode_widths=range(1,plan.max_batch_requests+1)
        self.operand_layout=plan.layout
        self.admission_profile=NativeFlashSDPAProfile(self.name,self.geometry,self.max_visible_length,
            self.max_request_length,self.workspace_bytes,plan.layout,page_size=plan.page_size,
            architecture=plan.target.sm,prefill_workloads=plan.prefill_workloads)
        self.prefill_workspace_bytes=plan.execution.prefill_required_bytes
        self._research_scope=_Scope(self,plan,self.admission_profile,plan.execution)

    def _bound_target(self):
        if type(self._research_scope) is not _Scope:
            raise KVUnsupportedError("explicit sealed varlen research plan required")
        return self._research_scope.checked(self).target

    def capability(self):
        self._bound_target()
        h,k,_=self.geometry
        return replace(super().capability(),supports_ragged_batch=True,supports_mqa=k==1 and h>1)

    def validate_profile(self,policy,prefill,device,geometry,allow_reference=False):
        self._bound_target()
        self._check(policy.attention_backend==self.name and prefill==PREFILL and not allow_reference
                    and policy.storage==KVStoragePolicy.GPU and policy.accuracy==KVAccuracy.EXACT
                    and policy.selection==KVSelectionPolicy.DENSE and policy.reuse==KVReusePolicy.REQUEST_ONLY
                    and policy.dtype==KVDataType("bf16") and not policy.experimental_dense_decode
                    and policy.page_size==self.plan.page_size and tuple(geometry)==self.geometry,
                    "requires bound exact dense GPU BF16 policy, geometry and configured Gather Prefill")
        self.plan.check_device(device)
        if self.plan._profile.requestwise:
            if self.plan.lower_right_prefill or self.plan.requestwise_suffix_flash:
                from .bucketed_sdpa import check_lower_right_flash
                check_lower_right_flash()
            if self.plan.nested_decode:
                from .native_flash_sdpa import native_flash_op
                self._check(callable(getattr(getattr(torch, "nested", None), "as_nested_tensor", None)),
                            "nested SDPA constructor unavailable")
                native_flash_op()  # Check pinned Flash ABI without submitting work.
            return torch.nn.functional.scaled_dot_product_attention
        return abi.native_varlen_flash_op()

    def verify_runtime_writer(self, runtime):
        self.plan.verify_registry(runtime.registry, self.name, runtime.dispatcher.prefill_provider_name)
        if (runtime.dispatcher.bundle is not runtime.registry.get(self.name)
                or runtime.attention_backend is not self):
            raise ValueError("Native KV writer bundle changed")

    def validate_runtime(self, runtime, allow_reference):
        self.verify_runtime_writer(runtime)
        super().validate_runtime(runtime, allow_reference)

    def admit_append(self,requests,query_lengths):
        self._bound_target()
        n=len(requests)
        self._check(n in self.decode_widths and len(query_lengths)==n and len({s.request_id for s in requests})==n,
                    "invalid width or duplicate request")
        ragged=self.plan.max_prefill_batch_tokens is not None
        if ragged:
            self._check(all(type(q) is int and 1<=q<=self.max_full_prefill for q in query_lengths)
                        and (sum(query_lengths)<=self.plan.max_prefill_batch_tokens or all(q==1 for q in query_lengths)),
                        "unsupported append group/aggregate tokens")
        for state,q in zip(requests,query_lengths):
            pending=state.pending_append
            start=state.sequence_length if pending is None else pending.start
            self._check(type(q) is int and q>=1 and type(start) is int and start>=0
                        and (pending is None or pending.token_count==q) and start+q<=self.max_visible_length
                        and (ragged or (n==1 and start==0 and q<=self.max_full_prefill) or (start>=1 and q==1)),
                        ("ragged Prefill/Decode append exceeds owner, token, context or transaction bounds" if ragged
                         else "only one full Prefill or cached terminal Q1 rows allowed"))

    def admit_attention(self,batch,query,device,causal,return_logsumexp,workload,page_count):
        self._bound_target()
        n=batch.batch_size
        q,s=batch.host_query_lengths,batch.host_sequence_lengths
        ragged=self.plan.max_prefill_batch_tokens is not None
        self._check(type(n) is int and n in self.decode_widths
                    and type(q) is tuple and type(s) is tuple and len(q)==len(s)==n
                    and all(type(x) is int and x>0 for x in (*q,*s)) and all(x<=self.max_visible_length for x in s)
                    and ((not ragged and workload=="full_prefill" and n==1 and q==s and q[0]<=self.max_full_prefill)
                         or (ragged and workload in self.plan.prefill_workloads and all(x<=y for x,y in zip(q,s))
                             and max(q)<=self.max_full_prefill and sum(q)<=self.plan.max_prefill_batch_tokens
                             and ((workload=="full_prefill" and q==s)
                                  or (workload=="chunked_prefill" and q!=s and max(q)>4)
                                  or (workload=="short_suffix" and q!=s and max(q)<=4)))
                         or (workload=="decode" and q==(1,)*n and all(x>=2 for x in s)))
                    and query.shape==(sum(q),self.geometry[0],self.geometry[2])
                    and query.dtype==torch.bfloat16 and query.device==device
                    and causal is True and return_logsumexp is False and page_count>0,
                    "unsupported workload, dtype, width, sequence, or query")

    def validate_profile_request(self,request,architecture=None,*,scheduled_workload=None):
        target=self._bound_target()
        self._check(type(request) is PagedAttentionInput and architecture in (None,target.sm),
                    "wrong host ABI or SM")
        self.plan.check_ordinal(request.query.device)
        shape=(request.num_query_heads,request.num_kv_heads,request.head_dim,request.page_size)
        self._check(all(type(x) is int for x in shape) and shape==(*self.geometry,self.plan.page_size)
                    and request.batch_view.page_size==self.plan.page_size and request.kv_dtype==request.output_dtype=="bf16"
                    and type(request.softmax_scale) is float and request.softmax_scale==1/math.sqrt(self.geometry[-1])
                    and request.selected_pages.exact is True and request.selected_pages.selection_name=="dense"
                    and request.key_pool_view.shape==request.value_pool_view.shape
                    and all(t.dtype==torch.bfloat16 and t.device==request.query.device and t.layout==torch.strided
                            and t.stride()==self.admission_profile.pool_strides()
                            for t in (request.key_pool_view,request.value_pool_view)),
                    "wrong geometry, layout, precision, scale or selection")
        _check_buffers(request.key_pool_view,request.value_pool_view,lambda t:t.data_ptr())
        batch=request.batch_view
        full=batch.batch_size==1 and batch.host_query_lengths==batch.host_sequence_lengths
        self.admit_attention(batch,request.query,request.query.device,request.causal,request.return_logsumexp,
                             scheduled_workload if scheduled_workload is not None else ("full_prefill" if full else "decode"),
                             request.key_pool_view.shape[0])

    def decode_route(self,request):
        if self.plan.attention_mode == "bucketed_sdpa":
            from .bucketed_sdpa import BUCKETED_TICK
            return BUCKETED_TICK, SDPA_OP
        if self.plan.execution.requestwise_decode:
            return SDPA_TICK, SDPA_OP
        return TICK,abi.VARLEN_OP

    def prepare_decode(self,request):
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self.admit_attention(request.batch_view,request.query,request.query.device,
                             request.causal,request.return_logsumexp,"decode",request.key_pool_view.shape[0])
        if self.plan._profile.requestwise:
            gather = GatherSDPAPrefillBackend()
            execute = gather.prepare_budgeted_dense(request, self.workspace_bytes, phase="decode",
                                                     execution=self.plan.execution)
            return partial(self._run_sdpa, execute)
        op=abi.native_varlen_flash_op()
        lookup=prepare_lookup_torch(request,expected_device=request.query.device,host_abi_type=PagedAttentionInput,
                                    rows=request.batch_view.batch_size,max_visible=self.max_visible_length,
                                    geometry=self.geometry,page_size=self.plan.page_size,workspace_bytes=self.workspace_bytes)
        return partial(self._run,request,lookup,op)

    def _run_sdpa(self, execute):
        result = execute()
        metrics = dict(result.provider_metrics, provider=self.name,
                       actual_attention_provider=self.name, phase="decode",
                       native_operand_layout=self.operand_layout)
        return PagedAttentionOutput(result.output, None, metrics)

    def _run(self,request,lookup,op):
        (q,k,v,cuq,cuk,mq,mk),metrics=pack_torch_operands(request,lookup)
        # Each query is last in its row. Every packed KV entry is visible.
        out,*_=op(q,k,v,cuq,cuk,mq,mk,0.0,False,False,scale=request.softmax_scale)
        self._check(out.shape==q.shape and out.dtype==q.dtype and out.device==q.device and out.is_contiguous(),
                    "unexpected varlen result")
        self._check((q.shape[0], 1) == self.plan.execution.operator_shape("decode", request.batch_view.batch_size),
                    "packed Decode call differs from phase plan")
        return PagedAttentionOutput(out,None,dict(metrics,provider=self.name,actual_attention_provider=self.name,
            phase="decode",native_op=abi.VARLEN_OP,native_tick=TICK,attention_operator_calls=1,
            attention_batch_size=q.shape[0],native_operand_layout=LAYOUT,full_score_matrix=False,
            workspace_bytes=self.workspace_bytes,workspace_estimate_bytes=workspace_requirement(
                request.batch_view.host_sequence_lengths,self.geometry,self.plan.page_size)))

    def decode(self,request):
        self._check(type(request) is PagedAttentionInput,"exact host request required")
        request.validate()
        return self.prepare_decode(request)()
