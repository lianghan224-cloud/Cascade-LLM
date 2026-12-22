"""Explicit unqualified CUDA varlen Q1 route. Width is a dimension, not a kernel.

Caller owns KV pages, producer fences and completion. The provider never
interprets an ATen return as completion, retries a step or selects another op.
"""
import math
from dataclasses import dataclass, KW_ONLY, replace
from functools import partial
from typing import ClassVar
import torch
from ...attention_target import AttentionTarget
from ...kv.errors import KVUnsupportedError
from ...kv_policy import KVAccuracy, KVDataType, KVReusePolicy, KVSelectionPolicy, KVStoragePolicy
from .abi import PagedAttentionInput, PagedAttentionOutput
from .native_flash_sdpa import NativeFlashSDPAProfile, NativeFlashSDPADecodeBackend, PREFILL
from . import native_flash_sdpa_b2 as abi
from .native_flash_sdpa_b2_pack import (IDX64, SEQ32, pack_torch_operands, prepare_lookup_torch,
    validate_packing_shape, workspace_requirement, _check_buffers)
from .reference import GatherSDPAPrefillBackend
from .workspace import PagedWorkspaceShape

NAME = "native_flash_sdpa_decode_varlen_research"
TICK = "native_packed_varlen"
LAYOUT = "repeat_kv_packed_varlen"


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
    provider: ClassVar[str] = NAME

    @property
    def prefill_workloads(self):
        return (("full_prefill","chunked_prefill","short_suffix") if self.max_prefill_batch_tokens is not None
                else ("full_prefill",))

    def __post_init__(self):
        if (type(self) is not NativeVarlenResearchPlan or type(self.target) is not AttentionTarget
                or type(self.device_index) is not int or self.device_index < 0
                or type(self.workspace_bytes) is not int or not 0 < self.workspace_bytes <= IDX64):
            raise ValueError("missing exact CUDA target and bounded workspace")
        n,s = self.max_batch_requests,self.max_visible_length
        validate_packing_shape(n,s,self.geometry,self.page_size)
        if self.max_prefill_tokens is not None and (
                type(self.max_prefill_tokens) is not int or not 1 <= self.max_prefill_tokens <= s):
            raise ValueError("full-prefill bound must fit visible context")
        if self.max_prefill_batch_tokens is not None and (
                type(self.max_prefill_batch_tokens) is not int or
                not max(self.max_prefill_tokens or s,n)<=self.max_prefill_batch_tokens<=n*(self.max_prefill_tokens or s)):
            raise ValueError("invalid aggregate ragged Prefill token budget")
        if (n*s > SEQ32 or n*s*self.geometry[0]*self.geometry[2] > SEQ32
                or workspace_requirement((s,),self.geometry,self.page_size,replicas=n) > self.workspace_bytes):
            raise ValueError("worst admitted varlen tick exceeds index or workspace budget")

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
        from ...providers.generic_cuda.paged_attention import GenericCUDAPagedKVKernelBackend
        r=PagedAttentionRegistry()
        pre=GatherSDPAPrefillBackend()
        if self.max_prefill_batch_tokens is not None:
            # Only this private registry gets the suffix ABI after exact
            # prefix, absolute positions and frozen workspace validation.
            pre.workload_kinds=self.prefill_workloads
        kv=GenericCUDAPagedKVKernelBackend()
        for cap in (pre.capability(),kv.capability()):
            if (self.target.sm not in cap.architectures or self.page_size not in cap.page_sizes
                    or "bf16" not in cap.dtypes or (cap.head_dims and self.geometry[-1] not in cap.head_dims)):
                raise ValueError("Prefill or KV writer cannot serve research plan")
        node=NativeVarlenResearchBackend(self,pre)
        r.register(PagedProviderBundle(PREFILL,pre,TorchPagedKVKernelBackend()))
        r.register(PagedProviderBundle(NAME,node,kv))
        r._native_batch_research_identity=(r,self,r.get(NAME),r.get(PREFILL))
        return r

    def verify_registry(self, registry, decode, prefill):
        stamp=getattr(registry,"_native_batch_research_identity",())
        if (decode!=NAME or prefill!=PREFILL or len(stamp)!=4
                or stamp[0] is not registry or stamp[1] is not self
                or stamp[2] is not registry.get(NAME) or stamp[3] is not registry.get(PREFILL)):
            raise ValueError("varlen research registry/plan changed")
        if (type(stamp[3].attention_backend) is not GatherSDPAPrefillBackend or
                (self.max_prefill_batch_tokens is not None and stamp[3].attention_backend.workload_kinds!=self.prefill_workloads)):
            raise ValueError("bound Gather Prefill phase contract drifted")
        node=stamp[2].attention_backend
        if (type(node) is not NativeVarlenResearchBackend or type(node._research_scope) is not _Scope
                or node._research_scope.checked(node) is not self):
            raise ValueError("varlen research provider changed")

    def resolve_service(self, registry):
        from ...batch_service_plan import resolve_phased_batch_service
        return resolve_phased_batch_service(registry,decode=NAME,prefill=PREFILL,research_plan=self)


@dataclass(frozen=True)
class _Scope:
    owner: object
    plan: NativeVarlenResearchPlan
    profile: NativeFlashSDPAProfile
    prefill_bytes: int

    def checked(self,node):
        if (node is not self.owner or type(node) is not NativeVarlenResearchBackend
                or node._research_scope is not self or node.plan is not self.plan
                or node.admission_profile is not self.profile or node.name!=NAME or node.geometry!=self.plan.geometry
                or node._experimental_target is not None or node.workspace_bytes!=self.plan.workspace_bytes
                or node.max_visible_length!=self.plan.max_visible_length or node.max_request_length!=self.plan.max_visible_length
                or node.operand_layout!=LAYOUT or node.prefill_workspace_bytes!=self.prefill_bytes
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
        self._experimental_target=None
        self.geometry=plan.geometry
        self.max_request_length=self.max_visible_length=plan.max_visible_length
        self.workspace_bytes=plan.workspace_bytes
        self.max_full_prefill=plan.max_prefill_tokens or self.max_visible_length
        self.decode_widths=range(1,plan.max_batch_requests+1)
        self.operand_layout=LAYOUT
        self.admission_profile=NativeFlashSDPAProfile(NAME,self.geometry,self.max_visible_length,
            self.max_request_length,self.workspace_bytes,LAYOUT,page_size=plan.page_size,
            architecture=plan.target.sm,prefill_workloads=plan.prefill_workloads)
        shape=PagedWorkspaceShape(1,self.max_full_prefill,*self.geometry,plan.page_size,"bf16",2)
        self.prefill_workspace_bytes=(prefill.estimate_workspace_shape(shape).bytes if plan.max_prefill_batch_tokens is None
            else prefill.estimate_ragged_prefill_bound(plan.max_batch_requests,plan.max_visible_length,
                    self.max_full_prefill,plan.max_prefill_batch_tokens,*self.geometry,2))
        self._research_scope=_Scope(self,plan,self.admission_profile,self.prefill_workspace_bytes)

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
        self._check(policy.attention_backend==NAME and prefill==PREFILL and not allow_reference
                    and policy.storage==KVStoragePolicy.GPU and policy.accuracy==KVAccuracy.EXACT
                    and policy.selection==KVSelectionPolicy.DENSE and policy.reuse==KVReusePolicy.REQUEST_ONLY
                    and policy.dtype==KVDataType("bf16") and not policy.experimental_dense_decode
                    and policy.page_size==self.plan.page_size and tuple(geometry)==self.geometry,
                    "requires bound exact dense GPU BF16 policy, geometry and configured Gather Prefill")
        self.plan.check_device(device)
        return abi.native_varlen_flash_op()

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
        return TICK,abi.VARLEN_OP

    def prepare_decode(self,request):
        self.validate_profile_request(request)
        self.admit_stream(request.query.device)
        self.admit_attention(request.batch_view,request.query,request.query.device,
                             request.causal,request.return_logsumexp,"decode",request.key_pool_view.shape[0])
        op=abi.native_varlen_flash_op()
        lookup=prepare_lookup_torch(request,expected_device=request.query.device,host_abi_type=PagedAttentionInput,
                                    rows=request.batch_view.batch_size,max_visible=self.max_visible_length,
                                    geometry=self.geometry,page_size=self.plan.page_size,workspace_bytes=self.workspace_bytes)
        return partial(self._run,request,lookup,op)

    def _run(self,request,lookup,op):
        (q,k,v,cuq,cuk,mq,mk),metrics=pack_torch_operands(request,lookup)
        # Each query is last in its row. Every packed KV entry is visible.
        out,*_=op(q,k,v,cuq,cuk,mq,mk,0.0,False,False,scale=request.softmax_scale)
        self._check(out.shape==q.shape and out.dtype==q.dtype and out.device==q.device and out.is_contiguous(),
                    "unexpected varlen result")
        return PagedAttentionOutput(out,None,dict(metrics,provider=NAME,actual_attention_provider=NAME,
            phase="decode",native_op=abi.VARLEN_OP,native_tick=TICK,attention_operator_calls=1,
            attention_batch_size=q.shape[0],native_operand_layout=LAYOUT,full_score_matrix=False,
            workspace_bytes=self.workspace_bytes,workspace_estimate_bytes=workspace_requirement(
                request.batch_view.host_sequence_lengths,self.geometry,self.plan.page_size)))

    def decode(self,request):
        self._check(type(request) is PagedAttentionInput,"exact host request required")
        request.validate()
        return self.prepare_decode(request)()
