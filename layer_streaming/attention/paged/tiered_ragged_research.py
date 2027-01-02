"""Explicit exact, dense, request-private Active Tier research. Never auto selected."""
from dataclasses import dataclass
import math
import torch
from ...model_contracts import TIERED_DENSE_RAGGED_RESEARCH
from ...kv.errors import KVCapacityError, KVLifecycleError, KVUnsupportedError


def workspace_bound(lengths,h,k,d,p,output_bytes,lse):
    # Explicit tensor estimate, not a measured PyTorch/CUDA allocator ceiling.
    q=max(lengths)
    packed=sum(lengths)*h*(d*output_bytes+(4 if lse else 0))
    # Query, per-row accumulator/output, weights/scores, expanded FP32 K,V,
    # masks, position vectors, plus allocator allowance. One migration wave.
    return packed+16*(8*len(lengths)+sum(lengths)+8)+4*(5*q*h*d+5*q*h*p+8*q*h+3*h*p*d+2*k*p*d)+q*p+16*(q+p)+65536


@dataclass(frozen=True)
class TieredDenseRaggedPlan:
    device: str
    max_batch_requests: int
    max_context_tokens: int
    max_work_item_tokens: int
    max_prefill_tokens: int
    workspace_bytes: int
    allow_ragged_prefill: bool = False
    # Opt-in CPU/BF16 exact-selection research: round unnormalized FP32 exp
    # weights only for PV. This is an arithmetic choice, not a Flash provider.
    pv_weight_rounding: str = "fp32"

    def bind(self,runtime):
        return self._bind(runtime, None)

    def bind_sparse(self,runtime,*,strategy):
        if strategy not in ("rgkv_ragged_research","quest_headmean_research"):
            raise ValueError("unknown request-private sparse strategy")
        return self._bind(runtime, strategy)

    def _bind(self,runtime,strategy):
        from ...kv.runtime import PagedKVRuntime
        from ...kv_policy import KVAccuracy,KVSelectionPolicy,KVReusePolicy
        from ...kv.kernel_backend import TorchPagedKVKernelBackend
        from ...providers.generic_cuda.paged_attention import GenericCUDAPagedKVKernelBackend
        from .tiered_streaming import TieredStreamingExactAttention
        if type(runtime) is not PagedKVRuntime or type(self) is not TieredDenseRaggedPlan:
            raise ValueError("exact Active Tier runtime and research scope required")
        controls=(self.max_batch_requests,self.max_context_tokens,self.max_work_item_tokens,
                  self.max_prefill_tokens,self.workspace_bytes)
        if self.pv_weight_rounding not in ("fp32", "bf16_exp"):
            raise ValueError("unsupported Tiered PV weight rounding")
        if self.pv_weight_rounding == "bf16_exp" and (
                strategy is not None or runtime.device.type != "cpu" or runtime.dtype != torch.bfloat16):
            raise KVUnsupportedError("bf16_exp is CPU/BF16 dense-selection research only")
        if (type(self.allow_ragged_prefill) is not bool or any(type(x) is not int or x<=0 for x in controls)
                or self.max_context_tokens<2 or self.max_prefill_tokens>self.max_context_tokens
                or (not self.allow_ragged_prefill and self.max_work_item_tokens<max(self.max_batch_requests,self.max_prefill_tokens))):
            raise ValueError("invalid research width, context, token or workspace controls")
        with runtime._lock:
            runtime._check_open()
            device=torch.device(self.device)
            if (device!=runtime.device or (device.type!="cpu" and (device.type!="cuda" or device.index is None))
                    or not runtime.active_tier_enabled or type(runtime._tier_streaming_attention) is not TieredStreamingExactAttention
                    or runtime._provider_admission is not None or getattr(runtime,"_tier_ragged_scope",None) is not None
                    or len(runtime.request_table) or runtime.page_pool.allocated_pages or runtime._tier_pending_appends
                    or runtime.policy.experimental_dense_decode or runtime.policy.reuse!=KVReusePolicy.REQUEST_ONLY
                    or (strategy is None and (runtime.policy.accuracy!=KVAccuracy.EXACT or runtime.policy.selection!=KVSelectionPolicy.DENSE))
                    or (strategy is not None and runtime.policy.accuracy!=KVAccuracy.SPARSE)):
                raise KVUnsupportedError("requires a fresh matching request-private tier policy (no fast-path or reuse)")
            want=TorchPagedKVKernelBackend if device.type=="cpu" else GenericCUDAPagedKVKernelBackend
            if type(runtime.kv_kernel_backend) is not want:
                raise KVUnsupportedError("unexpected tiered KV writer")
            if device.type=="cuda" and (runtime.dtype not in (torch.bfloat16,torch.float16)
                    or runtime.dispatcher.allow_reference or runtime.head_dim>256):
                raise KVUnsupportedError("unsupported CUDA writer dtype, head geometry or fallback")
            if not math.isfinite(runtime.softmax_scale) or runtime.softmax_scale<=0:
                raise ValueError("invalid attention scaling")
            original = runtime.selection
            if strategy is not None:
                from ...kv.selection.ragged_sparse import selector
                runtime.selection=selector(runtime,strategy)
            try:
                result=_Scope(self,runtime)
            except BaseException:
                runtime.selection=original
                raise
            runtime._tier_ragged_scope=result
            return result


class _Scope:
    def __init__(self,plan,runtime):
        self.plan=plan;self._original_plan=plan;self.runtime=runtime;self.poisoned=None;self._drained=False
        self._unpublished=None;self._ambiguous=None;self._tick=None;self._bound_service=None;self.failed_attention=None
        self._pending_groups={}
        from ...kv.selection.ragged_sparse import signature
        self._sparse_sig=signature(runtime.selection)
        self._identity=(runtime.active_tier,runtime.store,runtime.cpu_store,runtime.page_pool,
                        runtime._tier_streaming_attention,runtime.kv_kernel_backend,runtime.policy,runtime.selection)
        self._geometry=(runtime.device,runtime.num_query_heads,runtime.num_kv_heads,runtime.head_dim,
                        runtime.page_size,runtime.dtype,runtime.softmax_scale)
        if plan.allow_ragged_prefill:
            # Derive limits for a single submitted work item, independent of
            # resident request count. One hot slot remains for a read wave.
            hot = runtime.store.gpu_capacity_pages - 1
            if hot < 1:
                raise KVCapacityError("hot tier cannot fit even one write and one streaming read")
            chunk = min(plan.max_prefill_tokens, plan.max_work_item_tokens, hot*runtime.page_size)
            rows = min(hot, plan.max_batch_requests, plan.max_work_item_tokens)
            one = self.require_workspace((chunk,), True)
            # workspace_bound = f(max_Q) + per_token*sum_Q + 128*N; use
            # independent monotone bounds, without materialising a vector of N.
            per_token=16+runtime.num_query_heads*(runtime.head_dim*runtime.dtype.itemsize+4)
            envelope = one + per_token*(min(plan.max_work_item_tokens, rows*chunk)-chunk) + 128*(rows-1)
            if envelope > plan.workspace_bytes:
                raise KVCapacityError("ragged Prefill token/request envelope exceeds research workspace")
        else:
            # Frozen singleton/Decode contract; no added producer eligibility.
            if max((plan.max_prefill_tokens+runtime.page_size-1)//runtime.page_size,plan.max_batch_requests)+1 > runtime.store.gpu_capacity_pages:
                raise KVCapacityError("hot tier cannot hold writable pages plus a streaming page")
            self.require_workspace((plan.max_prefill_tokens,),True)
            need=self.require_workspace((1,),True)+(plan.max_batch_requests-1)*(
                144+runtime.num_query_heads*(runtime.head_dim*runtime.dtype.itemsize+4))
            if need>plan.workspace_bytes: raise KVCapacityError("batch output exceeds workspace")
        if plan.max_context_tokens>runtime.page_size*min(runtime.page_count-runtime.page_pool.reserved_free_pages,
                                                          runtime._tier_capacity_pages()):
            raise KVCapacityError("single context exceeds logical/tier capacity")

    @property
    def is_sparse(self):
        return self._sparse_sig is not None

    def check(self):
        self.poll_groups(probe=True)
        from ...kv.selection.ragged_sparse import signature
        if signature(self.runtime.selection)!=self._sparse_sig:
            raise KVLifecycleError("bound sparse selection, scorer or page budget changed")
        r=self.runtime
        if (self.plan is not self._original_plan or self.poisoned is not None or r._tier_ragged_scope is not self or
                any(a is not b for a,b in zip(self._identity,(r.active_tier,r.store,r.cpu_store,r.page_pool,
                    r._tier_streaming_attention,r.kv_kernel_backend,r.policy,r.selection)))
                or self._geometry!=(r.device,r.num_query_heads,r.num_kv_heads,r.head_dim,r.page_size,r.dtype,r.softmax_scale)):
            raise KVLifecycleError("research runtime changed or has unresolved group failure; close before reuse")

    def poll_groups(self, *, probe=False):
        """Latch failures. Ordinary pending is not failure or permission to free."""
        for key, (fence, states, handles, layer) in tuple(self._pending_groups.items()):
            if (probe and self.poisoned is None and fence.status == "submitted"
                    and fence.error is None and fence.query_error is None):
                try:
                    self.runtime._metrics.confirm_attention_execution(key)
                except BaseException as exc:
                    # Even a failed diagnostic callback must not grant reuse.
                    fence.query_error = exc
            if (fence.status in {"failed", "cancelled"} or fence.cancelled
                    or fence.error is not None or fence.query_error is not None):
                if self.poisoned is None:
                    error = fence.error or fence.query_error or KVLifecycleError("cancelled tiered attention fence")
                    self.poisoned = states, error
                    self.failed_attention = {
                        "request_ids": tuple(st.request_id for st in states), "handles": handles,
                        "fence": fence, "layer": layer, "device": str(self.runtime.device),
                        "phase": ("late_completion_failure" if fence.status == "failed" else "late_completion_unproven"),
                        "error": error,
                    }
            elif fence.status == "completed":
                self._pending_groups.pop(key)

    def before_compute(self):
        self.check()
        # Bounded by live model/capability dimensions, not a special batch width.
        if len(self._pending_groups) >= self.runtime.layer_count * self.plan.max_batch_requests:
            raise KVCapacityError("outstanding tiered group receipts must complete before another submit")

    def remember_group(self, fence, states, handles, layer):
        key = fence.operation_id
        if key in self._pending_groups:
            raise KVLifecycleError("tiered group completion ID reused")
        self._pending_groups[key] = (fence, tuple(states), tuple(handles), layer)

    def wait_owned(self, state=None):
        # Normal pending work must have a positive completion proof before its
        # owner is released. If it failed asynchronously, cleanup uses the
        # existing failure-only device barrier instead.
        self.poll_groups(probe=True)
        if self.poisoned is not None:
            self.drain_for_cleanup()
            return
        for key, (fence, states, _, _) in tuple(self._pending_groups.items()):
            if state is not None and not any(st is state for st in states):
                continue
            try:
                fence.wait(timeout_seconds=self.runtime.prefetch_timeout_seconds)
                self.runtime._metrics.confirm_attention_execution(key)
            finally:
                self.poll_groups()
        if self.poisoned is not None:
            self.drain_for_cleanup()

    def bind_service(self, backend_plan, executor, model_runtime):
        """Explicit private refinement of one *live* unified Dense BackendPlan."""
        if self.is_sparse:
            raise KVUnsupportedError("sparse research execution does not qualify a public service")
        self.check()
        if self._bound_service is not None:
            raise ValueError("tiered research service already bound")
        binding = TieredServiceBinding(self, backend_plan, executor, model_runtime)
        binding.check(self.runtime, executor, model_runtime)
        self._bound_service = binding
        return binding

    def fail_group(self, states, cause):
        # Once any writer/owner has submitted work, a partial group commit
        # cannot be reconstructed. No subsequent tick may reuse this runtime.
        if self.poisoned is None:
            self.poisoned = (tuple(states), cause)
        primary = self.poisoned[1]
        try:
            self.drain_for_cleanup()
        except BaseException as cleanup:
            # Keep the first model/write error as the primary exception even
            # if the failure barrier fails repeatedly. Never proceed to free.
            prior = getattr(primary, "kv_cleanup_errors", ())
            primary.kv_cleanup_errors = (*prior, cleanup)
            raise primary from cleanup

    def drain_for_cleanup(self):
        if self.poisoned is None or self._drained:
            return
        if self._ambiguous:
            raise KVLifecycleError("unknown append-pin release outcome; retain quarantined group")
        if self.runtime.device.type == "cuda":
            torch.cuda.synchronize(self.runtime.device)
        if self._unpublished is not None:
            layer, outstanding = self._unpublished
            ownership = self.runtime.ownership
            if ownership.append_pins and tuple(ownership.append_pins[layer]) == tuple(outstanding):
                # record_append_kernel registered the Event/pins before an
                # exception. Original ownership now drains those exact pins.
                self._unpublished = None
            else:
                pool = self.runtime.page_pool
                while outstanding:
                    handle = outstanding[-1]
                    desc = pool.descriptor(handle)
                    before = desc.inflight_compute - len(desc.compute_tokens)
                    try:
                        pool.unpin(handle)
                    except BaseException:
                        after = desc.inflight_compute - len(desc.compute_tokens)
                        if after == before - 1:
                            outstanding.pop()
                        elif after != before:
                            self._ambiguous = True
                        raise
                    outstanding.pop()
                self._unpublished = None
        self._drained = True

    def interrupted_owner(self, state):
        self.wait_owned(state)
        if self._tick is not None and any(st is state for st in self._tick[0]):
            self.fail_group(self._tick[0], KVLifecycleError("owner removed during tiered group write"))
        self.drain_for_cleanup()

    def require_workspace(self,lengths,lse):
        r=self.runtime
        size=workspace_bound(lengths,r.num_query_heads,r.num_kv_heads,r.head_dim,r.page_size,r.dtype.itemsize,lse)
        if self.plan.pv_weight_rounding == "bf16_exp":
            # At most one page tile, BF16 cast (2B) plus re-expansion (4B).
            size += 6 * max(lengths) * r.num_query_heads * r.page_size
        if size>self.plan.workspace_bytes: raise KVCapacityError("ragged attention workspace exceeded")
        return size

    def guard(self,requests,lengths):
        self.check()
        r=self.runtime;p=self.plan
        r.request_table.owned_batch(requests)
        if (not 1<=len(requests)<=p.max_batch_requests or len(lengths)!=len(requests)
                or len({s.request_id for s in requests})!=len(requests)
                or any(type(q) is not int or q<1 for q in lengths)
                or sum(lengths)>p.max_work_item_tokens or max(lengths)>p.max_prefill_tokens):
            raise ValueError("invalid ragged group or token budget")
        self.require_workspace(lengths,True)

    def guard_append(self,requests,lengths):
        self.guard(requests,lengths)
        r=self.runtime; p=r.page_size
        if self._tick is not None:
            previous, old_lengths = self._tick
            if old_lengths != lengths or len(previous) != len(requests) or any(
                    st is not old for st, old in zip(requests, previous)):
                raise KVLifecycleError("in-flight group membership or packed row order changed")
        spans=[]
        for st,q in zip(requests,lengths):
            pending=st.pending_append
            start=st.sequence_length if pending is None else pending.start
            if (pending is not None and pending.end!=start+q or start+q>self.plan.max_context_tokens
                    or start+q>st.block_table.max_length):
                raise ValueError("ragged context or append transaction span changed")
            spans.append((start,start+q))
        touched=sum((end-1)//p-start//p+1 for start,end in spans)
        # If an owner already has a staged tick it must be from this group;
        # another owner's pinned writable slots cannot be recycled for us.
        foreign=set(r._tier_pending_appends)-{s.request_id for s in requests}
        if foreign or touched+1>r.store.gpu_capacity_pages:
            raise KVCapacityError("writable pages plus streaming reserve exceed hot tier")


def _require_adapter_contract(kv, executor):
    from ...adapter import adapter_for_config
    from ...batch_service_plan import BatchServiceModel
    # The model adapter supplies its semantic and exact executor contract.
    # The common tier/scheduler has no dispatch on model name or class.
    cfg=getattr(executor,"config",None)
    adapter=adapter_for_config(cfg)
    declare=getattr(adapter,"declare_research_batch_model",None)
    verify=getattr(adapter,"validate_phased_batch_executor",None)
    if not callable(declare) or not callable(verify):
        raise ValueError("model adapter has no packed Dense execution contract")
    facts=declare(cfg)
    if (type(facts) is not BatchServiceModel or facts.dense_numerics is None
            or type(executor) is not facts.dense_numerics.executor_type
            or type(facts.decode_providers) is not tuple
            or not all(type(name) is str for name in facts.decode_providers)
            or TIERED_DENSE_RAGGED_RESEARCH not in facts.decode_providers
            or facts.geometry!=(kv.num_query_heads,kv.num_kv_heads,kv.head_dim)
            or facts.dtype!="bf16" or kv.dtype!=torch.bfloat16):
        raise ValueError("model research provider declaration, semantics or geometry does not match the tiered runtime")
    verify(cfg,executor,device=kv.device,kv_runtime=kv)


@dataclass(frozen=True, eq=False)
class TieredServiceBinding:
    scope: _Scope
    backend_plan: object
    executor: object
    model_runtime: object

    def check(self, kv, executor, model_runtime):
        from ...backend_plan import BackendPlan
        from ...model_contracts import value
        scope, plan = self.scope, self.backend_plan
        scope.check()
        if (type(scope) is not _Scope or scope.runtime is not kv or self.executor is not executor
                or self.model_runtime is not model_runtime or type(plan) is not BackendPlan):
            raise ValueError("expected the live model/executor/runtime of a unified BackendPlan")
        cfg = executor.config
        plan.require_config(cfg)
        if (plan.plan_only or plan.device != str(kv.device) or plan.binding.task != "serve"
                or plan.spec.family.route != plan.route or plan.executor != plan.route
                or plan.service is not None or plan.linear is not None
                or plan.prefill is not None or plan.decode is not None
                or plan.factory() is not type(executor)
                or type(value(cfg,"max_position_embeddings")) is not int
                or scope.plan.max_context_tokens > value(cfg,"max_position_embeddings")):
            raise ValueError("tiered service conflicts with the registered model, execution device, explicit provider or sidecar")
        _require_adapter_contract(kv, executor)

    def as_dict(self):
        self.check(self.scope.runtime, self.executor, self.model_runtime)
        p = self.scope.plan
        r = self.scope.runtime
        return {"base_model_plan": self.backend_plan.as_dict(), "research_provider": TIERED_DENSE_RAGGED_RESEARCH, "mode": "explicit_tiered_dense_research",
                "compute_provider": r._tier_streaming_attention.name,
                "kv_writer": type(r.kv_kernel_backend).__name__,
                "decode_width": (1, p.max_batch_requests), "max_context": p.max_context_tokens,
                "workspace_budget_bytes": p.workspace_bytes,
                "workspace_status": "explicit_tensor_estimate_not_allocator_peak", "production": False,
                **({"pv_weight_rounding": p.pv_weight_rounding} if p.pv_weight_rounding != "fp32" else {}),
                "prefill_mode": "ragged_chunks" if p.allow_ragged_prefill else "full_singleton",
                "max_work_item_tokens": p.max_work_item_tokens,
                "writable_pages_per_step": r.store.gpu_capacity_pages-1}


def for_schedule(binding,kv,executor,model_runtime,*,max_queued,max_active,prefill_chunk_tokens,max_batch_size,
                 max_context_tokens):
    from ...batch_schedule import BatchSchedule,BatchScheduleCapability,FULL_SINGLETON,RAGGED_CHUNKS
    scope = binding.scope
    binding.check(kv, executor, model_runtime)
    p=scope.plan
    if binding.backend_plan.width is not None and binding.backend_plan.width != max_batch_size:
        raise ValueError("requested width differs from the bound BackendPlan")
    if (type(scope) is not _Scope or scope.runtime is not kv
            or executor.kv_cache is not kv or not getattr(executor,'requestwise_linear',False)
            or not callable(getattr(model_runtime,'run',None))
            or getattr(model_runtime,'run_batch_work_item',None) is not None
            or getattr(model_runtime,'device',None)!=kv.device or max_batch_size>p.max_batch_requests
            or not 1<=max_batch_size<=max_active
            or (not p.allow_ragged_prefill and (prefill_chunk_tokens!=p.max_prefill_tokens
                                                 or max_context_tokens not in (None,p.max_context_tokens)))
            or (p.allow_ragged_prefill and (not 1<=prefill_chunk_tokens<=p.max_prefill_tokens
                or (max_context_tokens is not None and not 2<=max_context_tokens<=p.max_context_tokens)))):
        raise ValueError("tiered research service requires an explicit compatible Dense/model execution binding")
    if kv.device.type == "cuda":
        from ...mixed_runtime import MixedDtypeRuntime
        if type(model_runtime) is not MixedDtypeRuntime:
            raise ValueError("CUDA research route requires the exact local streaming weight runtime")
    tokens=getattr(model_runtime,'max_work_item_tokens',None)
    rows=getattr(model_runtime,'max_work_item_requests',None)
    if p.allow_ragged_prefill:
        if any(x is not None and (type(x) is not int or x<1) for x in (tokens,rows)):
            raise ValueError("invalid model work token/request limits")
        physical=kv.store.gpu_capacity_pages-1
        n=min(max_batch_size,physical,rows or max_batch_size,tokens or p.max_work_item_tokens,p.max_work_item_tokens)
        t=min(tokens or p.max_work_item_tokens,p.max_work_item_tokens)
        ctx=max_context_tokens or p.max_context_tokens
        cap=BatchScheduleCapability(prefill_mode=RAGGED_CHUNKS,decode_widths=range(1,n+1),
            full_prefill_tokens=min(prefill_chunk_tokens,ctx),visible_tokens=ctx,reservation_tokens=ctx,
            max_consecutive_prefills=1,page_size=kv.page_size,
            phase_routes=(("prefill",kv._tier_streaming_attention.name),("decode",kv._tier_streaming_attention.name)),
            writable_pages_per_step=physical)
        return BatchSchedule(cap,max_queued,max_active,max_batch_size,min(prefill_chunk_tokens,ctx),ctx,t,n,
                             min(kv.page_count-kv.page_pool.reserved_free_pages,kv._tier_capacity_pages()))
    if tokens is not None and tokens<max(prefill_chunk_tokens,max_batch_size) or rows is not None and rows<max_batch_size:
        raise ValueError("model work limits cannot honor research dimensions")
    cap=BatchScheduleCapability(FULL_SINGLETON,range(1,p.max_batch_requests+1),p.max_prefill_tokens,
        p.max_context_tokens,p.max_context_tokens,1,kv.page_size,0,
        (('full_prefill',TIERED_DENSE_RAGGED_RESEARCH+':full_prefill'),('decode',TIERED_DENSE_RAGGED_RESEARCH+':decode')))
    return BatchSchedule(cap,max_queued,max_active,max_batch_size,prefill_chunk_tokens,p.max_context_tokens,
                         min(tokens or p.max_work_item_tokens,p.max_work_item_tokens),min(rows or max_batch_size,max_batch_size))
