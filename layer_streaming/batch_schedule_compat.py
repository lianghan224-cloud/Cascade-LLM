"""Trusted construction boundary for scheduling declarations; not scheduler logic."""

from dataclasses import dataclass, field

from .batch_schedule import BatchSchedule, BatchScheduleCapability, FULL_SINGLETON, RAGGED_CHUNKS
from .dense_compute import packed_mode

_BINDING_AUTHORITY = object()
_NO_DISPATCHER = object()


@dataclass(frozen=True)
class _TrustedBatchBinding:
    capability: BatchScheduleCapability
    kv_runtime: object = field(compare=False, repr=False)
    executor: object = field(compare=False, repr=False)
    model_runtime: object = field(compare=False, repr=False)
    route_backends: tuple = field(compare=False, repr=False)
    authority: object = field(compare=False, repr=False)
    research_seal: object = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, eq=False)
class _PipelineScheduleBinding:
    """Join a checked local stage to exactly one in-process coordinator."""
    stage: object
    runtime: object
    local: object
    authority: object

    @property
    def capability(self):
        return self.stage.capability


def _bind_pipeline_stage(stage, runtime, local):
    from .pipeline_rank import PipelineRankEngine
    if type(stage) is not PipelineRankEngine or stage._local_binding is not local:
        raise ValueError("pipeline binding requires the exact registered local stage")
    stage.verify(runtime)
    return _PipelineScheduleBinding(stage, runtime, local, _BINDING_AUTHORITY)


def is_pipeline_binding(binding, kv_runtime, executor, model_runtime):
    if type(binding) is not _PipelineScheduleBinding or binding.authority is not _BINDING_AUTHORITY:
        return False
    stage = binding.stage
    if (stage.kv_runtime is not kv_runtime or stage.executor is not executor
            or binding.runtime is not model_runtime or stage._local_binding is not binding.local):
        raise ValueError("pipeline schedule binding does not belong to the live runtime/executor")
    stage.verify(model_runtime, executor=executor)
    return True


def _pipeline_schedule(binding, supplied_limits, max_context_tokens):
    stage, runtime = binding.stage, binding.runtime
    active, width, tokens, chunk, context = stage.spec.limits
    queued, requested_active, requested_chunk, requested_width = supplied_limits
    if (any(type(n) is not int for n in supplied_limits)
            or (requested_active, requested_width, requested_chunk) != (active, width, chunk)
            or max_context_tokens not in (None, context)
            or getattr(runtime, "max_work_item_tokens", tokens) < tokens
            or getattr(runtime, "max_work_item_requests", width) < width):
        raise ValueError("pipeline scheduling limits differ from the bound rank or transport")
    capability = stage.capability
    if stage.kv_runtime.device.type == "cuda":
        # Keep the original Native proof, including exact registry, local
        # operator, partition, workspace, phase and width admission checks.
        schedule = prepare_batch_schedule(stage.kv_runtime, stage.executor, stage.streaming_runtime,
            max_queued=queued, max_active=active, prefill_chunk_tokens=chunk, max_batch_size=width,
            max_context_tokens=context, binding=binding.local)
        if schedule.capability != capability:
            raise ValueError("pipeline Native capability changed during scheduler admission")
        return schedule
    stage.verify_cpu_attention(stage.kv_runtime)
    return BatchSchedule(capability, queued, active, width, chunk, context, tokens, width)


def _project_batch_capability(backend, selected, *, prefill_name=_NO_DISPATCHER, allow_reference=False):
    """Project the exact phased provider without consulting hardware or a KV pool."""
    from .legacy_schedule_capability import project_fixed_recipe, uses_fixed_recipe
    if uses_fixed_recipe(backend, selected):
        return project_fixed_recipe(backend, selected, prefill_name=prefill_name,
                                    no_dispatcher=_NO_DISPATCHER, allow_reference=allow_reference)
    backend_name = getattr(backend, "name", None)
    profile = getattr(backend, "admission_profile", None)
    names = (selected, backend_name, getattr(type(backend), "name", None), getattr(profile, "decode_provider", None))
    if not any(names):
        return None
    from .attention.paged.native_varlen_research import (
        DECODE_PROFILES, PREFILL, NativeVarlenResearchBackend, NativeVarlenResearchPlan,
    )
    if any(name in DECODE_PROFILES for name in names):
        if (type(backend) is not NativeVarlenResearchBackend or selected not in DECODE_PROFILES
                or backend_name != selected or type(backend.plan) is not NativeVarlenResearchPlan
                or backend._research_scope.checked(backend) is not backend.plan
                or (prefill_name is not _NO_DISPATCHER and prefill_name != PREFILL)
                or allow_reference is not False or profile is None
                or profile.decode_provider != selected or profile.prefill_provider != PREFILL
                or profile.prefill_workloads != backend.plan.prefill_workloads or profile.failure_fallback is not False
                or profile.geometry != backend.plan.geometry or profile.page_size != backend.plan.page_size
                or profile.max_visible_length != backend.plan.max_visible_length
                or profile.max_request_length != backend.plan.max_visible_length):
            if getattr(getattr(backend, "plan", None), "max_prefill_batch_tokens", None) is not None:
                raise ValueError("ragged research phase contract requires its bound Native Decode, Gather Prefill and aggregate token limit")
            raise ValueError("dynamic Decode requires a bound research provider and explicit singleton Gather Prefill")
        ragged=backend.plan.max_prefill_batch_tokens is not None
        return BatchScheduleCapability(
            prefill_mode=RAGGED_CHUNKS if ragged else FULL_SINGLETON, decode_widths=range(1, backend.plan.max_batch_requests + 1),
            full_prefill_tokens=backend.max_full_prefill, visible_tokens=profile.max_visible_length,
            reservation_tokens=profile.max_request_length, max_consecutive_prefills=2,
            page_size=profile.page_size, phase_routes=(("prefill" if ragged else "full_prefill", profile.prefill_provider),
                                                      ("decode", selected)),
            aggregate_prefill_tokens=backend.plan.max_prefill_batch_tokens, execution=backend.plan.execution)
    return None


def registered_batch_capability(kv_runtime):
    """Project only the already installed, exact phased providers into scheduler data."""
    backend = getattr(kv_runtime, "attention_backend", None)
    dispatcher = getattr(kv_runtime, "dispatcher", None)
    selected = getattr(dispatcher, "provider_name", getattr(backend, "name", None))
    capability = _project_batch_capability(
        backend, selected, prefill_name=dispatcher.prefill_provider_name if dispatcher is not None else _NO_DISPATCHER,
        allow_reference=getattr(dispatcher, "allow_reference", False),
    )
    if capability is not None:
        if capability.page_size != kv_runtime.page_size:
            raise ValueError("registered provider does not match an exact separated phase contract")
        if capability.min_usable_pages:
            backend.validate_page_capacity(
                kv_runtime.page_pool.page_count, kv_runtime.page_pool.reserved_free_pages)
    return capability


def _registered_route_backends(dispatcher, capability):
    from .attention.paged.reference import GatherSDPAPrefillBackend

    bundle = dispatcher.bundle
    backend, kernel = bundle.attention_backend, bundle.kv_kernel_backend
    kernel_capability = kernel.capability()
    prefill = dispatcher.registry.get(dispatcher.prefill_provider_name).attention_backend
    if (backend is not dispatcher.attention_backend or kernel is not dispatcher.kv_kernel_backend
            or not backend.capability().supports_ragged_batch
            or not kernel_capability.supports_append or not kernel_capability.supports_copy
            or type(prefill) is not GatherSDPAPrefillBackend or prefill.is_reference
            or prefill.name != capability.phase_routes[0][1]
            or "full_prefill" not in prefill.workload_kinds or backend.workload_kinds != ("decode",)):
        raise ValueError("explicit batch schedule requires the registered KV append/copy and Prefill")
    return backend, prefill, kernel


def bind_trusted_batch_schedule(kv_runtime, executor, model_runtime, *, capability, _research_seal=None):
    """Bind an explicit declaration at trusted in-process bootstrap, not through user input.

    The caller must already have validated checkpoint/executor semantics. This
    adds no model qualification and cannot override the runtime/provider ABI,
    physical storage, phases, fallback, error or lifecycle checks. The seal
    prevents accidental binding reuse between service objects, not malicious
    in-process Python code.
    """
    expected = registered_batch_capability(kv_runtime)
    if type(capability) is not BatchScheduleCapability or expected is None or capability != expected:
        raise ValueError("explicit batch schedule differs from the admitted registered capability")
    backend = kv_runtime.attention_backend
    dispatcher = getattr(kv_runtime, "dispatcher", None)
    if (dispatcher is None or dispatcher.attention_backend is not backend
            or getattr(kv_runtime, "_provider_admission", None) is not backend
            or dispatcher.provider_name != capability.phase_routes[1][1]
            or dispatcher.prefill_provider_name != capability.phase_routes[0][1]
            or dispatcher.allow_reference is not False):
        raise ValueError("explicit batch schedule requires the real registered runtime admission")
    scope = getattr(backend, "_research_scope", None)
    if scope is not None:
        from .batch_service_plan import _ResearchBatchSeal
        plan = scope.checked(backend)
        if capability.execution is not plan.execution:
            raise ValueError("scheduler detached from the bound attention execution declaration")
        if (type(_research_seal) is not _ResearchBatchSeal
                or not _research_seal.matches(plan, kv_runtime, executor, model_runtime)):
            raise ValueError("Native research scheduler requires the exact model-bound scope")
        plan.verify_registry(dispatcher.registry, backend.name, dispatcher.prefill_provider_name)
    elif _research_seal is not None:
        raise ValueError("research scope cannot bind a production backend")
    route_backends = _registered_route_backends(dispatcher, capability)
    requestwise = getattr(executor, "requestwise_linear", None)
    packed = packed_mode(getattr(executor, "dense_compute_mode", None), requestwise)
    if packed:
        sidecar = getattr(model_runtime, "backend_phase_plan", None)
        if (_research_seal is None or not capability.dynamic_width or not capability.compact_output
                or sidecar is None or sidecar.requestwise_linear is not False
                or sidecar.selection.prefill != "bf16_linear" or sidecar.selection.decode != "bf16_linear"
                or sidecar.prefill_m_limit != (capability.aggregate_prefill_tokens or capability.full_prefill_tokens)):
            raise ValueError("packed_live_rows requires a bound compact research BF16 Linear plan")
    if ((requestwise is not True and not packed)
            or not callable(getattr(executor, "begin", None)) or not callable(getattr(executor, "finish", None))
            or not callable(getattr(model_runtime, "run", None))
            or getattr(model_runtime, "run_batch_work_item", None) is not None):
        raise ValueError("explicit batch schedule needs a trusted compatible local requestwise executor")
    return _TrustedBatchBinding(
        capability, kv_runtime, executor, model_runtime, route_backends, _BINDING_AUTHORITY, _research_seal,
    )


def prepare_batch_schedule(kv_runtime, executor, model_runtime, *, max_queued, max_active,
                           prefill_chunk_tokens, max_batch_size, max_context_tokens, binding=None):
    supplied_limits = (max_queued, max_active, prefill_chunk_tokens, max_batch_size)
    max_queued, max_active, prefill_chunk_tokens, max_batch_size = map(
        int, (max_queued, max_active, prefill_chunk_tokens, max_batch_size))
    if max_context_tokens is not None and (type(max_context_tokens) is not int or max_context_tokens < 2):
        raise ValueError("max_context_tokens must be an integer >= 2")
    work_tokens = getattr(model_runtime, "max_work_item_tokens", None)
    work_requests = getattr(model_runtime, "max_work_item_requests", None)
    if min(max_queued, max_active, prefill_chunk_tokens, max_batch_size) < 1:
        raise ValueError("batch queue limits must be positive")
    if ((work_tokens is not None and (type(work_tokens) is not int or work_tokens < 1))
            or (work_requests is not None and (type(work_requests) is not int or work_requests < 1))):
        raise ValueError("model work item cannot fit one token and request")
    scope = getattr(kv_runtime, "_tier_ragged_scope", None)
    if scope is not None:
        from .attention.paged.tiered_ragged_research import _Scope, TieredServiceBinding, for_schedule
        if (type(scope) is not _Scope or type(binding) is not TieredServiceBinding
                or binding is not scope._bound_service or scope.runtime is not kv_runtime
                or any(type(n) is not int for n in supplied_limits)):
            raise ValueError("continuous tiered batching needs the exact explicit research binding")
        return for_schedule(binding, kv_runtime, executor, model_runtime, max_queued=max_queued,
                            max_active=max_active, prefill_chunk_tokens=prefill_chunk_tokens,
                            max_batch_size=max_batch_size, max_context_tokens=max_context_tokens)
    if kv_runtime.active_tier_enabled or kv_runtime.selection.name != "dense":
        raise ValueError("continuous batching currently requires dense GPU KV")
    if is_pipeline_binding(binding, kv_runtime, executor, model_runtime):
        return _pipeline_schedule(binding, supplied_limits, max_context_tokens)
    if getattr(executor, "_pipeline_binding", None) is not None and binding is None:
        raise ValueError("pipeline execution requires its rank schedule binding")

    if binding is not None and (
            type(binding) is not _TrustedBatchBinding or binding.authority is not _BINDING_AUTHORITY
            or binding.kv_runtime is not kv_runtime or binding.executor is not executor
            or binding.model_runtime is not model_runtime):
        raise ValueError("batch schedule binding does not belong to the live runtime/executor")
    capability = registered_batch_capability(kv_runtime)
    if binding is not None:
        if binding.capability != capability:
            raise ValueError("batch schedule capability changed after trusted bootstrap")
        current = bind_trusted_batch_schedule(kv_runtime, executor, model_runtime, capability=capability,
                                              _research_seal=binding.research_seal)
        if any(old is not new for old, new in zip(binding.route_backends, current.route_backends, strict=True)):
            raise ValueError("registered batch route changed after trusted bootstrap")

    if capability is not None:
        compatible = binding is not None
        if capability.dynamic_width:
            if (not compatible or binding.research_seal is None
                    or (not executor.requestwise_linear and not packed_mode(
                        getattr(executor, "dense_compute_mode", None), executor.requestwise_linear))
                    or any(type(n) is not int for n in supplied_limits)
                    or not capability.permits_limits(max_active, max_batch_size)
                    or prefill_chunk_tokens != capability.full_prefill_tokens
                    or (work_tokens is not None and work_tokens < prefill_chunk_tokens)
                    or getattr(model_runtime, "run_batch_work_item", None) is not None):
                raise ValueError("dynamic Decode exceeds research execution limits or lacks a verified model binding")
            if capability.prefill_mode == RAGGED_CHUNKS:
                work_tokens=min(work_tokens or capability.aggregate_prefill_tokens,capability.aggregate_prefill_tokens)
                work_requests=min(work_requests or max_batch_size,max_batch_size)
            max_context_tokens = min(max_context_tokens or capability.reservation_tokens, capability.reservation_tokens)
            return BatchSchedule(capability, max_queued, max_active, max_batch_size, prefill_chunk_tokens,
                                 max_context_tokens, work_tokens, work_requests)
        from .legacy_schedule_capability import check_fixed_executor
        check_fixed_executor(kv_runtime, executor, model_runtime, capability, compatible,
                             max_active, max_batch_size, prefill_chunk_tokens, work_tokens, work_requests)
        max_context_tokens = min(max_context_tokens or capability.reservation_tokens,
                                 capability.reservation_tokens)
    return BatchSchedule(
        capability or BatchScheduleCapability(), max_queued, max_active, max_batch_size,
        prefill_chunk_tokens, max_context_tokens, work_tokens, work_requests,
    )
