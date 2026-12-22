"""Trusted construction boundary for scheduling declarations; not scheduler logic."""

from dataclasses import dataclass, field

from .batch_schedule import BatchSchedule, BatchScheduleCapability, FULL_SINGLETON, RAGGED_CHUNKS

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


def _project_batch_capability(backend, selected, *, prefill_name=_NO_DISPATCHER, allow_reference=False):
    """Project the exact phased provider without consulting hardware or a KV pool."""
    backend_name = getattr(backend, "name", None)
    profile = getattr(backend, "admission_profile", None)
    varlen_name = "native_flash_sdpa_decode_varlen_research"
    if varlen_name in (selected, backend_name, getattr(type(backend), "name", None),
                       getattr(profile, "decode_provider", None)):
        from .attention.paged.native_varlen_research import NativeVarlenResearchBackend, NativeVarlenResearchPlan
        if (type(backend) is not NativeVarlenResearchBackend or selected != varlen_name
                or backend_name != selected or type(backend.plan) is not NativeVarlenResearchPlan
                or backend._research_scope.checked(backend) is not backend.plan
                or (prefill_name is not _NO_DISPATCHER and prefill_name != "gather_sdpa_prefill")
                or allow_reference is not False or profile is None
                or profile.decode_provider != selected or profile.prefill_provider != "gather_sdpa_prefill"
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
            aggregate_prefill_tokens=backend.plan.max_prefill_batch_tokens)
    strict_names = (
        "native_flash_sdpa_decode_b2", "native_flash_sdpa_decode_b4_short",
        "native_flash_sdpa_decode_b2_2k", "native_flash_sdpa_decode_b2_2k_serial_attention",
    )
    compact = "native_flash_sdpa_decode_mha_serial_rows"
    registered_strict = (*strict_names, compact)
    identifies_strict = any(name in registered_strict for name in (
        selected, backend_name, getattr(type(backend), "name", None),
        getattr(profile, "decode_provider", None),
    ))
    phase_marker = getattr(backend, "phase_separated_native_b2", None)
    long_marker = getattr(backend, "phase_separated_native_b2_2k", False)
    four_marker = getattr(backend, "phase_separated_native_b4", False)
    if not identifies_strict and not (phase_marker or long_marker or four_marker):
        return None
    if (selected != backend_name or backend_name not in registered_strict
            or phase_marker is not True
            or long_marker is not (backend_name in strict_names[2:])
            or four_marker is not (backend_name == strict_names[1])):
        raise ValueError("registered strict batch provider identity and phase markers disagree")

    widths, full, visible, reservation, min_pages = (1, 2), 64, 64, 64, 0
    prompt_error = None
    if backend_name in strict_names[2:]:
        from .attention.paged.native_flash_sdpa_b2_2k import (
            MIN_USABLE_PAGES, NativeFlashSDPAB2_2KDecodeBackend,
        )
        from .attention.paged.native_flash_sdpa_b2_2k_serial import NativeFlashSDPAB2_2KSerialAttentionBackend
        expected = (NativeFlashSDPAB2_2KDecodeBackend if backend_name == strict_names[2]
                    else NativeFlashSDPAB2_2KSerialAttentionBackend)
        if type(backend) is not expected:
            raise ValueError("Native B2-2K requires the exact registered provider")
        full, visible, reservation = backend.max_full_prefill, backend.max_visible_length, backend.max_request_length
        min_pages = MIN_USABLE_PAGES
        prompt_error = "request exceeds Native B2-2K full Prefill cap 2048"
    elif backend_name == compact:
        from .attention.paged.native_flash_sdpa_b2 import NativeFlashSDPAMHASerialRowsBackend
        if type(backend) is not NativeFlashSDPAMHASerialRowsBackend:
            raise ValueError("short Native serial rows require the exact registered provider")
    elif backend_name == strict_names[1]:
        from .attention.paged.native_flash_sdpa_b4_short import NativeFlashSDPAB4ShortBackend
        if type(backend) is not NativeFlashSDPAB4ShortBackend:
            raise ValueError("Native B4 requires the exact registered provider")
        widths = (1, 2, 4)
    else:
        from .attention.paged.native_flash_sdpa_b2 import NativeFlashSDPAB2DecodeBackend
        if type(backend) is not NativeFlashSDPAB2DecodeBackend:
            raise ValueError("Native B2 requires the exact registered provider")

    if prefill_name is not _NO_DISPATCHER and (prefill_name != "gather_sdpa_prefill" or allow_reference is not False):
        raise ValueError("strict batch scheduling requires the real registered Gather/no-reference admission")
    if (profile is None or profile.prefill_provider != "gather_sdpa_prefill"
            or profile.prefill_workloads != ("full_prefill",) or profile.failure_fallback is not False
            or profile.phase_provider("full_prefill") != profile.prefill_provider
            or profile.phase_provider("decode") != backend.name or profile.prefill_provider == backend.name
            or any(profile.phase_provider(phase) is not None
                   for phase in ("chunked_prefill", "short_suffix", "mixed"))
            or profile.max_visible_length != visible or profile.max_request_length != reservation):
        raise ValueError("registered provider does not match an exact separated phase contract")
    return BatchScheduleCapability(
        prefill_mode=FULL_SINGLETON, decode_widths=widths, full_prefill_tokens=full,
        visible_tokens=visible, reservation_tokens=reservation, max_consecutive_prefills=2,
        page_size=profile.page_size, min_usable_pages=min_pages, prompt_limit_error=prompt_error,
        phase_routes=(("full_prefill", profile.prefill_provider), ("decode", backend.name)),
    )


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
        if (type(_research_seal) is not _ResearchBatchSeal
                or not _research_seal.matches(plan, kv_runtime, executor, model_runtime)):
            raise ValueError("Native research scheduler requires the exact model-bound scope")
        plan.verify_registry(dispatcher.registry, backend.name, dispatcher.prefill_provider_name)
    elif _research_seal is not None:
        raise ValueError("research scope cannot bind a production backend")
    route_backends = _registered_route_backends(dispatcher, capability)
    if (getattr(executor, "requestwise_linear", False) is not True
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
        width = capability.decode_widths[-1]
        compatible = binding is not None
        if capability.dynamic_width:
            if (not compatible or binding.research_seal is None or not executor.requestwise_linear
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
        if (not compatible and getattr(kv_runtime.attention_backend, "_research_scope", None) is None
                and not getattr(kv_runtime.attention_backend, "requires_model_schedule_binding", False)):
            from .llama31 import Llama31DecodeExecutor
            compatible = type(executor) is Llama31DecodeExecutor
        if (max_active != width or max_batch_size != width or prefill_chunk_tokens != capability.full_prefill_tokens
                or not compatible or not executor.requestwise_linear
                or (work_tokens is not None and work_tokens < capability.full_prefill_tokens)
                or (work_requests is not None and work_requests < width)
                or getattr(model_runtime, "run_batch_work_item", None) is not None):
            label, rows = ("B2", "two") if width == 2 else ("B4", "four")
            raise ValueError(f"Native {label} requires single-rank Native/requestwise numerics, "
                             f"{rows} active requests, {rows} Decode slots and "
                             f"full Prefill <={capability.full_prefill_tokens}")
        max_context_tokens = min(max_context_tokens or capability.reservation_tokens,
                                 capability.reservation_tokens)
    return BatchSchedule(
        capability or BatchScheduleCapability(), max_queued, max_active, max_batch_size,
        prefill_chunk_tokens, max_context_tokens, work_tokens, work_requests,
    )
