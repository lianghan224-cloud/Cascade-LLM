"""Historical fixed batch recipe boundary. Dynamic declarations never enter this module."""
from .batch_schedule import FULL_SINGLETON, BatchScheduleCapability

_STRICT_NAMES = (
    "native_flash_sdpa_decode_b2", "native_flash_sdpa_decode_b4_short",
    "native_flash_sdpa_decode_b2_2k", "native_flash_sdpa_decode_b2_2k_serial_attention",
)
_COMPACT = "native_flash_sdpa_decode_mha_serial_rows"
_REGISTERED_STRICT = (*_STRICT_NAMES, _COMPACT)

def uses_fixed_recipe(backend, selected):
    """Recognize explicit legacy identities and suspicious markers for fail-closed checks."""
    profile = getattr(backend, "admission_profile", None)
    return (any(name in _REGISTERED_STRICT for name in (
        selected, getattr(backend, "name", None), getattr(type(backend), "name", None),
        getattr(profile, "decode_provider", None),
    )) or any(getattr(backend, marker, False) for marker in (
        "phase_separated_native_b2", "phase_separated_native_b2_2k", "phase_separated_native_b4",
    )))

def project_fixed_recipe(backend, selected, *, prefill_name, no_dispatcher, allow_reference):
    if not uses_fixed_recipe(backend, selected):
        return None
    backend_name = getattr(backend, "name", None)
    profile = getattr(backend, "admission_profile", None)
    strict_names, compact, registered_strict = _STRICT_NAMES, _COMPACT, _REGISTERED_STRICT
    phase_marker = getattr(backend, "phase_separated_native_b2", None)
    long_marker = getattr(backend, "phase_separated_native_b2_2k", False)
    four_marker = getattr(backend, "phase_separated_native_b4", False)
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

    if prefill_name is not no_dispatcher and (prefill_name != "gather_sdpa_prefill" or allow_reference is not False):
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


def check_fixed_executor(kv_runtime, executor, model_runtime, capability, compatible,
                         max_active, max_batch_size, prefill_chunk_tokens, work_tokens, work_requests):
    width = capability.decode_widths[-1]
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
