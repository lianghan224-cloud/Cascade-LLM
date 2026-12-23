"""Explicit paged-provider registry and dispatcher; no silent fallback."""

import threading

import torch

from ...kv.errors import KVProviderError, KVUnsupportedError
from .abi import DevicePagedAttentionInput
from ...kv.kernel_backend import TorchPagedKVKernelBackend
from ...providers.base import PagedProviderBundle
from .reference import (
    GatherSDPAPrefillBackend,
    LegacyGatherSDPAReferenceBackend,
    PageLocalSDPABackend,
    ReferencePagedExactBackend,
)
from .routing import PagedWorkload, classify_paged_workload


class PagedAttentionRegistry:
    def __init__(self):
        self._providers = {}
        self._lock = threading.RLock()

    def register(self, bundle, replace=False):
        if not isinstance(bundle, PagedProviderBundle):
            raise TypeError("paged registry accepts PagedProviderBundle only")
        name = str(bundle.name)
        with self._lock:
            if name in self._providers and not replace:
                raise ValueError("paged provider already registered: {}".format(name))
            self._providers[name] = bundle
        return bundle

    def get(self, name):
        with self._lock:
            if name not in self._providers:
                raise KeyError("unknown paged provider {!r}".format(name))
            return self._providers[name]

    def list(self):
        with self._lock:
            return tuple(sorted(self._providers))

    def capabilities(self):
        with self._lock:
            result = {}
            for name, bundle in sorted(self._providers.items()):
                # Keep top-level attention fields for report compatibility and
                # add the explicit bundle split.
                item = bundle.attention_backend.capability().as_dict()
                item["bundle_name"] = bundle.name
                item["attention_backend"] = bundle.attention_backend.name
                item["kv_kernel_backend"] = bundle.kv_kernel_backend.name
                profile = getattr(bundle.attention_backend, "admission_profile", None)
                if profile is not None:
                    item["admission_profile"] = profile.as_dict()
                item["kv_kernel_capability"] = (
                    bundle.kv_kernel_backend.capability().as_dict()
                )
                result[name] = item
            return result


def detected_architecture(device):
    device = torch.device(device)
    if device.type != "cuda":
        return "cpu"
    major, minor = torch.cuda.get_device_capability(device)
    return "sm{}{}".format(major, minor)


class PagedAttentionDispatcher:
    def __init__(
        self,
        registry,
        provider_name,
        allow_reference=False,
        prefill_provider_name="reference_paged_exact",
    ):
        self.registry = registry
        self.provider_name = str(provider_name)
        self.allow_reference = bool(allow_reference)
        self.prefill_provider_name = str(prefill_provider_name)
        prefill_bundle = self.registry.get(self.prefill_provider_name)
        try:
            primary = self.registry.get(self.provider_name)
        except KeyError:
            primary = None  # Preserve lazy rejection for a missing legacy primary.
        self._bound_profile = getattr(
            getattr(primary, "attention_backend", None), "admission_profile", None
        )
        self._phase_bundles = (primary, prefill_bundle) if self._bound_profile is not None else None
        self.last_decision = None
        self._decision_counts = {}
        self._total_calls = 0
        self._fallback_calls = 0
        self._configured_prefill_calls = 0
        self._reference_fallback_calls = 0
        self._engine_invoked = False

    def _record_decision(self):
        """Accumulate routing evidence without retaining an unbounded trace."""

        if self.last_decision is None:
            return
        decision = dict(self.last_decision)
        key = (
            decision.get("workload"),
            decision.get("selected"),
            decision.get("attention_backend"),
            decision.get("fallback_reason"),
            bool(decision.get("is_reference", False)),
            decision.get("requested"),
            decision.get("selection_mode", "direct"),
        )
        self._decision_counts[key] = self._decision_counts.get(key, 0) + 1
        self._total_calls += 1
        if decision.get("selection_mode") == "configured_prefill":
            self._configured_prefill_calls += 1
        if decision.get("fallback_reason") is not None:
            self._fallback_calls += 1
            if decision.get("is_reference", False):
                self._reference_fallback_calls += 1

    def routing_summary(self):
        """Return cumulative, JSON-safe routing counts for the runtime."""

        decisions = []
        for key, count in sorted(
            self._decision_counts.items(),
            key=lambda item: tuple(
                "" if value is None else str(value) for value in item[0]
            ),
        ):
            (
                workload,
                selected,
                attention_backend,
                fallback_reason,
                is_reference, requested, selection_mode,
            ) = key
            decisions.append(
                {
                    "workload": workload,
                    "selected": selected,
                    "requested": requested,
                    "selection_mode": selection_mode,
                    "attention_backend": attention_backend,
                    "fallback_reason": fallback_reason,
                    "is_reference": bool(is_reference),
                    "count": int(count),
                }
            )
        return {
            # v1 included explicit Native Prefill in fallback_calls.
            "schema_version": 2,
            "configured_prefill_calls": self._configured_prefill_calls,
            "legacy_fallback_calls": self._fallback_calls + self._configured_prefill_calls,
            "total_calls": int(self._total_calls),
            "fallback_calls": int(self._fallback_calls),
            "reference_fallback_calls": int(
                self._reference_fallback_calls
            ),
            "decisions": decisions,
        }

    @property
    def bundle(self):
        bundle = self.registry.get(self.provider_name)
        if self._phase_bundles is not None and bundle is not self._phase_bundles[0]:
            raise KVUnsupportedError("bound Decode provider does not match native profile")
        return bundle

    @property
    def attention_backend(self):
        return self.bundle.attention_backend

    @property
    def kv_kernel_backend(self):
        return self.bundle.kv_kernel_backend

    def validate(self, request, phase=None, workload=None):
        request.validate()
        backend = self.attention_backend
        if backend.is_reference and not self.allow_reference:
            raise KVProviderError(
                "reference provider {} rejected {}: requires allow_reference=True".format(
                    backend.name, workload or phase or "unspecified workload"
                )
            )
        architecture = detected_architecture(request.query.device)
        if getattr(backend, "admission_profile", None) is not None:
            backend.validate_profile_request(request, architecture)
        reason = backend.capability().unsupported_reason(
            request,
            architecture=architecture,
            phase=phase,
        )
        self.last_decision = {
            "requested": self.provider_name,
            "selected": self.bundle.name,
            "attention_backend": backend.name,
            "kv_kernel_backend": self.kv_kernel_backend.name,
            "architecture": architecture,
            "supported": reason is None,
            "fallback_reason": None,
            "unsupported_reason": reason,
            "is_reference": bool(backend.is_reference),
            "workload": (
                phase.value if isinstance(phase, PagedWorkload) else phase
            ),
        }
        if reason is not None:
            raise KVProviderError(
                "paged provider {} rejected request: {}".format(
                    backend.name, reason
                )
            )
        return backend

    def execute(self, request, phase=None):
        self._engine_invoked = False
        workload = classify_paged_workload(request, phase=phase)
        provider = self.attention_backend
        supported_workloads = tuple(
            getattr(provider, "workload_kinds", ())
        )
        profile = getattr(provider, "admission_profile", None)
        if profile is not self._bound_profile:
            raise KVUnsupportedError("provider does not match native profile bound at initialization")
        if profile is not None:
            if (self._phase_bundles is None or provider.is_reference
                    or provider.name != self.provider_name
                    or profile.decode_provider != self.provider_name):
                raise KVUnsupportedError("bound Decode provider does not match native profile")
            target = profile.phase_provider(workload.value)
            if target is None:
                raise KVUnsupportedError(
                    "{}: unsupported workload {}".format(provider.name, workload.value)
                )
            if self.prefill_provider_name != profile.prefill_provider or self.allow_reference:
                raise KVUnsupportedError(
                    "{}: requires explicit {} and no reference permission".format(
                        provider.name, profile.prefill_provider
                    )
                )
            use_prefill = target == profile.prefill_provider
        else:
            use_prefill = workload.value not in supported_workloads
        prepared_prefill = None
        prepared_decode = None
        if use_prefill:
            fallback_bundle = self.registry.get(self.prefill_provider_name)
            fallback = fallback_bundle.attention_backend
            if profile is not None and (
                self._phase_bundles is None or fallback_bundle is not self._phase_bundles[1]
                or type(fallback) is not GatherSDPAPrefillBackend or fallback.name != target
                or fallback.is_reference
            ):
                raise KVUnsupportedError(
                    "{}: configured prefill provider does not match native profile".format(provider.name)
                )
            if fallback.is_reference and not self.allow_reference:
                raise KVProviderError(
                    "reference provider {} rejected {}: requires allow_reference=True "
                    "for configured prefill fallback".format(
                        fallback.name, workload.value
                    )
                )
            if workload.value not in tuple(
                getattr(fallback, "workload_kinds", ())
            ):
                raise KVProviderError(
                    "configured prefill provider {} does not implement {}".format(
                        fallback.name, workload.value
                    )
                )
            request.validate()
            architecture = detected_architecture(request.query.device)
            ragged_binding = (profile is not None and
                getattr(getattr(provider,"plan",None),"max_prefill_batch_tokens",None) is not None)
            if ragged_binding:
                from .native_varlen_research import NativeVarlenResearchBackend
                if type(provider) is not NativeVarlenResearchBackend:
                    raise KVUnsupportedError("unbound ragged Prefill provider")
                provider.validate_profile_request(request,architecture,scheduled_workload=workload.value)
            elif profile is not None:
                provider.validate_profile_request(request, architecture)
            reason = fallback.capability().unsupported_reason(
                request,
                architecture=architecture,
                phase=workload.capability_phase,
            )
            if reason is not None:
                raise KVProviderError(
                    "correctness fallback {} rejected {}: {}".format(
                        fallback.name, workload.value, reason
                    )
                )
            if profile is not None:
                # Validate exact page/position values before invoking Gather computation.
                # The bound call reuses that same checked snapshot without a second readback.
                prepared_prefill = (fallback.prepare_budgeted_ragged_prefill(request,provider.prefill_workspace_bytes)
                                    if ragged_binding else fallback.prepare_exact_dense_prefill(request))
            self.last_decision = {
                "requested": self.provider_name,
                "selected": fallback_bundle.name,
                "attention_backend": fallback.name,
                "kv_kernel_backend": self.kv_kernel_backend.name,
                "architecture": architecture,
                "supported": True,
                "selection_mode": "configured_prefill" if profile is not None else "fallback",
                "fallback_reason": (
                    None if profile is not None else "{} has no {} kernel; using {} {}".format(
                        provider.name,
                        workload.value,
                        (
                            "correctness prefill fallback"
                            if fallback.is_reference
                            else "configured prefill provider"
                        ),
                        fallback.name,
                    )
                ),
                "unsupported_reason": None,
                "is_reference": bool(fallback.is_reference),
                "workload": workload.value,
            }
            provider = fallback
        else:
            provider = self.validate(
                request, phase=workload.capability_phase, workload=workload.value
            )
            self.last_decision["workload"] = workload.value
            if (getattr(provider, "prepare_route_before_dispatch", False)
                    or getattr(provider, "phase_separated_native_b2", False)):
                prepared_decode = provider.prepare_decode(request)
                native_tick, native_op = provider.decode_route(request)
                self.last_decision.update(native_tick=native_tick, native_op=native_op)
        if profile is not None:
            # Both phases were selected by the bound profile, not by retrying a failed call.
            self.last_decision["selection_mode"] = (
                "configured_prefill" if use_prefill else "native_decode"
            )
        self._engine_invoked = True
        prepared = prepared_prefill if prepared_prefill is not None else prepared_decode
        result = (prepared() if prepared is not None
                  else getattr(provider, workload.backend_method)(request))
        self._record_decision()
        return result

    def execute_device(self, request, *, phase):
        """Execute the strict device-selected Decode ABI without fallback."""

        self._engine_invoked = False
        if not isinstance(request, DevicePagedAttentionInput):
            raise TypeError("device execution requires DevicePagedAttentionInput")
        normalized_phase = (
            phase.value if isinstance(phase, PagedWorkload) else str(phase).lower()
        )
        if normalized_phase != PagedWorkload.DECODE.value:
            raise KVUnsupportedError("UNSUPPORTED_DEVICE_SELECTED_VIEW")
        if (getattr(request.batch_view, "host_query_lengths", None) is None or
                getattr(request.batch_view, "host_sequence_lengths", None) is None):
            raise ValueError("device execution requires host length metadata")
        workload = classify_paged_workload(request, phase=phase)
        if workload != PagedWorkload.DECODE:
            raise KVUnsupportedError("UNSUPPORTED_DEVICE_SELECTED_VIEW")
        provider = self.attention_backend
        if (
            provider.is_reference
            or not bool(getattr(provider, "supports_device_selected_view", False))
        ):
            raise KVUnsupportedError("UNSUPPORTED_DEVICE_SELECTED_VIEW")
        provider = self.validate(request, phase="decode")
        self.last_decision["workload"] = workload.value
        self.last_decision["selected_view"] = "device"
        self._engine_invoked = True
        result = provider.decode_device(request)
        self._record_decision()
        return result


def legacy_named_paged_backends():
    """Historical explicit aliases, not detected device types or release qualifications."""
    from ...providers.sm80.paged_attention import (
        SM80PagedAttentionBackend,
        SM80PagedKVKernelBackend,
    )
    from ...providers.sm86.paged_attention import (
        SM86PagedAttentionBackend,
        SM86PagedKVKernelBackend,
    )
    from ...providers.sm89.paged_attention import (
        SM89PagedAttentionBackend,
        SM89PagedKVKernelBackend,
    )
    from ...providers.sm90.paged_attention import (
        SM90PagedAttentionBackend,
        SM90PagedKVKernelBackend,
    )
    return (
        (SM80PagedAttentionBackend, SM80PagedKVKernelBackend),
        (SM86PagedAttentionBackend, SM86PagedKVKernelBackend),
        (SM89PagedAttentionBackend, SM89PagedKVKernelBackend),
        (SM90PagedAttentionBackend, SM90PagedKVKernelBackend),
    )


def default_paged_registry(load_cuda=True, *, native_b1_target=None):
    registry = PagedAttentionRegistry()
    registry.register(
        PagedProviderBundle(
            name="page_local_sdpa",
            attention_backend=PageLocalSDPABackend(),
            kv_kernel_backend=TorchPagedKVKernelBackend(),
        )
    )
    registry.register(
        PagedProviderBundle(
            name="reference_paged_exact",
            attention_backend=ReferencePagedExactBackend(),
            kv_kernel_backend=TorchPagedKVKernelBackend(),
        )
    )
    registry.register(
        PagedProviderBundle(
            name="gather_sdpa_prefill",
            attention_backend=GatherSDPAPrefillBackend(),
            kv_kernel_backend=TorchPagedKVKernelBackend(),
        )
    )
    registry.register(
        PagedProviderBundle(
            name="legacy_gather_sdpa_reference",
            attention_backend=LegacyGatherSDPAReferenceBackend(),
            kv_kernel_backend=TorchPagedKVKernelBackend(),
        )
    )
    if load_cuda:
        from .flash2_bf16 import Flash2PagedBF16
        registry.register(PagedProviderBundle(
            name=Flash2PagedBF16.name, attention_backend=Flash2PagedBF16(),
            kv_kernel_backend=TorchPagedKVKernelBackend()))
        try:
            from ...providers.generic_cuda.paged_attention import (
                GenericCUDAPagedAttentionBackend,
                GenericCUDAPagedKVKernelBackend,
            )

            registry.register(
                PagedProviderBundle(
                    name="generic_cuda",
                    attention_backend=GenericCUDAPagedAttentionBackend(),
                    kv_kernel_backend=GenericCUDAPagedKVKernelBackend(),
                )
            )
            from .native_flash_sdpa import (
                NATIVE_FLASH_SDPA_PROFILES, NativeFlashSDPADecodeBackend,
                NativeFlashSDPAMHADecodeBackend,
            )
            from .native_flash_sdpa_b2 import NativeFlashSDPAB2DecodeBackend, NativeFlashSDPAMHASerialRowsBackend
            from .native_flash_sdpa_b4_short import NativeFlashSDPAB4ShortBackend
            from .native_flash_sdpa_b2_2k import NativeFlashSDPAB2_2KDecodeBackend
            from .native_flash_sdpa_b2_2k_serial import NativeFlashSDPAB2_2KSerialAttentionBackend
            for profile in (*NATIVE_FLASH_SDPA_PROFILES.values(),
                            NativeFlashSDPAB2DecodeBackend, NativeFlashSDPAB4ShortBackend, NativeFlashSDPAMHASerialRowsBackend,
                            NativeFlashSDPAB2_2KDecodeBackend, NativeFlashSDPAB2_2KSerialAttentionBackend):
                registry.register(PagedProviderBundle(
                    name=profile.name,
                    attention_backend=(
                        profile(experimental_target=native_b1_target)
                        if profile in (NativeFlashSDPADecodeBackend, NativeFlashSDPAMHADecodeBackend)
                        else profile()
                    ),
                    kv_kernel_backend=GenericCUDAPagedKVKernelBackend(),
                ))
            for attention_type, kv_kernel_type in legacy_named_paged_backends():
                name = attention_type.name
                registry.register(
                    PagedProviderBundle(
                        name=name,
                        attention_backend=attention_type(),
                        kv_kernel_backend=kv_kernel_type(),
                    )
                )
        except ImportError:
            # Registration absence is visible through list/capability and is
            # never converted into a reference fallback.
            pass
    return registry
