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
        dense_decode_bytes=0,
    ):
        self.registry = registry
        self.provider_name = str(provider_name)
        self.allow_reference = bool(allow_reference)
        self.prefill_provider_name = str(prefill_provider_name)
        if type(dense_decode_bytes) is not int or dense_decode_bytes < 0:
            raise ValueError("invalid requestwise SDPA reservation")
        self._dense_decode_bytes = dense_decode_bytes
        prefill_bundle = self.registry.get(self.prefill_provider_name)
        if dense_decode_bytes and (self.provider_name != "generic_cuda"
                or self.prefill_provider_name != GatherSDPAPrefillBackend.name
                or type(prefill_bundle.attention_backend) is not GatherSDPAPrefillBackend):
            raise KVUnsupportedError("dense SDPA reservation requires the generic CUDA and Gather pair")
        self._dense_gather = prefill_bundle.attention_backend if dense_decode_bytes else None
        try:
            primary = self.registry.get(self.provider_name)
        except KeyError:
            primary = None  # Preserve lazy rejection for a missing legacy primary.
        if dense_decode_bytes:
            from ...providers.generic_cuda.paged_attention import (
                GenericCUDAPagedAttentionBackend, GenericCUDAPagedKVKernelBackend,
            )
            if (primary is None or type(primary.attention_backend) is not GenericCUDAPagedAttentionBackend
                    or type(primary.kv_kernel_backend) is not GenericCUDAPagedKVKernelBackend):
                raise KVUnsupportedError("unregistered dense CUDA implementation")
        self._dense_primary = primary if dense_decode_bytes else None
        self._dense_prefill = prefill_bundle if dense_decode_bytes else None
        self._bound_profile = getattr(
            getattr(primary, "attention_backend", None), "admission_profile", None
        )
        self._phase_bundles = (primary, prefill_bundle) if self._bound_profile is not None else None
        self._explicit_phase = (self._bound_profile is not None and
                                getattr(getattr(primary.attention_backend, "plan", None),
                                        "max_prefill_batch_tokens", None) is not None)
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
        # A suffix may use packed Flash, an ordinary lower-right bias, or
        # one unmasked row. Keep these distinct, never key by token counts.
        suffix = decision.get("selection_mode") == "budgeted_dense_suffix"
        key = (
            decision.get("workload"),
            decision.get("selected"),
            decision.get("attention_backend"),
            decision.get("fallback_reason"),
            bool(decision.get("is_reference", False)),
            decision.get("requested"),
            decision.get("selection_mode", "direct"),
            decision.get("native_op") if suffix else None,
            decision.get("position_bias") if suffix else None,
            decision.get("suffix_reason") if suffix else None,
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
            key=lambda item: ["" if value is None else str(value) for value in item[0]],
        ):
            (
                workload,
                selected,
                attention_backend,
                fallback_reason,
                is_reference, requested, selection_mode, native_op, bias, reason,
            ) = key
            decisions.append(
                {
                    "workload": workload,
                    "selected": selected,
                    "requested": requested,
                    "selection_mode": selection_mode,
                    **(dict(native_op=native_op, position_bias=bias, suffix_reason=reason)
                       if selection_mode == "budgeted_dense_suffix" else {}),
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

    def require_phase(self, phase):
        # A terminal Q1 chunk and Decode have identical shapes. Legacy bindings
        # without suffix support retain shape-based classification.
        if self._explicit_phase and phase is None:
            raise KVUnsupportedError("ragged Native requires an explicit scheduled phase")

    def execute(self, request, phase=None):
        self._engine_invoked = False
        self.require_phase(phase)
        workload = classify_paged_workload(request, phase=phase)
        provider = self.attention_backend
        if self._dense_decode_bytes:
            if (self.bundle is not self._dense_primary
                    or self.registry.get(self.prefill_provider_name) is not self._dense_prefill
                    or self._dense_gather is not self._dense_prefill.attention_backend):
                raise KVUnsupportedError("invalid single-owner dense SDPA binding")
            self._dense_gather.require_dense_owner(request)
        execution = getattr(getattr(provider, "plan", None), "execution", None)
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
        continuation = self._dense_decode_bytes and workload != PagedWorkload.FULL_PREFILL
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
            ragged_binding = self._explicit_phase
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
                if execution is None:
                    prepared_prefill = fallback.prepare_exact_dense_prefill(request)
                else:
                    # Preserve the original Varlen Prefill receipt format.
                    prepared_prefill = fallback.prepare_budgeted_dense(
                        request, provider.prefill_workspace_bytes, phase="prefill",
                        execution=execution if (execution.requestwise_decode
                                                or execution.attention_mode == "bucketed_sdpa") else None)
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
            if not continuation and (getattr(provider, "prepare_route_before_dispatch", False)
                    or getattr(provider, "phase_separated_native_b2", False)):
                prepared_decode = provider.prepare_decode(request)
                native_tick, native_op = provider.decode_route(request)
                self.last_decision.update(native_tick=native_tick, native_op=native_op)
        if continuation:
            # The classification and primary capability checks still apply.
            # After KV admission use one bounded requestwise operator for all
            # continuation lengths, including a scheduled one-token prompt tail.
            gather = self._dense_gather
            if (profile is not None or self.attention_backend.name != "generic_cuda"
                    or self.attention_backend.is_reference
                    or type(gather) is not GatherSDPAPrefillBackend or gather.is_reference):
                raise KVUnsupportedError("invalid single-owner dense SDPA binding")
            actual_phase = workload.capability_phase
            invoke = gather.prepare_continuation(request, self._dense_decode_bytes, phase=actual_phase)
            packed_suffix = invoke.packed
            if actual_phase == "prefill":
                prepared_prefill = invoke
            else:
                prepared_decode = invoke
            self.last_decision.update(
                selected=gather.name, attention_backend=gather.name,
                selection_mode=("budgeted_dense_decode" if actual_phase == "decode" else "budgeted_dense_suffix"),
                native_op="scaled_dot_product_attention", reserved_bytes=self._dense_decode_bytes)
            if packed_suffix is not None:
                from .native_varlen_abi import VARLEN_OP
                self.last_decision.update(native_op=VARLEN_OP, packed=packed_suffix.receipt)
            elif invoke.reason is not None:
                self.last_decision["suffix_reason"] = invoke.reason
        if profile is not None:
            # Both phases were selected by the bound profile, not by retrying a failed call.
            self.last_decision["selection_mode"] = (
                "configured_prefill" if use_prefill else "native_decode"
            )
        self._engine_invoked = True
        prepared = prepared_prefill if prepared_prefill is not None else prepared_decode
        result = (prepared() if prepared is not None
                  else getattr(provider, workload.backend_method)(request))
        if continuation:
            info = result.provider_metrics
            used = info.get("workspace_bytes")
            expected_bias = "causal_lower_right" if request.query.shape[0] > 1 else None
            if packed_suffix is not None:
                expected_bias = "varlen_lower_right"
                if (info.get("native_op") != VARLEN_OP or info.get("packed") != packed_suffix.receipt):
                    raise KVUnsupportedError("unexpected causal Flash operands")
            if info.get("position_bias") != expected_bias:
                raise KVUnsupportedError("unexpected continuation causal bias")
            self.last_decision["position_bias"] = expected_bias
            if (info.get("provider") != self._dense_gather.name or info.get("phase") != actual_phase
                    or type(used) is not int or not 0 < used <= self._dense_decode_bytes):
                raise KVUnsupportedError("dense continuation operator or reservation changed")
        if getattr(execution, "attention_mode", None) == "bucketed_sdpa":
            from .bucketed_sdpa import (BUCKETED_TICK, SDPA_OP, VARLEN_OP, operator_identity,
                                        plan_buckets, variable_suffix)
            metrics = result.provider_metrics
            widths = metrics.get("attention_batch_sizes")
            expected_phase = "prefill" if use_prefill else "decode"
            expected_op = SDPA_OP
            if use_prefill and execution.lower_right_prefill:
                batch = request.batch_view
                buckets = plan_buckets(batch.host_query_lengths, batch.host_sequence_lengths, phase=expected_phase)
                expected_op = operator_identity([VARLEN_OP if variable_suffix(b) else SDPA_OP for b in buckets])
                if widths != tuple(len(b.indices) for b in buckets):
                    raise KVUnsupportedError("bucketed Prefill owner partition changed")
            limit = execution.prefill_required_bytes if use_prefill else execution.decode_required_bytes
            if not (type(widths) is tuple and widths and all(type(w) is int and w > 0 for w in widths)
                    and sum(widths) == request.batch_view.batch_size
                    and metrics.get("attention_batch_size") == max(widths)
                    and metrics.get("attention_operator_calls") == len(widths)
                    and metrics.get("native_tick") == BUCKETED_TICK and metrics.get("native_op") == expected_op
                    and metrics.get("provider") == provider.name and metrics.get("phase") == expected_phase
                    and type(metrics.get("workspace_bytes")) is int and 0 < metrics["workspace_bytes"] <= limit):
                raise KVUnsupportedError("bucketed attention operator or reservation changed")
            self.last_decision.update(native_tick=BUCKETED_TICK, native_op=expected_op,
                                      attention_batch_sizes=widths)
        self._record_decision()
        return result

    def execute_device(self, request, *, phase):
        """Execute the strict device-selected Decode ABI without fallback."""

        self._engine_invoked = False
        if self._dense_decode_bytes:
            raise KVUnsupportedError("budgeted dense SDPA conflicts with device page selection")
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
