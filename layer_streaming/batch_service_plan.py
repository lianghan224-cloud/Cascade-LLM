"""Construction of an explicitly selected, already registered phased service."""

from dataclasses import dataclass, field

import torch

from .adapter import adapter_for_config

from .attention.paged.dispatcher import PagedAttentionDispatcher
from .batch_schedule import BatchScheduleCapability
from .batch_schedule_compat import (
    _project_batch_capability,
    _registered_route_backends,
    bind_trusted_batch_schedule,
)
from .timing import config_fingerprint

_MODEL_BINDING_AUTHORITY = object()


@dataclass(frozen=True)
class DenseBatchNumerics:
    """Model-owned Dense executor and vocabulary layout; not a width implementation."""

    executor_type: type
    stream_lm_head: bool
    linear_backend: str | None = None


@dataclass(frozen=True)
class BatchServiceModel:
    """Numeric facts from a qualified model adapter, not a user declaration."""

    geometry: tuple[int, int, int]
    dtype: str
    # Optional narrower model qualification; the provider's physical limits
    # still apply. New model adapters never set scheduler widths themselves.
    decode_providers: tuple[str, ...] = ()
    dense_numerics: DenseBatchNumerics | None = None


def research_dense_facts(config, geometry, numerics, *, qk_norm, cpu_pipeline=False):
    """Bounded common Dense ABI for experiments, independent of checkpoint size."""
    from .model_contracts import value
    from .model_registry import check_dense_execution, resolve_model
    from .attention.paged.native_varlen_research import DECODE_PROFILES
    from .specs import normalize_dtype
    spec = resolve_model(config)
    check_dense_execution(spec, geometry, numerics.executor_type)
    layers = spec.layers
    g = geometry
    from math import isfinite
    expected_heads = (g.num_attention_heads, g.num_key_value_heads, g.head_dim)
    if not all(isfinite(x) and x > 0 for x in (g.rope_theta, g.rms_norm_eps)):
        raise ValueError("research Dense requires finite positive RoPE theta and RMSNorm epsilon")
    if (len(layers) != g.num_hidden_layers or not all(
            (layer.heads.query_heads, layer.heads.key_value_heads, layer.heads.head_dim) == expected_heads
            and layer.qk_norm == qk_norm and layer.rope == "rotary" and layer.residual == "residual_add"
            for layer in layers)):
        raise ValueError("registered layer semantics conflict with Dense executor or head geometry")
    if (not layers or not all(layer.attention in ("mha", "gqa") and layer.ffn == "dense"
                              and layer.state_kinds == ("paged_kv",) for layer in layers)
            or normalize_dtype(value(config, "torch_dtype")) != "bfloat16"
            or value(config, "quantization_config") is not None or (g.tie_word_embeddings and not cpu_pipeline)
            or g.hidden_act != "silu" or g.head_dim % 2 or g.num_attention_heads % g.num_key_value_heads
            or any(value(config, k) for k in ("attention_bias","mlp_bias",
                    "attention_dropout","attn_logit_softcapping","final_logit_softcapping"))
            or value(config, "use_cache", True) is not True or value(config, "pretraining_tp", 1) != 1
            or value(config, "partial_rotary_factor", 1.0) != 1.0):
        raise ValueError("dynamic research path requires supported untied BF16 dense attention semantics")
    return BatchServiceModel((g.num_attention_heads, g.num_key_value_heads, g.head_dim), "bf16",
                             (*DECODE_PROFILES, *spec.family.dense_research_providers), numerics)


@dataclass(frozen=True)
class _PhasedBatchService:
    capability: BatchScheduleCapability
    decode_workspace_bytes: int
    prefill_workspace_bytes: int
    registry: object = field(repr=False, compare=False)
    _route: tuple = field(repr=False, compare=False)
    _profile: object = field(repr=False, compare=False)

    _research_plan: object = field(default=None, repr=False, compare=False)

    @property
    def decode(self):
        return self.capability.phase_routes[1][1]

    @property
    def prefill(self):
        return self.capability.phase_routes[0][1]

    @property
    def attention_workspace_bytes(self):
        execution = self.capability.execution
        if execution is not None:
            if (self.prefill_workspace_bytes != execution.prefill_required_bytes
                    or self.decode_workspace_bytes != execution.decode_reserved_bytes):
                raise ValueError("phase workspace reservations differ from the execution plan")
            return execution.total_reserved_bytes
        return self.prefill_workspace_bytes + self.decode_workspace_bytes

    @property
    def min_pages(self):
        cap = self.capability
        if cap.dynamic_width:
            # No guarantee all owners can reserve maximum context simultaneously:
            # each real request is charged in BatchScheduler.submit/admit.
            return 1
        return max(cap.min_usable_pages, cap.decode_widths[-1] * (
            (cap.reservation_tokens + cap.page_size - 1) // cap.page_size))

    def qualify_model(self, config, *, device, expected_adapter_type=None, _live_research=False):
        """Resolve an in-process adapter, not an object or name asserted by a caller."""
        assigned = torch.device(device)
        if assigned.type != "cuda" or assigned.index is None:
            raise ValueError("phased batch service needs an explicit CUDA ordinal")
        if self._research_plan is not None:
            self.check_registered_route()
            self._research_plan.check_ordinal(assigned)
            if _live_research:
                self._research_plan.check_device(assigned)
        before = _config_signature(config)
        adapter = adapter_for_config(config)
        if expected_adapter_type is not None and type(adapter) is not expected_adapter_type:
            raise ValueError("resolved model adapter is not admitted by this service entry point")
        facts = self._model_facts(adapter, config)
        if _config_signature(config) != before:
            raise ValueError("model config changed during phased batch qualification")

        def verify_identity(receipt):
            if (receipt._service is self and receipt.adapter is adapter and receipt._config is config
                    and receipt._facts is facts and receipt._signature == before and receipt.device == assigned):
                return _MODEL_BINDING_AUTHORITY
            return None

        return _QualifiedModel(self, adapter, config, facts, before, assigned, verify_identity)

    def check_registered_route(self, dispatcher=None):
        """Recheck registration before allocating; live binding supplies its actual dispatcher."""
        if self._research_plan is not None:
            self._research_plan.verify_registry(self.registry, self.decode, self.prefill)
            if self.capability.execution is not getattr(self._research_plan, "execution", None):
                raise ValueError("service execution declaration changed after registration")
        try:
            if dispatcher is None:
                dispatcher = PagedAttentionDispatcher(
                    self.registry, self.decode, allow_reference=False, prefill_provider_name=self.prefill,
                )
            if (dispatcher.registry is not self.registry or dispatcher.provider_name != self.decode
                    or dispatcher.prefill_provider_name != self.prefill or dispatcher.allow_reference is not False):
                raise ValueError("live phased batch service did not use its registered construction plan")
            backend = dispatcher.attention_backend
            if (getattr(backend, "admission_profile", None) is not self._profile
                    or backend.workspace_bytes != self.decode_workspace_bytes
                    or getattr(backend, "prefill_workspace_bytes", 0) != self.prefill_workspace_bytes):
                raise ValueError("live phased batch service did not use its registered construction plan")
            route = _registered_route_backends(dispatcher, self.capability)
        except KeyError as error:
            raise ValueError("phased batch provider disappeared after construction") from error
        if any(expected is not actual for expected, actual in zip(self._route, route, strict=True)):
            raise ValueError("live phased batch provider changed after construction")

    def _model_facts(self, adapter, config):
        declare = getattr(adapter, ("declare_research_batch_model" if self.capability.dynamic_width
                                    else "declare_phased_batch_model"), None)
        validate_executor = getattr(adapter, "validate_phased_batch_executor", None)
        if not callable(declare) or not callable(validate_executor):
            raise ValueError("resolved model adapter has no phased batch service qualification")
        model = declare(config)
        implementation = getattr(adapter, "dense_math", None)
        if implementation is not None:
            window = implementation.causal_window(config)
            if window is not None and self.capability.reservation_tokens > window:
                raise ValueError("Native attention context exceeds the configured causal window")
        if self.capability.dynamic_width:
            from .model_contracts import value
            ceiling = value(config, "max_position_embeddings")
            if type(ceiling) is not int or self.capability.reservation_tokens > ceiling:
                raise ValueError("dynamic research context exceeds the model position range")
        if (type(model) is not BatchServiceModel
                or type(model.geometry) is not tuple or len(model.geometry) != 3
                or any(type(n) is not int or n < 1 for n in model.geometry)
                or model.geometry != self._profile.geometry
                or type(model.dtype) is not str or model.dtype != self._profile.dtype):
            raise ValueError("model adapter geometry or dtype does not match the registered phased provider")
        if (type(model.decode_providers) is not tuple
                or any(type(name) is not str or not name for name in model.decode_providers)
                or (model.dense_numerics is not None and not model.decode_providers)
                or (model.decode_providers and self.decode not in model.decode_providers)):
            raise ValueError("model adapter has not qualified this phased Decode provider")
        return model


def _config_signature(config):
    if isinstance(config, dict):
        return config_fingerprint(config)
    serialize = getattr(config, "to_dict", None)
    return config_fingerprint(serialize() if callable(serialize) else vars(config))


@dataclass(frozen=True)
class _QualifiedModel:
    _service: _PhasedBatchService = field(repr=False)
    adapter: object = field(repr=False, compare=False)
    _config: object = field(repr=False, compare=False)
    _facts: BatchServiceModel
    _signature: str = field(repr=False)
    device: torch.device
    _verify_identity: object = field(repr=False, compare=False)

    def _verify_receipt(self):
        if (self._verify_identity(self) is not _MODEL_BINDING_AUTHORITY
                or _config_signature(self._config) != self._signature
                or self._service._model_facts(self.adapter, self._config) != self._facts):
            raise ValueError("phased batch model changed after qualification")

    @property
    def dense_numerics(self):
        self._verify_receipt()
        numerics = self._facts.dense_numerics
        if (type(numerics) is not DenseBatchNumerics or not isinstance(numerics.executor_type, type)
                or type(numerics.stream_lm_head) is not bool
                or (numerics.linear_backend is not None and type(numerics.linear_backend) is not str)):
            raise ValueError("model adapter did not declare Dense streaming numerics")
        return numerics

    def bind(self, kv_runtime, executor, model_runtime):
        """Check identity/geometry before the existing Step 2 binder admits work.

        Like the Step 2 seal this protects against miswired in-process objects,
        not arbitrary Python running with access to these private internals.
        """
        service = self._service
        self._verify_receipt()
        if service._research_plan is not None:
            service._research_plan.check_device(kv_runtime.device)
        self.adapter.validate_phased_batch_executor(
            self._config, executor, device=self.device, kv_runtime=kv_runtime,
        )
        if _config_signature(self._config) != self._signature:
            raise ValueError("phased batch model changed after qualification")
        pool = kv_runtime.page_pool
        if (kv_runtime.device != self.device or getattr(model_runtime, "device", None) != self.device
                or kv_runtime.policy.dtype.value != self._facts.dtype or kv_runtime.dtype != torch.bfloat16
                or (kv_runtime.num_query_heads, kv_runtime.num_kv_heads, kv_runtime.head_dim) != self._facts.geometry
                or kv_runtime.page_size != service.capability.page_size
                or pool.page_count - pool.reserved_free_pages < service.min_pages):
            raise ValueError("live phased batch device, numeric geometry or usable page capacity changed")
        service.check_registered_route(kv_runtime.dispatcher)
        if service._research_plan is None:
            return bind_trusted_batch_schedule(kv_runtime, executor, model_runtime, capability=service.capability)
        seal = _ResearchBatchSeal(service._research_plan, kv_runtime, executor, model_runtime,
                                  _MODEL_BINDING_AUTHORITY)
        return bind_trusted_batch_schedule(kv_runtime, executor, model_runtime,
                                           capability=service.capability, _research_seal=seal)


@dataclass(frozen=True)
class _ResearchBatchSeal:
    plan: object
    kv: object
    executor: object
    model: object
    authority: object

    def matches(self, plan, kv, executor, model):
        return (self.authority is _MODEL_BINDING_AUTHORITY and self.plan is plan
                and self.kv is kv and self.executor is executor and self.model is model)



def resolve_phased_batch_service(registry, *, decode, prefill, research_plan=None):
    """Pure on an existing registry: no extension load, allocation or device check."""
    if type(decode) is not str or type(prefill) is not str:
        raise ValueError("phased batch providers must be explicitly selected")
    try:
        dispatcher = PagedAttentionDispatcher(registry, decode, allow_reference=False, prefill_provider_name=prefill)
        capability = _project_batch_capability(
            dispatcher.attention_backend, dispatcher.provider_name,
            prefill_name=dispatcher.prefill_provider_name, allow_reference=dispatcher.allow_reference,
        )
    except KeyError as error:
        raise ValueError("explicit phased batch provider is not registered") from error
    if capability is None:
        raise ValueError("selected Decode provider has no qualified phased batch schedule")
    route = _registered_route_backends(dispatcher, capability)
    backend, prefill_backend, kernel = route
    profile = backend.admission_profile
    decode_cap, prefill_cap, kernel_cap = backend.capability(), prefill_backend.capability(), kernel.capability()
    prefill_workspace = getattr(backend, "prefill_workspace_bytes", 0)
    q_heads, kv_heads, _ = profile.geometry
    head_mode = ("supports_mha" if q_heads == kv_heads else
                 "supports_mqa" if kv_heads == 1 else "supports_gqa")
    scope = getattr(backend, "_research_scope", None)
    from .attention_target import LEGACY_SM
    expected_sm = LEGACY_SM
    if research_plan is not None:
        from .research_entry import trusted_batch_research_plan
        if not trusted_batch_research_plan(research_plan) or scope is None:
            raise ValueError("an exact scoped Native batch research provider is required")
        research_plan.verify_registry(registry, decode, prefill)
        expected_sm = research_plan.target.sm
    elif scope is not None or getattr(registry, "_native_batch_research_identity", None) is not None:
        raise ValueError("research providers cannot use the production qualification route")
    if (profile.architecture != expected_sm or profile.dtype != "bf16" or profile.kv_layout != "contiguous_hnd"
            or profile.geometry != backend.geometry or profile.page_size != capability.page_size
            or not isinstance(profile.operand_layout, str) or not profile.operand_layout
            or type(profile.workspace_bytes) is not int or profile.workspace_bytes <= 0
            or profile.workspace_bytes != backend.workspace_bytes
            or type(prefill_workspace) is not int or prefill_workspace < 0
            or (not capability.dynamic_width and (prefill_workspace > 0) != (capability.min_usable_pages > 0))
            or (capability.dynamic_width and prefill_workspace <= 0)
            or backend.is_reference or prefill_backend.is_reference
            or not decode_cap.supports_decode or not prefill_cap.supports_prefill
            or any(not getattr(cap, head_mode) or not cap.supports_partial_tail
                   for cap in (decode_cap, prefill_cap))
            or any(profile.architecture not in cap.architectures or profile.dtype not in cap.dtypes
                   or profile.page_size not in cap.page_sizes
                   or (cap.head_dims and profile.geometry[-1] not in cap.head_dims)
                   for cap in (decode_cap, prefill_cap, kernel_cap))):
        raise ValueError("registered phased batch numeric or workspace contract is incompatible")
    return _PhasedBatchService(capability, profile.workspace_bytes, prefill_workspace, registry, route, profile, research_plan)
