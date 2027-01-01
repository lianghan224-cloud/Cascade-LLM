"""Runtime-only backend plan. Existing storage ABI and provider gates remain authoritative."""
from dataclasses import dataclass, field, replace
from collections.abc import Mapping

from .entry_binding import ExecutionBinding
from .model_registry import resolve_model
from .timing import config_fingerprint

_PLAN_AUTHORITY = object()


def _fingerprint(config):
    serialize = getattr(config, "to_dict", None)
    return config_fingerprint(dict(config) if isinstance(config, Mapping)
                              else serialize() if callable(serialize) else vars(config))


@dataclass(frozen=True)
class BackendPlan:
    binding: ExecutionBinding
    config_sha256: str
    device: str | None = None
    plan_only: bool = False
    linear: object = field(default=None, repr=False, compare=False)
    service: object = field(default=None, repr=False, compare=False)
    _execution_plan: object = field(default=None, repr=False, compare=False)
    _storage_fingerprint: str | None = field(default=None, repr=False)
    _factory_descriptor: object = field(default=None, repr=False)
    _executor_factory: object = field(default=None, repr=False, compare=False)
    _admission: object = field(default=None, repr=False, compare=False)

    @property
    def spec(self):
        return self.binding.spec

    @property
    def route(self):
        return self.binding.route

    @property
    def executor(self):
        return self.binding.executor

    @property
    def prefill(self):
        return self.binding.prefill if self.service is None else self.service.prefill

    @property
    def decode(self):
        return self.binding.decode if self.service is None else self.service.decode

    @property
    def width(self):
        return self.binding.width

    def require(self):
        self.binding.require()
        if not callable(self._admission) or self._admission(self) is not _PLAN_AUTHORITY:
            raise ValueError("modified or unregistered backend plan is not supported")
        if (_fingerprint(self.spec.config) != self.config_sha256
                or resolve_model(self.spec.config).family is not self.spec.family):
            raise ValueError("backend plan model config or registration changed")
        if self.service is not None:
            self.service.check_registered_route()
        return self

    def factory(self):
        self.require()
        from .entry_binding import _FACTORIES
        if _FACTORIES.get(self.executor) != self._factory_descriptor:
            raise ValueError("registered executor changed after backend resolution")
        factory = self.binding.factory()
        if self._executor_factory is not None and factory is not self._executor_factory:
            raise ValueError("registered executor object changed after backend resolution")
        return factory

    def require_config(self, config):
        self.require()
        if (resolve_model(config).family is not self.spec.family
                or _fingerprint(config) != self.config_sha256):
            raise ValueError("backend plan does not describe this model config")
        return self

    def policy(self, config, **options):
        self.require_config(config)
        return self.binding.policy(config, **options)

    def legacy_rank_factory(self, config, *, device, numerics):
        """Construct only the registered rank path and retain exact live identity."""
        self.require_config(config)
        self._check_device(device)
        family = self.spec.family
        expected = "aligned" if numerics == "aligned_bf16" else family.route
        if (self.plan_only or self.binding.task != "serve" or self.route != family.route
                or family.serve_assembly != "dense_rank" or self.executor != expected
                or (numerics == "aligned_bf16" and not family.allow_aligned)):
            raise ValueError("no registered legacy Dense rank assembly for this model and plan")
        return self.factory()

    def with_linear(self, execution_plan, selection, *, device,
                    prefill_m_values, decode_m_values=(1,), **phase_constraints):
        """Validate the existing sidecar on the exact plan and selected device."""
        self.require()
        if self.plan_only:
            raise ValueError("offline backend plan cannot qualify a live device")
        actual_device = _concrete_device(device)
        self._check_device(actual_device)
        from .backend_capability import build_backend_phase_plan
        phase = build_backend_phase_plan(
            execution_plan, selection, device=actual_device,
            prefill_m_values=prefill_m_values, decode_m_values=decode_m_values,
            **phase_constraints,
        )
        return _seal(replace(self, device=actual_device, linear=phase, _execution_plan=execution_plan,
                             _storage_fingerprint=config_fingerprint(execution_plan.as_dict())))

    def _check_device(self, device):
        if self.device is not None:
            requested, actual = self.device, str(device)
            if requested != actual and not (requested == "cuda" and actual.startswith("cuda:")):
                raise ValueError("backend plan device differs from execution device")

    def linear_for(self, execution_plan, *, device):
        self.require()
        self._check_device(_concrete_device(device))
        if (self.linear is None or execution_plan is not self._execution_plan
                or config_fingerprint(execution_plan.as_dict()) != self._storage_fingerprint):
            raise ValueError("backend plan storage plan changed after qualification")
        return self.linear

    def with_hybrid_budget(self, budget):
        """Bind an explicit hybrid group research factory to its checked resource envelope."""
        from .research_entry import matches_group_budget
        from .benchmarking import comparison_fingerprint
        self.require()
        if (not matches_group_budget(self.binding.task, budget)
                or budget.config_identity != comparison_fingerprint(self.spec.config)
                or not budget.group_budget() or budget.max_batch_requests != self.width):
            raise ValueError("hybrid backend plan scope or budget does not match")
        return _seal(replace(self,_execution_plan=budget,
                             _storage_fingerprint=comparison_fingerprint(budget.as_dict())))

    def require_hybrid_budget(self, config, budget, device):
        from .benchmarking import comparison_fingerprint
        from .research_entry import matches_group_budget
        self.require_config(config)
        self._check_device(device)
        if (not matches_group_budget(self.binding.task, budget) or self.plan_only or self._execution_plan is not budget
                or self._storage_fingerprint != comparison_fingerprint(budget.as_dict())):
            raise ValueError("live hybrid group requires its exact resource-bound backend plan")

    def with_phased_service(self, registry, *, prefill, decode, research_plan=None):
        """Reuse the existing exact registry/provider and model qualification."""
        self.require()
        if (self.binding.task != "serve" or not self.spec.family.phased_route
                or self.binding.route == "metadata"):
            raise ValueError("phased service requires a serve binding")
        if ((self.binding.prefill is not None and self.binding.prefill != prefill)
                or (self.binding.decode is not None and self.binding.decode != decode)):
            raise ValueError("phased service differs from requested routes")
        from .batch_service_plan import resolve_phased_batch_service
        if research_plan is None:
            service = resolve_phased_batch_service(registry, decode=decode, prefill=prefill)
        else:
            from .research_entry import trusted_batch_research_plan
            if not trusted_batch_research_plan(research_plan):
                raise ValueError("invalid phased research scope")
            self._check_device("cuda:{}".format(research_plan.device_index))
            service = resolve_phased_batch_service(registry, decode=decode, prefill=prefill,
                                                   research_plan=research_plan)
        if self.width is not None and self.width not in service.capability.decode_widths:
            raise ValueError("backend plan width is not supported by the phased service")
        return _seal(replace(self, service=service))

    def qualify_service_model(self, config, *, device, expected_adapter_type=None):
        self.require()
        self._check_device(device)
        if (self.service is None or resolve_model(config).family is not self.spec.family
                or _fingerprint(config) != self.config_sha256):
            raise ValueError("backend plan does not describe this phased service model")
        if self.service._research_plan is not None:
            return self.service.qualify_model(config, device=device, expected_adapter_type=expected_adapter_type,
                                              _live_research=not self.plan_only)
        return self.service.qualify_model(config, device=device,
                                          expected_adapter_type=expected_adapter_type)

    def as_dict(self):
        """A diagnostic summary only, never an admission credential."""
        b = self.binding
        return {"task": b.task, "model_type": b.spec.model_type,
                "executor": b.executor, "route": b.route,
                "prefill": self.prefill, "decode": self.decode, "width": b.width,
                "device": self.device, "config_sha256": self.config_sha256,
                "constraints": list(b.constraints), "reason": b.reason,
                "hardware_status": "UNVERIFIED", "plan_only": self.plan_only,
                "linear": None if self.linear is None else self.linear.as_dict(),
                "attention_workspace_bytes": None if self.service is None else self.service.attention_workspace_bytes,
                "attention_execution": (None if self.service is None or self.service.capability.execution is None
                                        else self.service.capability.execution.report())}


def _seal(plan):
    """Tie each derived receipt to the exact validated live objects and scope.

    Only resolution and the two validating with_* operations mint a receipt.
    Like the scheduler's binding this catches accidental in-process substitution;
    it is not a security boundary against arbitrary trusted Python.
    """
    identities = (plan.binding, plan.linear, plan.service, plan._execution_plan,
                  plan._executor_factory)
    facts = (plan.config_sha256, plan.device, plan.plan_only, plan._storage_fingerprint,
             plan._factory_descriptor)
    def verify(other):
        observed = (other.binding, other.linear, other.service, other._execution_plan,
                    other._executor_factory)
        if (all(left is right for left, right in zip(identities, observed))
                and type(other.plan_only) is bool
                and facts == (other.config_sha256, other.device, other.plan_only,
                              other._storage_fingerprint, other._factory_descriptor)):
            return _PLAN_AUTHORITY
        return None
    return replace(plan, _admission=verify)


def _concrete_device(device):
    if str(device) != "cuda":
        return str(device)
    # Only live linear qualification resolves the current ordinal.
    import torch
    return "cuda:{}".format(torch.cuda.current_device())


def resolve_backend_plan(model, task, *, device=None, plan_only=False, **options):
    """Resolve common entry without allocation or device probing."""
    from .entry_binding import decide_entry, _FACTORIES
    binding = decide_entry(model, task, device=device, plan_only=plan_only, **options)
    if (not binding.reason and task in ("run", "serve") and not options.get("phased")
            and binding.route not in ("metadata", "cpu_reference")
            and (binding.prefill is not None or binding.decode is not None)):
        from .attention.paged import default_paged_registry
        registered = default_paged_registry().list()
        unknown = [name for name in (binding.prefill, binding.decode)
                   if name is not None and name not in registered]
        if unknown:
            binding = replace(binding, reason="unknown explicit Attention provider: {}".format(unknown))
    descriptor = _FACTORIES.get(binding.executor)
    factory = (binding.factory() if descriptor is not None and not binding.reason
               and not plan_only else None)
    return _seal(BackendPlan(binding, _fingerprint(binding.spec.config),
                             None if device is None else str(device), plan_only,
                             _factory_descriptor=descriptor, _executor_factory=factory))
