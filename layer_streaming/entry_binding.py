"""Resolve a public task before loading weights or initializing devices.

A binding selects an assembly, not a qualification. Device/shape/budget gates in the
selected assembly still apply. Explicit phased services must bind their registered
provider and actual model; an external adapter is never a fallback dense executor.
"""
from dataclasses import dataclass, field
from importlib import import_module

from .model_registry import ModelSpec, builtin_families, require_entry, resolve_model
from .research_entry import PRIVATE_PROTOCOLS


_ALIGNED = ("layer_streaming.aligned_bf16", "AlignedLlamaBF16")
_CPU_REF = ("layer_streaming.cpu_reference", "run_cpu_reference")
_ENTRY_AUTHORITY = object()

_FACTORIES = {
    **{family.route: family.executor_factory for family in builtin_families()
       if family.executor_factory is not None},
    "aligned": _ALIGNED,
    **{key: descriptor for profile in PRIVATE_PROTOCOLS.values() for _, key, descriptor in profile.devices},
    "cpu_reference": _CPU_REF,
}



@dataclass(frozen=True)
class ExecutionBinding:
    spec: ModelSpec
    task: str
    route: str
    executor: str
    prefill: object
    decode: object
    width: object
    constraints: tuple
    reason: str = ""
    _descriptor: tuple | None = field(default=None, repr=False, compare=False)
    _admission: object = field(default=None, repr=False, compare=False)

    def require(self):
        if self.reason:
            raise ValueError(self.reason)
        if not callable(self._admission) or self._admission(self) is not _ENTRY_AUTHORITY:
            raise ValueError("modified or unregistered entry decision is not supported")
        if resolve_model(self.spec.config, task=self.spec.task).family is not self.spec.family:
            raise ValueError("entry model config or registration changed")
        return self

    def factory(self):
        self.require()
        descriptor = self._descriptor
        if descriptor is None:
            raise ValueError("this binding requires its registered executor, not a direct constructor")
        if _FACTORIES.get(self.executor) != descriptor:
            raise ValueError("registered executor changed before construction")
        module, symbol = descriptor
        return getattr(import_module(module), symbol)

    def policy(self, config, **options):
        """Use the existing policy resolver (including vocab, quantization and RoPE semantics)."""
        from .policy_resolution import resolve_execution_policy
        self.require()
        return resolve_execution_policy(config, **options)


def decide_entry(model, task, *, device=None, plan_only=False, phased=None, prefill=None,
                 decode=None, width=None, aligned=False):
    spec = model if isinstance(model, ModelSpec) else resolve_model(model)
    family = spec.family
    if isinstance(model, ModelSpec) and resolve_model(spec.config, task=spec.task).family is not family:
        raise ValueError("model registration no longer matches the entry")
    route = family.route
    def bind(route, executor=None, constraints=(), reason="", descriptor=None):
        executor = executor or route
        constraints = tuple(constraints)
        # The binding may be inspected, never used as a caller-editable factory
        # credential. No references to device objects, model weights or itself.
        def verify(candidate):
            if (candidate.spec is spec and candidate.task == task and candidate.route == route
                    and candidate.executor == executor and candidate.prefill == prefill
                    and candidate.decode == decode and type(candidate.width) is type(width)
                    and candidate.width == width and candidate.constraints == constraints
                    and candidate.reason == reason and candidate._descriptor == descriptor):
                return _ENTRY_AUTHORITY
            return None
        return ExecutionBinding(spec, task, route, executor, prefill, decode, width,
                                constraints, reason, descriptor, verify)

    if task in ("identify", "plan"):
        return bind("metadata", constraints=("no model execution",))
    if task in PRIVATE_PROTOCOLS:
        profile = PRIVATE_PROTOCOLS[task]
        chosen = profile.select(family.private_entry, task, device, width, prefill, decode)
        if chosen is None:
            return bind("rejected", reason=profile.rejection)
        return bind(chosen, constraints=profile.constraints,
                    descriptor=next(d for _, key, d in profile.devices if key == chosen))
    if task not in ("run", "chat", "benchmark", "serve", "reference_compare"):
        raise ValueError("unknown entry: " + task)
    if task == "serve" and plan_only and family.metadata_only_serve:
        return bind("metadata", constraints=("no model execution",))
    try:
        require_entry(spec, task)
    except ValueError as exc:
        return bind("rejected", reason=str(exc))
    if task == "serve" and family.serve_assembly is None and phased is None:
        return bind("rejected", reason="external adapter requires an explicit phased provider and verified executor binding")
    if device == "cpu" and (task in ("chat", "benchmark") or aligned):
        return bind("rejected", reason="this direct entry requires CUDA")
    if task == "serve" and device == "cpu":
        if phased is None and family.serve_assembly != "dense_rank":
            return bind("rejected", reason="direct service for this family requires CUDA")
        if phased is not None and phased != "cpu_dense_reference":
            return bind("rejected", reason="only the explicit CPU reference manifest runs on CPU")
    if task == "serve" and phased == "cpu_dense_reference" and (
            device not in (None, "cpu") or family.dense_math is None):
        return bind("rejected", reason="CPU reference manifest requires a registered Dense implementation on CPU")
    if aligned and (not family.allow_aligned or task not in ("run", "serve") or phased is not None):
        return bind("rejected", reason="aligned profile is not supported by this model and entry")
    if task == "serve" and phased is not None:
        if not family.phased_route:
            return bind("rejected", reason="model has no registered phased service assembly")
        return bind(family.phased_route, executor="registered_phased",
                    constraints=("verified provider + model binding required",))
    if task == "run" and device == "cpu":
        return bind("cpu_reference", constraints=("reference only",), descriptor=_CPU_REF)
    if aligned:
        return bind(route, executor="aligned", constraints=("aligned profile must pass check_plan",),
                    descriptor=_ALIGNED)
    return bind(route, descriptor=family.executor_factory)


def entry_capabilities(model):
    """Report assembly availability, before provider, checkpoint and device qualification.

    All three manifest commands enter the same explicit phased service. Use
    actual entry decisions so adding a direct route cannot change that fact.
    """
    from .entry_manifest import CPU, NATIVE
    spec = model if isinstance(model, ModelSpec) else resolve_model(model)
    rows = {}
    for command in ("run", "serve", "benchmark", "chat"):
        routes = {}
        for device in ("cpu", "cuda"):
            direct = decide_entry(spec, command, device=device)
            routes[device] = None if direct.reason else direct.executor
        if command != "chat" and spec.family.dense_math:
            for device, profile in (("cpu", CPU), ("cuda", NATIVE)):
                service = decide_entry(spec, "serve", device=device, phased=profile)
                if not service.reason:
                    routes["manifest_" + device] = service.executor
        rows[command] = routes
    return rows
