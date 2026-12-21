"""Resolve a public task before loading weights or initializing devices.

A binding selects an assembly, not a qualification. Device/shape/budget gates in the
selected assembly still apply. Explicit phased services must bind their registered
provider and actual model; an external adapter is never a fallback dense executor.
"""
from dataclasses import dataclass
from importlib import import_module

from .model_registry import ModelSpec, builtin_families, require_entry, resolve_model
from .research_entry import PRIVATE_B1


_FACTORIES = {
    **{family.route: family.executor_factory for family in builtin_families()
       if family.executor_factory is not None},
    "aligned": ("layer_streaming.aligned_bf16", "AlignedLlamaBF16"),
    **{key: descriptor for profile in PRIVATE_B1.values() for _, key, descriptor in profile.devices},
    "cpu_reference": ("layer_streaming.cpu_reference", "run_cpu_reference"),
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

    def require(self):
        if self.reason:
            raise ValueError(self.reason)
        if resolve_model(self.spec.config, task=self.spec.task).family is not self.spec.family:
            raise ValueError("entry model config or registration changed")
        return self

    def factory(self):
        self.require()
        if self.executor not in _FACTORIES:
            raise ValueError("this binding requires its registered executor, not a direct constructor")
        descriptor = _FACTORIES[self.executor]
        if (self.executor == self.spec.family.route
                and descriptor != self.spec.family.executor_factory):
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
    def bind(route, executor=None, constraints=(), reason=""):
        return ExecutionBinding(spec, task, route, executor or route, prefill, decode,
                                width, tuple(constraints), reason)

    if task in ("identify", "plan"):
        return bind("metadata", constraints=("no model execution",))
    if task in PRIVATE_B1:
        profile = PRIVATE_B1[task]
        chosen = profile.select(family.private_entry, task, device, width, prefill, decode)
        if chosen is None:
            return bind("rejected", reason=profile.rejection)
        return bind(chosen, constraints=profile.constraints)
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
    if aligned and (not family.allow_aligned or task not in ("run", "serve") or phased is not None):
        return bind("rejected", reason="aligned profile is not supported by this model and entry")
    if task == "serve" and phased is not None:
        if not family.phased_route:
            return bind("rejected", reason="model has no registered phased service assembly")
        return bind(family.phased_route, executor="registered_phased",
                    constraints=("verified provider + model binding required",))
    if task == "run" and device == "cpu":
        return bind("cpu_reference", constraints=("reference only",))
    if aligned:
        return bind(route, executor="aligned", constraints=("aligned profile must pass check_plan",))
    return bind(route)
