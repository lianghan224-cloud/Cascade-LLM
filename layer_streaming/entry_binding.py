"""Resolve a public task before loading weights or initializing devices.

A binding selects an assembly, not a qualification. Device/shape/budget gates in the
selected assembly still apply. Explicit phased services must bind their registered
provider and actual model; an external adapter is never a fallback dense executor.
"""
from dataclasses import dataclass
from importlib import import_module

from .model_registry import ModelSpec, builtin_families, require_entry, resolve_model


_FACTORIES = {
    **{family.route: family.executor_factory for family in builtin_families()
       if family.executor_factory is not None},
    "aligned": ("layer_streaming.aligned_bf16", "AlignedLlamaBF16"),
    "qwen3_moe_private_b1": ("layer_streaming.moe.research", "Qwen3MoeResearchStreamingEngine"),
    "qwen4_cuda_private_b1": ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchCUDA"),
    "qwen4_sim_private_b1": ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchSim"),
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
    if isinstance(model, ModelSpec) and resolve_model(spec.config).family is not family:
        raise ValueError("model registration no longer matches the entry")
    route = family.route
    def bind(route, executor=None, constraints=(), reason=""):
        return ExecutionBinding(spec, task, route, executor or route, prefill, decode,
                                width, tuple(constraints), reason)

    if task in ("identify", "plan"):
        return bind("metadata", constraints=("no model execution",))
    if task == "qwen4_private_b1":
        import re
        if (family.private_entry != task or type(width) is not int or width != 1 or
                type(device) is not str or (device != "sim" and not re.fullmatch(r"cuda:[0-9]+",device)) or
                (prefill,decode) != ("qwen4_hybrid_qsa_paged", "qwen4_hybrid_qsa_paged")):
            return bind("rejected", reason="Qwen4 private B1 requires explicit simulator or CUDA and hybrid QSA route")
        kind = "qwen4_sim_private_b1" if device == "sim" else "qwen4_cuda_private_b1"
        return bind(kind, constraints=("unquantized BF16", "B1 research only", "no fallback"))
    if task == "qwen3_moe_private_b1":
        if (family.private_entry != task or type(width) is not int or width != 1 or device not in ("cuda", "cuda:0")
                or (prefill, decode) != ("reference_paged_exact", "reference_paged_exact")):
            return bind("rejected", reason="private Qwen3-MoE requires explicit CUDA B1 and reference_paged_exact for both phases")
        return bind("qwen3_moe_private_b1", constraints=("unquantized BF16", "private KV", "no fallback"))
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
