"""Resolve a public task before loading weights or initializing devices.

A binding selects an assembly, not a qualification. Device/shape/budget gates in the
selected assembly still apply. Explicit phased services must bind their registered
provider and actual model; an external adapter is never a fallback dense executor.
"""
from dataclasses import dataclass
from importlib import import_module

from .model_registry import ModelSpec, require_entry, resolve_model


_FACTORIES = {
    "llama": ("layer_streaming.llama31", "Llama31DecodeExecutor"),
    "qwen3": ("layer_streaming.qwen3", "Qwen3DecodeExecutor"),
    "olmoe": ("layer_streaming.moe.olmoe_engine", "OlmoeStreamingEngine"),
    "aligned": ("layer_streaming.aligned_bf16", "AlignedLlamaBF16"),
    "qwen3_moe_private_b1": ("layer_streaming.moe.research", "Qwen3MoeResearchStreamingEngine"),
    "qwen4_cuda_private_b1": ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchCUDA"),
    "qwen4_sim_private_b1": ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchSim"),
    "cpu_reference": ("layer_streaming.cpu_reference", "run_cpu_reference"),
}
_ASSEMBLIES = {"dense_llama": "llama", "dense_qwen3": "qwen3", "moe_olmoe": "olmoe"}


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
        module, symbol = _FACTORIES[self.executor]
        return getattr(import_module(module), symbol)

    def policy(self, config, **options):
        """Use the existing policy resolver (including vocab, quantization and RoPE semantics)."""
        from .policy_resolution import resolve_execution_policy
        self.require()
        return resolve_execution_policy(config, **options)


def decide_entry(model, task, *, device=None, plan_only=False, phased=None, prefill=None,
                 decode=None, width=None, aligned=False):
    spec = model if isinstance(model, ModelSpec) else resolve_model(model)
    route = _ASSEMBLIES.get(spec.executor_kind, spec.executor_kind)
    def bind(route, executor=None, constraints=(), reason=""):
        return ExecutionBinding(spec, task, route, executor or route, prefill, decode,
                                width, tuple(constraints), reason)

    if task in ("identify", "plan"):
        return bind("metadata", constraints=("no model execution",))
    if task == "qwen4_private_b1":
        import re
        if (spec.model_type != "qwen4_moe" or width != 1 or
                type(device) is not str or (device != "sim" and not re.fullmatch(r"cuda:[0-9]+",device)) or
                (prefill,decode) != ("qwen4_hybrid_qsa_paged", "qwen4_hybrid_qsa_paged")):
            return bind("rejected", reason="Qwen4 private B1 requires explicit simulator or CUDA and hybrid QSA route")
        kind = "qwen4_sim_private_b1" if device == "sim" else "qwen4_cuda_private_b1"
        return bind(kind, constraints=("unquantized BF16", "B1 research only", "no fallback"))
    if task == "qwen3_moe_private_b1":
        if (spec.model_type != "qwen3_moe" or width != 1 or device not in ("cuda", "cuda:0")
                or (prefill, decode) != ("reference_paged_exact", "reference_paged_exact")):
            return bind("rejected", reason="private Qwen3-MoE requires explicit CUDA B1 and reference_paged_exact for both phases")
        return bind("qwen3_moe_private_b1", constraints=("unquantized BF16", "private KV", "no fallback"))
    if task not in ("run", "chat", "benchmark", "serve", "reference_compare"):
        raise ValueError("unknown entry: " + task)
    if task == "serve" and plan_only and spec.executor_kind in ("moe_research","hybrid_cpu_reference","unsupported"):
        return bind("metadata", constraints=("no model execution",))
    try:
        require_entry(spec, task)
    except ValueError as exc:
        return bind("rejected", reason=str(exc))
    if task == "serve" and spec.executor_kind == "external" and phased is None:
        return bind("rejected", reason="external adapter requires an explicit phased provider and verified executor binding")
    if task == "serve" and phased is not None:
        return bind("olmoe" if route == "olmoe" else "phased", executor="registered_phased",
                    constraints=("verified provider + model binding required",))
    if task == "run" and device == "cpu":
        return bind("cpu_reference", constraints=("reference only",))
    if aligned:
        return bind(route, executor="aligned", constraints=("aligned profile must pass check_plan",))
    return bind(route)
