"""Lazy construction descriptors for explicitly selected research-only entry points.

This table describes those two private protocols, not public CLI capability.
No model implementation, GPU or Transformers configuration is imported here.
"""
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType
import re


@dataclass(frozen=True)
class ResearchStateABI:
    """An exact private factory, not a name or an adapter-supplied assertion, admits a layout."""
    version: int
    layout: tuple   # ordered (state-kind, unit) pairs
    group_budget: tuple | None = None   # optional lazy trusted type descriptor


# Adapter-owned declarations shared by runtime admission and plan binding.
_HYBRID_HISTORY = tuple((k, "bytes") for k in
    ("delta_recurrent", "conv_history", "sparse_index", "tail", "ngram_history", "ple_conv"))
_PAGED_STATE = ResearchStateABI(1, _HYBRID_HISTORY + (("physical_pages","pages"),))
_PAGED_GROUP = ResearchStateABI(1, _PAGED_STATE.layout,
                               ("layer_streaming.qwen4_streaming_binding", "StreamingBudget"))
_CPU_STATE = ResearchStateABI(1, (("paged_kv","pages"),("kv_backing","bytes")) +
                                _HYBRID_HISTORY + (("workspace","bytes"),))


@dataclass(frozen=True)
class PrivateProtocol:
    attention: str
    # Exact device grammar, public receipt ID, lazy implementation.
    devices: tuple
    constraints: tuple
    rejection: str
    source_entry: str | None = None
    dynamic: bool = False
    state_abi: ResearchStateABI | None = None

    def select(self, declared_task, task, device, width, prefill, decode):
        if (declared_task != (self.source_entry or task) or type(width) is not int or width < 1 or (not self.dynamic and width != 1) or type(device) is not str
                or (prefill, decode) != (self.attention, self.attention)):
            return None
        return next((key for pattern, key, _ in self.devices if re.fullmatch(pattern, device)), None)


def trusted_batch_research_plan(plan):
    from .attention.paged.native_batch_research import NativeBatchResearchPlan
    if type(plan) is NativeBatchResearchPlan:
        return True
    from .attention.paged.native_varlen_research import NativeVarlenResearchPlan
    return type(plan) is NativeVarlenResearchPlan


PRIVATE_PROTOCOLS = {
    "qwen3_moe_private_b1": PrivateProtocol(
        "reference_paged_exact",
        ((r"cuda(?::0)?", "qwen3_moe_private_b1", ("layer_streaming.moe.research", "Qwen3MoeResearchStreamingEngine")),),
        ("unquantized BF16", "private KV", "no fallback"),
        "private Qwen3-MoE requires explicit CUDA B1 and reference_paged_exact for both phases"),
    "qwen4_private_group": PrivateProtocol(
        "qwen4_hybrid_qsa_paged",
        ((r"sim","qwen4_sim_private_group",("layer_streaming.qwen4_group_binding","Qwen4GroupResearchSim")),
         (r"cuda:[0-9]+","qwen4_cuda_private_group",("layer_streaming.qwen4_group_binding","Qwen4GroupResearchCUDA"))),
        ("BF16 hybrid", "explicit bounded group research", "no fallback", "not production qualified"),
        "private group requires declared Qwen4 hybrid semantics, explicit device and trusted physical QSA route",
        source_entry="qwen4_private_b1", dynamic=True, state_abi=_PAGED_GROUP),
    "qwen4_private_b1": PrivateProtocol(
        "qwen4_hybrid_qsa_paged",
        ((r"sim", "qwen4_sim_private_b1", ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchSim")),
         (r"cuda:[0-9]+", "qwen4_cuda_private_b1", ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchCUDA"))),
        ("unquantized BF16", "B1 research only", "no fallback"),
        "Qwen4 private B1 requires explicit simulator or CUDA and hybrid QSA route", state_abi=_PAGED_STATE),
}

# Keep the old private B1 protocol listing unchanged.
PRIVATE_B1={k:v for k,v in PRIVATE_PROTOCOLS.items() if not v.dynamic}

# Historical construction import.
PrivateB1Protocol=PrivateProtocol


# Frozen exact descriptors; adding a private model spec alone cannot authorize a binding.
_RESEARCH_STATES = MappingProxyType({
    **{descriptor: protocol.state_abi for protocol in PRIVATE_PROTOCOLS.values()
       if protocol.state_abi for _, _, descriptor in protocol.devices},
    ("layer_streaming.qwen4_state_adapter", "Qwen4ResearchCPU"): _CPU_STATE,
})
_GROUP_BUDGETS = MappingProxyType({task: p.state_abi.group_budget for task,p in PRIVATE_PROTOCOLS.items()
                                  if p.state_abi and p.state_abi.group_budget})


def _trusted_type(descriptor):
    module, symbol = descriptor
    return getattr(import_module(module), symbol)


def matches_group_budget(task, budget):
    descriptor = _GROUP_BUDGETS.get(task)
    return descriptor is not None and type(budget) is _trusted_type(descriptor)


def check_bound_research_state(binding, executor, runtime):
    from .state_resources import StateCoordinator, StateSpec
    cls = type(binding)
    descriptor = (cls.__module__, cls.__name__)
    abi = _RESEARCH_STATES.get(descriptor)
    if (binding is not executor or binding is not runtime or abi is None
            or cls is not _trusted_type(descriptor)):
        raise ValueError("research path has no registered bound executor")
    version = getattr(binding, "state_layout_abi", None)
    if type(version) is not int or version != abi.version:
        raise ValueError("private hybrid state ABI/version differs from registration")
    coordinator = binding.coordinator
    if (type(coordinator) is not StateCoordinator or type(coordinator.specs) is not tuple
            or any(type(s) is not StateSpec for s in coordinator.specs)
            or tuple((s.kind,s.unit) for s in coordinator.specs) != abi.layout):
        raise ValueError("private hybrid state kinds or units differ from registration")
    binding.check_contract()
