"""Lazy construction descriptors for explicitly selected research-only entry points.

This table describes those two private protocols, not public CLI capability.
No model implementation, GPU or Transformers configuration is imported here.
"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PrivateProtocol:
    attention: str
    # Exact device grammar, public receipt ID, lazy implementation.
    devices: tuple
    constraints: tuple
    rejection: str
    source_entry: str | None = None
    dynamic: bool = False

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
        source_entry="qwen4_private_b1", dynamic=True),
    "qwen4_private_b1": PrivateProtocol(
        "qwen4_hybrid_qsa_paged",
        ((r"sim", "qwen4_sim_private_b1", ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchSim")),
         (r"cuda:[0-9]+", "qwen4_cuda_private_b1", ("layer_streaming.qwen4_streaming_binding", "Qwen4ResearchCUDA"))),
        ("unquantized BF16", "B1 research only", "no fallback"),
        "Qwen4 private B1 requires explicit simulator or CUDA and hybrid QSA route"),
}

# Keep the old private B1 protocol listing unchanged.
PRIVATE_B1={k:v for k,v in PRIVATE_PROTOCOLS.items() if not v.dynamic}

# Historical construction import.
PrivateB1Protocol=PrivateProtocol
