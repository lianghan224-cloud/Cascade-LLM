"""One torch-free contract for rank math, its execution and older receipts.

The policy version describes the producer, never an extra user option. A
standalone flag map may be sparse. An archived generated map is a complete
prefix of generations, including explicit disabled controls.
"""
from dataclasses import dataclass, fields


PREVIOUS_MATH_POLICY = "cascade.rank.compute.v2"
FULL_HEAD_POLICY = "cascade.rank.compute.v3"
FRAGMENT_POLICY = "cascade.rank.compute.v4"
PARTIAL_INPUT_POLICY = "cascade.rank.compute.v5"
VARLEN_POLICY = "cascade.rank.compute.v6"
VECTOR_POLICY = "cascade.rank.compute.v7"
ENDPOINT_POLICY = "cascade.rank.compute.v8"
MIXED_POLICY = "cascade.rank.compute.v9"
SHARED_POLICY = "cascade.rank.compute.v10"
OWNER_INPUT_POLICY = "cascade.rank.compute.v11"
RMS_POLICY = "cascade.rank.compute.v12"
STAGE_POLICY = "cascade.rank.compute.v13"
MMA_POLICY = "cascade.rank.compute.v14"
PARTITION_POLICY = "cascade.rank.compute.v15"
CONSUMER_POLICY = "cascade.rank.compute.v16"
CUT_DOWN_POLICY = "cascade.rank.compute.v17"
REDUCTION_POLICY = "cascade.rank.compute.v18"
MATH_POLICY = "cascade.rank.compute.v19"
HISTORICAL_POLICIES = (PREVIOUS_MATH_POLICY, FULL_HEAD_POLICY, FRAGMENT_POLICY, PARTIAL_INPUT_POLICY,
                       VARLEN_POLICY, VECTOR_POLICY, ENDPOINT_POLICY, MIXED_POLICY, SHARED_POLICY, OWNER_INPUT_POLICY,
                       RMS_POLICY, STAGE_POLICY, MMA_POLICY, PARTITION_POLICY, CONSUMER_POLICY, CUT_DOWN_POLICY,
                       REDUCTION_POLICY)
SINGLE_STAGE_POLICIES = (MATH_POLICY,)
REDUCTION_POLICIES = (REDUCTION_POLICY, *SINGLE_STAGE_POLICIES)
CUT_DOWN_POLICIES = (CUT_DOWN_POLICY, *REDUCTION_POLICIES)
CONSUMER_POLICIES = (CONSUMER_POLICY, *CUT_DOWN_POLICIES)
PARTITION_POLICIES = (PARTITION_POLICY, *CONSUMER_POLICIES)
MMA_POLICIES = (MMA_POLICY, *PARTITION_POLICIES)
STAGE_POLICIES = (STAGE_POLICY, *MMA_POLICIES)
RMS_POLICIES = (RMS_POLICY, *STAGE_POLICIES)
OWNER_INPUT_POLICIES = (OWNER_INPUT_POLICY, *RMS_POLICIES)
SHARED_POLICIES = (SHARED_POLICY, *OWNER_INPUT_POLICIES)
MIXED_POLICIES = (MIXED_POLICY, *SHARED_POLICIES)
ENDPOINT_POLICIES = (ENDPOINT_POLICY, *MIXED_POLICIES)
VECTOR_POLICIES = (VECTOR_POLICY, *ENDPOINT_POLICIES)
VARLEN_POLICIES = (VARLEN_POLICY, *VECTOR_POLICIES)
INPUT_POLICIES = (PARTIAL_INPUT_POLICY, *VARLEN_POLICIES)
DECODE_GRAPH_POLICIES = (FRAGMENT_POLICY, *INPUT_POLICIES)
HEAD_POLICIES = (FULL_HEAD_POLICY, *DECODE_GRAPH_POLICIES)
GRAPH_POLICIES = (PREVIOUS_MATH_POLICY, *HEAD_POLICIES)
# Plan outputs belong under preparation. No such field becomes an option by
# moving it up a level. Keep the names explicit so this module is torch-free.
PREPARATION_FIELDS = frozenset(("max_decode", "streams", "domains", "operations", "head_widths",
                                "heuristic_count", "check_count", "layout_count", "opaque_bytes",
                                "host_reserve_bytes", "workspace_bytes", "logical_head", "vector_head",
                                "fragment_head", "head_queries", "head_extra_layouts", "vector_params_bytes",
                                "logical_qkv", "mixed_owners", "mixed_checks", "input_owners", "stage_lookups", "down_queries", "down_cap_bytes",
                                "selection_bytes"))
RECEIPT_FIELDS = PREPARATION_FIELDS | frozenset(("math_policy", "preparation", "prior_policy",
                                                "vector_lookups", "head_lookups", "k_tile", "k_stride",
                                                "alignment_floor", "alignment_query", "head_plan", "vector_plan",
                                                "down_plan", "prompt_queries", "shape_ids", "reduction_caps", "reduction_chain",
                                                "logical_graph", "endpoint_check", "recipe_sha256", "shared_checks",
                                                "stage_plan", "partition", "interior_owners", "interior_rms",
                                                "rms_plan", "rms_launch", "recipe_source", "projection_host_bytes",
                                                "projection_workspace_bytes"))
POLICY_GROUPS = (("nested_decode", "gate_row_tiles"), ("decode_output_bmm", "lower_right_prefill"),
                 ("decode_input_bmm",), ("requestwise_suffix_flash",), ("decode_head_bmm",),
                 ("decode_o_lt", "decode_down_warp"))
DIAGNOSTIC_FLAGS = tuple(name for group in POLICY_GROUPS for name in group)


def _provenance(row):
    """The math policy namespace belongs to the producer, even for sparse options."""
    if type(row) is not dict or any(type(key) is not str for key in row):
        raise ValueError("rank records require named fields")
    return {key for key in row if key in RECEIPT_FIELDS or key.endswith("_math_policy")}


def launch_options(work):
    """Bind work, options and overrides before either planning or reading a rank."""
    if (_provenance(work) or set(DIAGNOSTIC_FLAGS).intersection(work)
            or type(work.get("timing", False)) is not bool):
        raise ValueError("expected a boolean timing mode and no rank controls at the work level")
    options = work.get("options", {})
    if _provenance(options) or "timing" in options:
        raise ValueError("rank policy receipts and timing mode are not rank options")
    overrides = work.get("rank_options", [])
    if type(overrides) is not list or any(
            _provenance(row) or "timing" in row or set(DIAGNOSTIC_FLAGS).intersection(row)
            for row in overrides):
        raise ValueError("rank budgets cannot override diagnostic controls")
    return options


@dataclass(frozen=True)
class ComputePolicy:
    nested_decode: bool = False
    gate_row_tiles: bool = False
    decode_output_bmm: bool = False
    lower_right_prefill: bool = False
    decode_input_bmm: bool = False
    requestwise_suffix_flash: bool = False
    decode_head_bmm: bool = False
    decode_o_lt: bool = False
    decode_down_warp: bool = False

    def __post_init__(self):
        for name in DIAGNOSTIC_FLAGS:
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} diagnostic policy requires an explicit non-timing CUDA boolean")

    @classmethod
    def parse(cls, options):
        if _provenance(options) or "timing" in options:
            raise ValueError("rank policy receipts are not user controls")
        return cls(**{k: options[k] for k in DIAGNOSTIC_FLAGS if k in options})

    @classmethod
    def from_rank(cls, rank):
        execution = rank.capability.execution
        return cls(**{k: getattr(execution if k in (
            "nested_decode", "lower_right_prefill", "requestwise_suffix_flash") else rank, k)
            for k in DIAGNOSTIC_FLAGS})

    @property
    def active(self):
        return any(getattr(self, name) for name in DIAGNOSTIC_FLAGS)

    @property
    def descriptors(self):
        return self.decode_input_bmm or self.decode_head_bmm or self.decode_o_lt or self.decode_down_warp

    def validate(self, *, device, timing, packed, attention, fusions, sm):
        if not self.active:
            return
        if device != "cuda" or timing is not False:
            raise ValueError(f"{[k for k, v in self.flags().items() if v]} diagnostic policy requires non-timing CUDA execution")
        if (type(packed) is not bool or type(fusions) not in (list, tuple)
                or type(attention) is not str or attention not in ("requestwise", "bucketed_sdpa")):
            raise ValueError("invalid diagnostic binding")
        if (self.nested_decode or self.lower_right_prefill) and attention != "bucketed_sdpa":
            raise ValueError("nested Decode and lower-right Prefill require bucketed SDPA")
        if self.requestwise_suffix_flash and (attention != "requestwise" or fusions or not packed or sm != "sm89"):
            raise ValueError("requestwise suffix Flash requires unfused packed CUDA projections on sm89")
        if (self.gate_row_tiles or self.decode_output_bmm or self.descriptors) and not packed:
            raise ValueError("diagnostic policy requires explicit packed CUDA projections")
        if self.descriptors and sm != "sm89":
            raise ValueError("specialized projections require sm89")
        if (self.decode_o_lt or self.decode_down_warp) and not self.decode_output_bmm:
            raise ValueError("Decode O Lt and Down warp require explicit output BMM")
        if self.decode_head_bmm and "final_head" in fusions:
            raise ValueError("head BMM requires a non-cooperative Head")
        if fusions and (not packed or attention != "bucketed_sdpa"):
            raise ValueError("fusion requires joint packed Linear and bucketed SDPA")

    def flags(self):
        return {k: getattr(self, k) for k in DIAGNOSTIC_FLAGS}

    def stamp(self):
        return {"math_policy": MATH_POLICY} if self.active else {}


def policy_receipt(receipt, *, active, opening=False):
    """Only an opening may declare preparation. prior_policy is reader-local."""
    if type(receipt) is not dict or type(active) is not bool or type(opening) is not bool:
        raise ValueError("invalid policy receipt")
    allowed = {"math_policy"} if active else set()
    if opening and "math_policy" in receipt:
        allowed.add("preparation")
    if (_provenance(receipt) - allowed
            or "math_policy" in receipt and receipt["math_policy"] not in GRAPH_POLICIES):
        raise ValueError("foreign or misplaced projection policy receipt")


def ordinary_receipt(receipt):
    policy_receipt(receipt, active=False)


if tuple(f.name for f in fields(ComputePolicy)) != DIAGNOSTIC_FLAGS:
    raise RuntimeError("compute policy schema and generation order disagree")
