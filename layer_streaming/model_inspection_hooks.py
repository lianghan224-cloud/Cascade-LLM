"""Model-owned metadata inspection declarations; no execution or qualification."""
from dataclasses import asdict, dataclass

@dataclass(frozen=True)
class InspectionHook:
    weight_bindings: object = None
    validate_headers: object = None
    extra_tokenizer_forms: tuple = ()
    state_budget: object = None
    weight_dtypes: tuple = ()
    research_entry: str = ""
    invalid_dtype_prefix: str = "unsupported weight dtype: "
    adapter_geometry: bool = True

def _qwen4_weights(spec, policy=None):
    from .qwen4_text_weights import qwen4_text_weight_specs
    from .model_inspection import _bind
    for key, (shape, dtype) in qwen4_text_weight_specs(spec.config).items():
        role = ("linear" if len(shape) == 2 and ("proj" in key or ".gate.weight" in key
                or ".shared_expert_gate.weight" in key or "mix_weight_" in key
                or "block_inject_weight" in key or key == "lm_head.weight") else "parameter")
        yield from _bind(key, shape, dtype, role)

def _qwen4_headers(root, spec):
    import json
    from .qwen4_text_weights import preflight_qwen4_text_checkpoint
    from .checkpoint import CheckpointManifest, _unique_json_object
    validation = preflight_qwen4_text_checkpoint(root, spec.config)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        indexed = json.loads(index_path.read_text(encoding="utf-8"),
                             object_pairs_hook=_unique_json_object)["weight_map"]
    else:
        indexed = CheckpointManifest.from_path(root).tensors
    validation["excluded_keys"] = {
        "vision": sorted(k for k in indexed if k.startswith("model.visual.")),
        "mtp": sorted(k for k in indexed if k.startswith("mtp."))}
    return True, validation

def _qwen4_state_budget(spec, dtype_name, page_size, token_capacity):
    import torch
    from .qwen4_state_adapter import qwen4_cpu_persistent_specs
    from .state_resources import resource_demand
    try:
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}.get(dtype_name)
        if dtype is None:
            raise ValueError("unsupported Qwen4 CPU state dtype: " + dtype_name)
        state_specs = qwen4_cpu_persistent_specs(spec.config, dtype=dtype, page_size=page_size)
        return {"scope": "CPU B1 reference; retained and staged request states only",
                "page_size": page_size, "token_capacity": token_capacity, "workspace_bytes": None,
                "resources": [dict(asdict(s), unit="logical_layer_pages" if s.kind == "paged_kv" else "bytes")
                              for s in state_specs],
                "at_capacity": None if token_capacity is None else resource_demand(state_specs, token_capacity),
                "device_fit": "not_proven", "peak_rss": "not_measured"}
    except (ValueError, KeyError, TypeError) as err:
        return {"scope": "CPU B1 reference", "status": "unsupported",
                "device_fit": "not_proven", "reason": str(err)}

QWEN4 = InspectionHook(
    weight_bindings=_qwen4_weights,
    validate_headers=_qwen4_headers,
    extra_tokenizer_forms=(("tokenizer_compat", "tokenizer-compat", ("vocab.json", "merges.txt")),),
    state_budget=_qwen4_state_budget,
    weight_dtypes=("bfloat16", "float32"),
    adapter_geometry=False,
    invalid_dtype_prefix="unsupported Qwen4 weight dtype: ",
)
QWEN3_MOE = InspectionHook(
    research_entry="python -m layer_streaming.moe.research --checkpoint TINY_DIR --tokens 1 2 --decode 3 4",
)
