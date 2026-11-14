"""Bounded local checkpoint loader for advanced-model tiny CPU references."""

from collections import defaultdict

from safetensors import safe_open

from .advanced_preflight import _value
from .checkpoint import CheckpointManifest
from .deepseek_v2_weights import (
    deepseek_v2_lite_weight_shapes, preflight_deepseek_v2_lite_checkpoint,
)
from .deepseek_v3_weights import (
    deepseek_v3_weight_shapes, preflight_deepseek_v3_checkpoint,
)
from .qwen35_text_weights import (
    qwen35_text_weight_shapes, preflight_qwen35_text_checkpoint,
)


def load_tiny_advanced_text_checkpoint_cpu(checkpoint, config):
    """Validate all text headers, then read at most 128 MiB of tiny tensors."""
    model_type = _value(config, "model_type")
    if model_type == "deepseek_v2":
        shapes, preflight = deepseek_v2_lite_weight_shapes, preflight_deepseek_v2_lite_checkpoint
    elif model_type == "deepseek_v3":
        shapes, preflight = deepseek_v3_weight_shapes, preflight_deepseek_v3_checkpoint
    elif model_type in {"qwen3_5", "qwen3_5_moe"}:
        shapes, preflight = qwen35_text_weight_shapes, preflight_qwen35_text_checkpoint
    else:
        raise ValueError("tiny advanced text CPU loader does not support {}".format(model_type))
    names = shapes(config)
    result = preflight(checkpoint, config)
    size = result.get("text_weight_bytes", result.get("weight_bytes"))
    if size > 128 * 1024 * 1024:
        raise ValueError("tiny advanced text CPU loader exceeds 128 MiB")
    manifest = CheckpointManifest.from_path(checkpoint)
    by_file = defaultdict(list)
    for name in names:
        by_file[manifest.tensors[name].file].append(name)
    tensors = {}
    for filename, file_names in by_file.items():
        with safe_open(filename, framework="pt", device="cpu") as source:
            for name in file_names:
                tensors[name] = source.get_tensor(name)
    return tensors
