"""Load model metadata locally; unsupported execution paths fail closed."""

import json
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoConfig

from .adapter import _required_int


def load_local_model_config(checkpoint):
    path = Path(checkpoint) / "config.json"
    with path.open(encoding="utf-8") as source:
        values = json.load(source)
    if values.get("model_type") in {"qwen4_moe", "qwen4_moe_text"}:
        # Local metadata only; never import model code or alias to Qwen3.
        return SimpleNamespace(**values)
    if values.get("model_type") not in {"qwen3", "qwen3_moe"}:
        return AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    # Read Qwen metadata locally until native config support is qualified.
    hidden = _required_int(values, "hidden_size")
    heads = _required_int(values, "num_attention_heads")
    values.setdefault("rope_scaling", None)
    if "head_dim" not in values:
        values["head_dim"] = hidden // heads
    values["_name_or_path"] = str(checkpoint)
    return SimpleNamespace(**values)


def require_qualified_streaming_model(config):
    """Refuse unqualified Qwen4 execution before tokenizer/provider initialization."""
    if getattr(config, "model_type", None) in {"qwen4_moe", "qwen4_moe_text"}:
        raise SystemExit("Qwen4 fused/streaming runtime is not qualified; for a text weight "
                         "header audit use python -m layer_streaming.qwen4_text_weights --checkpoint DIR")


def require_dense_executor(config):
    model_type = getattr(config, "model_type", None)
    if model_type not in {"llama", "qwen3"}:
        raise ValueError(
            "run/benchmark Dense executor does not support model_type {!r}".format(
                model_type
            )
        )
