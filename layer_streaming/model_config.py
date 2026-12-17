"""Load local model metadata with a Qwen3 fallback for older Transformers."""

import json
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoConfig

from .adapter import _required_int


def load_local_model_config(checkpoint):
    path = Path(checkpoint) / "config.json"
    with path.open(encoding="utf-8") as source:
        values = json.load(source)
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


def require_dense_executor(config):
    model_type = getattr(config, "model_type", None)
    if model_type not in {"llama", "qwen3"}:
        raise ValueError(
            "run/benchmark Dense executor does not support model_type {!r}".format(
                model_type
            )
        )
