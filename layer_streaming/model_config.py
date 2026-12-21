"""Load model metadata locally; unsupported execution paths fail closed."""

from types import SimpleNamespace

from transformers import AutoConfig

from .adapter import _required_int
from .model_registry import raw_config, require_entry, resolve_model


def load_local_model_config(checkpoint):
    values = raw_config(checkpoint)
    value_had_type = values.get("model_type") is not None
    spec = resolve_model(values)
    if not value_had_type:
        values["model_type"] = spec.model_type
    loader = spec.family.config_loader
    if loader == "metadata":
        # Local metadata only; never import model code or alias to Qwen3.
        return SimpleNamespace(**values)
    if loader == "auto":
        if not value_had_type:
            payload = dict(values)
            del payload["model_type"]
            payload["_name_or_path"] = str(checkpoint)
            return AutoConfig.for_model(spec.model_type, **payload)
        return AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if loader != "qwen_dense_metadata":
        raise ValueError("unregistered config loader: {}".format(loader))
    # Existing local Qwen Dense metadata reader; never execute checkpoint code.
    hidden = _required_int(values, "hidden_size")
    heads = _required_int(values, "num_attention_heads")
    values.setdefault("rope_scaling", None)
    if "head_dim" not in values:
        values["head_dim"] = hidden // heads
    values["_name_or_path"] = str(checkpoint)
    return SimpleNamespace(**values)


def require_qualified_streaming_model(config):
    """Refuse unqualified Qwen4 execution before tokenizer/provider initialization."""
    try:
        require_entry(resolve_model(config), "run")
    except ValueError as err:
        raise SystemExit(str(err)) from err


def require_dense_executor(config):
    spec = resolve_model(config)
    if spec.family.execution_style != "dense":
        raise ValueError("run/benchmark Dense executor does not support model_type {!r}".format(spec.model_type))
