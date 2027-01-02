"""Load model metadata locally; unsupported execution paths fail closed."""

from types import SimpleNamespace

from transformers import AutoConfig

from .adapter import _required_int
from .model_registry import raw_config, require_entry, resolve_model


def load_local_model_config(checkpoint, *, metadata_only=False):
    if metadata_only:
        from copy import deepcopy
        if type(checkpoint) is not dict or checkpoint.get("model_type") is None:
            raise ValueError("offline metadata requires an explicit model type")
        # A constructor may update nested defaults. Preserve the sealed config.
        values = deepcopy(checkpoint)
    else:
        values = raw_config(checkpoint)
    value_had_type = values.get("model_type") is not None
    spec = resolve_model(values)
    if not value_had_type:
        values["model_type"] = spec.model_type
    loader = spec.family.config_loader
    implementation = spec.family.dense_math
    if implementation is not None:
        values = implementation.normalize(values)
    if loader == "metadata":
        # Local metadata only; never import model code or alias to Qwen3.
        return SimpleNamespace(**values)
    if loader == "auto":
        if metadata_only:
            payload = dict(values)
            del payload["model_type"]
            loaded = AutoConfig.for_model(spec.model_type, **payload)
            return implementation.normalize(loaded) if implementation is not None else loaded
        if not value_had_type:
            payload = dict(values)
            del payload["model_type"]
            payload["_name_or_path"] = str(checkpoint)
            return AutoConfig.for_model(spec.model_type, **payload)
        loaded = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        return implementation.normalize(loaded) if implementation is not None else loaded
    if loader != "qwen_dense_metadata":
        raise ValueError("unregistered config loader: {}".format(loader))
    # Existing local Qwen Dense metadata reader; never execute checkpoint code.
    hidden = _required_int(values, "hidden_size")
    heads = _required_int(values, "num_attention_heads")
    if implementation is None:
        # The private MoE reader retains its own historical defaults.
        from .qwen3 import QWEN3_DEFAULTS
        for key, default in QWEN3_DEFAULTS.items():
            values.setdefault(key, default)
        values.setdefault("num_key_value_heads", heads)
        values.setdefault("head_dim", hidden // heads)
    values.setdefault("rope_scaling", None)
    # External mapped plans are independently rebuilt from raw config during
    # checkpoint verification. Never insert a runtime path into their identity.
    if spec.family.executor_kind != "external" and not metadata_only:
        values["_name_or_path"] = str(checkpoint)
    return SimpleNamespace(**values)


def check_entry_discovery(checkpoint, first, loaded):
    """Reconcile metadata discovery with the later local/HF config load.

    Compare the two raw discoveries, not raw config vs HF-expanded defaults.
    This checks the config only; it is not a checksum of model weight shards.
    """
    from .timing import config_fingerprint
    fresh = resolve_model(checkpoint)
    if (fresh.family is not first.family or resolve_model(loaded).family is not first.family
            or config_fingerprint(fresh.config) != config_fingerprint(first.config)):
        raise ValueError("checkpoint config or model registration changed during entry resolution")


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
