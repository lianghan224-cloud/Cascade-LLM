"""Immutable, metadata-only contracts. A declaration is never permission to execute."""
from dataclasses import dataclass
from importlib import import_module
from typing import Mapping, Optional


def value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


@dataclass(frozen=True)
class DenseMath:
    """Trusted implementation shared by families with identical Dense operators."""
    adapter: tuple
    executor: tuple
    qk_norm: str
    independent_attention_width: bool = False
    default_head_dim: int | None = None
    default_kv_heads: int | None = None
    default_window: int | None = None
    default_attention_heads: int = 32
    default_max_positions: int = 2048

    def normalize(self, config):
        """Expand the implementation's defaults without changing checkpoint identity."""
        from copy import copy
        absent = object()
        defaults = dict(rms_norm_eps=1e-6, rope_theta=10000.0, rope_scaling=None,
                        tie_word_embeddings=False, hidden_act="silu")
        if self.default_window is not None:
            defaults.update(sliding_window=self.default_window, use_sliding_window=False)
        defaults.update(num_attention_heads=self.default_attention_heads,
                        max_position_embeddings=self.default_max_positions)
        heads = value(config, "num_attention_heads", self.default_attention_heads)
        hidden = value(config, "hidden_size")
        if self.default_head_dim is not None:
            defaults["head_dim"] = self.default_head_dim
        if self.default_kv_heads is not None:
            defaults["num_key_value_heads"] = self.default_kv_heads
        elif heads is not None:
            defaults["num_key_value_heads"] = heads
        updates = {k: v for k, v in defaults.items() if value(config, k, absent) is absent}
        if (self.default_head_dim is None and value(config, "head_dim") is None
                and type(heads) is int and heads > 0 and type(hidden) is int):
            updates["head_dim"] = hidden // heads
        if value(config, "num_key_value_heads", absent) is None:
            if self.default_kv_heads is None:
                # Reject before AutoConfig can silently treat explicit null as absence.
                raise ValueError("config num_key_value_heads must be an integer, not null")
            updates["num_key_value_heads"] = heads
        if not updates:
            return config
        if isinstance(config, Mapping):
            return dict(config, **updates)
        result = copy(config)
        for key, val in updates.items():
            setattr(result, key, val)
        return result

    def heads(self, config):
        config = self.normalize(config)
        width = value(config, "head_dim")
        if width is None and self.default_head_dim is not None:
            raise ValueError("config head_dim must be an integer, not null")
        return HeadGeometry(value(config, "num_attention_heads"), value(config, "num_key_value_heads"), width)

    def causal_window(self, config):
        # HF 4.51.3 builds the common SDPA mask from the config even when
        # the per-layer sliding-window switch is off. Explicit null stays null.
        window = value(config, "sliding_window", self.default_window)
        if window is not None and (type(window) is not int or window <= 0):
            raise ValueError("invalid sliding_window")
        if (value(config, "use_sliding_window", False) is not False
                or (window is not None and self.default_window is None)):
            raise ValueError("unsupported sliding attention configuration")
        return window

    def sliding_attention(self, config):
        return self.causal_window(config) is not None


LLAMA_DENSE = DenseMath((".adapter", "LlamaModelAdapter"),
                        ("layer_streaming.llama31", "Llama31DecodeExecutor"), "none")
QWEN3_DENSE = DenseMath((".qwen3", "Qwen3ModelAdapter"),
                        ("layer_streaming.qwen3", "Qwen3DecodeExecutor"), "per_head",
                        independent_attention_width=True, default_head_dim=128, default_kv_heads=32,
                        default_window=4096, default_max_positions=32768)


@dataclass(frozen=True)
class HeadGeometry:
    query_heads: Optional[int] = None
    key_value_heads: Optional[int] = None
    head_dim: Optional[int] = None
    value_heads: Optional[int] = None
    value_dim: Optional[int] = None
    index_heads: Optional[int] = None
    index_kv_heads: Optional[int] = None
    index_dim: Optional[int] = None


@dataclass(frozen=True)
class LayerSpec:
    index: int
    attention: str
    ffn: str
    qk_norm: str
    rope: str
    residual: str
    state_kinds: tuple
    heads: HeadGeometry = HeadGeometry()


@dataclass(frozen=True)
class StandardAttentionLayer:
    """Reusable metadata declaration; supplies no execution or qualification."""
    ffn: str
    qk_norm: str

    def __call__(self, config, index, declared):
        if declared not in (None, "full_attention"):
            raise ValueError("unsupported standard attention layer type at {}: {!r}".format(index, declared))
        from .model_registry import registered_family
        family = registered_family(value(config, "model_type"))
        if family and family.dense_math:
            heads = family.dense_math.heads(config)
            q, kv = heads.query_heads, heads.key_value_heads
        else:
            q = value(config, "num_attention_heads")
            kv = value(config, "num_key_value_heads")
            kv = q if kv is None else kv
            hidden = value(config, "hidden_size")
            width = value(config, "head_dim")
            if width is None and type(q) is int and q > 0 and type(hidden) is int:
                width = hidden // q
            heads = HeadGeometry(q, kv, width)
        att = "undeclared" if q is None else "mha" if q == kv else "gqa"
        return LayerSpec(index, att, self.ffn, self.qk_norm, "rotary",
                         "residual_add", ("paged_kv",), heads)


def validate_layer(layer, index):
    if (not isinstance(layer, LayerSpec) or type(layer.index) is not int or layer.index != index
            or not all(isinstance(x, str) and x for x in (layer.attention, layer.ffn,
                                                         layer.qk_norm, layer.rope, layer.residual))
            or not isinstance(layer.heads, HeadGeometry) or type(layer.state_kinds) is not tuple
            or any(not isinstance(x, str) or not x for x in layer.state_kinds)
            or len(set(layer.state_kinds)) != len(layer.state_kinds)):
        raise ValueError("invalid layer declaration at index {}".format(index))
    if any(d is not None and (type(d) is not int or d < 1) for d in vars(layer.heads).values()):
        raise ValueError("invalid attention head geometry at layer {}".format(index))
    q, kv = layer.heads.query_heads, layer.heads.key_value_heads
    if q is not None and kv is not None and (
        (layer.attention == "mha" and q != kv)
        or (layer.attention == "gqa" and (q <= kv or q % kv))
    ):
        raise ValueError("attention head geometry conflicts with {} at layer {}".format(layer.attention, index))
    return layer


def undeclared(config, index, declared):
    """Unrecognized semantics must not acquire a Dense/MoE execution path."""
    return LayerSpec(index, declared or "undeclared", "undeclared", "undeclared",
                     "undeclared", "undeclared", ())


TIERED_DENSE_RAGGED_RESEARCH = "tiered_dense_ragged_research"


@dataclass(frozen=True)
class Family:
    model_type: str
    architectures: tuple
    factory: object
    executor_kind: str
    origin: str = "cascade-llm-core"
    # Pure metadata functions, never taken from checkpoint JSON.
    layer_semantics: object = undeclared
    requirements: object = None
    validate_identity: object = None
    independent_attention_width: bool = False
    inspection_target: tuple | None = None
    # These describe existing assembled paths, not device or numerical qualification.
    route: str = "unsupported"
    public_entries: tuple = ()
    config_loader: str = "metadata"
    execution_style: str = "unsupported"
    metadata_only_serve: bool = True
    serve_assembly: str | None = None
    phased_route: str | None = None
    private_entry: str | None = None
    executor_factory: tuple | None = None
    allow_aligned: bool = False
    rejection: str = ""
    # Research declaration only. Never inferred from tensor shape/name/checkpoint.
    dense_research_providers: tuple[str, ...] = ()

    # A trusted assembly descriptor, never read from checkpoint metadata.
    specialized_service_factory: tuple | None = None
    # Optional pure state-ownership declaration. It is not an execution permit.
    hybrid_owner_layout: object = None
    dense_math: DenseMath | None = None
    additional_eos_tokens: tuple = ()

    def sliding_attention(self, config):
        if self.dense_math is not None:
            return self.dense_math.sliding_attention(config)
        return bool(value(config, "use_sliding_window") or value(config, "sliding_window"))

    def specialized_service(self, assembly):
        if assembly != self.serve_assembly or not self.specialized_service_factory:
            raise ValueError("no registered specialized service for requested assembly")
        module, name = self.specialized_service_factory
        return getattr(import_module(module), name)

    @property
    def inspection(self):
        if self.inspection_target is None:
            return None
        module, symbol = self.inspection_target
        return getattr(import_module(module, __package__), symbol)
