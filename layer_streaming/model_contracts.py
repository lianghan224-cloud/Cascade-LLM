"""Immutable, metadata-only contracts. A declaration is never permission to execute."""
from dataclasses import dataclass
from importlib import import_module
from typing import Mapping, Optional


def value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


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
        q = value(config, "num_attention_heads")
        kv = value(config, "num_key_value_heads")
        kv = q if kv is None else kv
        hidden = value(config, "hidden_size")
        width = value(config, "head_dim")
        if width is None and type(q) is int and q > 0 and type(hidden) is int:
            width = hidden // q
        att = "undeclared" if q is None else "mha" if q == kv else "gqa"
        return LayerSpec(index, att, self.ffn, self.qk_norm, "rotary",
                         "residual_add", ("paged_kv",), HeadGeometry(q, kv, width))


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
