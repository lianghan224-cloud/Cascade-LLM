"""Exact architecture discovery. Reading a config is not permission to execute it."""
from dataclasses import dataclass
from importlib import import_module
import json
from threading import RLock
from pathlib import Path
from typing import Mapping, Optional

def value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)

def raw_config(source):
    if isinstance(source, (str, Path)):
        from .checkpoint import _unique_json_object
        with (Path(source) / "config.json").open(encoding="utf-8") as f:
            data = json.load(f, object_pairs_hook=_unique_json_object)
        if not isinstance(data, dict):
            raise ValueError("config.json must contain an object")
        return data
    return source

@dataclass(frozen=True)
class Family:
    model_type: str
    architectures: tuple
    factory: object
    executor_kind: str
    origin: str = "cascade-llm-core"

def _family(model, architectures, target=None, executor="unsupported"):
    return Family(model, tuple(architectures.split()), target, executor)

_BUILTINS = {r.model_type:r for r in (
    _family("llama", "LlamaForCausalLM", ".adapter:LlamaModelAdapter", "dense_llama"),
    _family("qwen3", "Qwen3ForCausalLM", ".qwen3:Qwen3ModelAdapter", "dense_qwen3"),
    _family("olmoe", "OlmoeForCausalLM", ".moe.adapters:OlmoeModelAdapter", "moe_olmoe"),
    _family("mixtral", "MixtralForCausalLM", ".moe.adapters:MixtralModelAdapter", "moe_research"),
    _family("qwen3_moe", "Qwen3MoeForCausalLM", ".moe.adapters:Qwen3MoeModelAdapter", "moe_research"),
    _family("qwen4_moe", "Qwen4MoeForConditionalGeneration", executor="hybrid_cpu_reference"),
    _family("qwen4_moe_text", "Qwen4MoeForCausalLM Qwen4MoeTextForCausalLM", executor="hybrid_cpu_reference"),
    _family("qwen3_5", "Qwen3_5ForConditionalGeneration"),
    _family("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
    _family("deepseek_v2", "DeepseekV2ForCausalLM"),
    _family("deepseek_v3", "DeepseekV3ForCausalLM"),
)}
_EXTENSIONS = {}
_LOCK = RLock()

def register_many(model_types, factory, origin=None, *, architectures=()):
    """Atomic: no partial registration when any key collides."""
    if not callable(factory):
        raise TypeError("adapter factory must be callable")
    names = tuple(str(item).strip().lower() for item in model_types)
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("model_type keys must be nonempty and unique")
    if (not isinstance(architectures,(list,tuple)) or
            any(not isinstance(a,str) or not a for a in architectures) or len(set(architectures))!=len(architectures)):
        raise ValueError("invalid architecture aliases")
    aliases = tuple(architectures)
    provided_origin = origin
    origin = origin or getattr(factory, "__module__", "external")
    with _LOCK:
        pending = {}
        for f in (*_BUILTINS.values(), *_EXTENSIONS.values()):
            if f.model_type not in names and set(aliases).intersection(f.architectures):
                raise ValueError("architecture alias conflict between {} and {}".format(f.origin,origin))
        for name in names:
            existing = _BUILTINS.get(name) or _EXTENSIONS.get(name)
            if not existing:
                pending[name] = Family(name, aliases, factory, "external", origin)
                continue
            if existing.factory is factory and existing.origin == origin and existing.architectures == aliases:
                continue
            if (name in _BUILTINS and isinstance(existing.factory, str)
                    and provided_origin in (None, existing.origin) and (not aliases or aliases == existing.architectures)):
                module, symbol = existing.factory.split(":")
                if factory is getattr(import_module(module, __package__), symbol):
                    continue
            raise ValueError("model adapter {} already registered by {}; conflict: {}".format(name, existing.origin, origin))
        _EXTENSIONS.update(pending)

def unregister(model_type):
    with _LOCK:
        old = _EXTENSIONS.pop(str(model_type).strip().lower(), None)
    return old.factory if old else None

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
class ModelSpec:
    family: Family
    config: object
    task: str
    architectures: tuple
    @property
    def model_type(self): return self.family.model_type
    @property
    def executor_kind(self): return self.family.executor_kind
    @property
    def text_config(self): return value(self.config, "text_config") or self.config
    @property
    def origin(self): return self.family.origin
    @property
    def missing(self):
        from .advanced_preflight import advanced_model_requirements
        return tuple(advanced_model_requirements(self.config) or ())
    def adapter(self):
        from .adapter import ModelAdapter
        factory = self.family.factory
        if not factory:
            raise ValueError("{} runtime is not supported; requires {}".format(self.model_type, ", ".join(self.missing)))
        if isinstance(factory, str):
            module, symbol = factory.split(":")
            factory = getattr(import_module(module, __package__), symbol)
        obj = factory()
        if not isinstance(obj, ModelAdapter):
            raise TypeError("adapter factory for {} did not return ModelAdapter".format(self.model_type))
        return obj
    @property
    def layers(self):
        t = self.text_config
        n = value(t, "num_hidden_layers", 0)
        if type(n) is not int or not 0 <= n <= 4096:
            raise ValueError("num_hidden_layers must be a bounded nonnegative integer")
        family = self.model_type
        q4 = family in ("qwen4_moe", "qwen4_moe_text")
        types = value(t, "layer_types")
        if types is not None and (not isinstance(types, (list, tuple)) or len(types) != n):
            raise ValueError("layer_types must match num_hidden_layers")
        result = []
        for i in range(n):
            declared = types[i] if types else None
            if q4:
                if declared == "linear_attention":
                    heads = HeadGeometry(key_value_heads=value(t,"linear_num_key_heads"),
                                         head_dim=value(t,"linear_key_head_dim"),value_heads=value(t,"linear_num_value_heads"),
                                         value_dim=value(t,"linear_value_head_dim"))
                    att, states = "gated_deltanet", ("delta_recurrent", "conv_history")
                elif declared in ("full_attention", "indexed_attention"):
                    heads = HeadGeometry(value(t,"num_attention_heads"),value(t,"num_key_value_heads"),value(t,"head_dim"),
                                         index_heads=value(t,"indexer_n_heads"),index_kv_heads=value(t,"indexer_kv_heads"),
                                         index_dim=value(t,"indexer_head_dim"))
                    att, states = "indexed_qsa", ("paged_kv", "sparse_index", "tail")
                else:
                    raise ValueError("unknown Qwen4 layer type at {}".format(i))
                if i+1 in value(t, "ple_layer_ids", ()):
                    states += ("ngram_history", "ple_conv")
                result.append(LayerSpec(i,att,"routed_and_shared_moe","operator_specific","none" if att=="gated_deltanet" else "partial_rotary","hyper_connections",states,heads))
            elif self.family.factory and self.executor_kind != "external":
                q, kv = value(t,"num_attention_heads"), value(t,"num_key_value_heads")
                att = "mha" if q is not None and q == (kv if kv is not None else q) else "gqa"
                axis = {"qwen3":"per_head","qwen3_moe":"per_head","olmoe":"projection_width"}.get(family,"none")
                width = value(t,"head_dim") or (value(t,"hidden_size",0)//q if q else None)
                heads = HeadGeometry(q,kv if kv is not None else q,width)
                result.append(LayerSpec(i,att,"dense" if self.executor_kind.startswith("dense_") else "routed_moe",
                                        axis,"rotary","residual_add",("paged_kv",),heads))
            else:
                result.append(LayerSpec(i,declared or "undeclared","undeclared","undeclared","undeclared","undeclared",()))
        return tuple(result)

def resolve_model(config_or_checkpoint, task="text"):
    config = raw_config(config_or_checkpoint)
    if task != "text":
        raise ValueError("unsupported model task: {}".format(task))
    name = value(config, "model_type")
    arch = value(config, "architectures")
    if arch is None:
        arch = ()
    if not isinstance(arch, (tuple, list)) or any(not isinstance(x,str) or not x for x in arch):
        raise ValueError("architectures must be a sequence of exact nonempty names")
    if name is not None and (not isinstance(name,str) or not name.strip()):
        raise ValueError("invalid model_type")
    # Config keys are exact, including case; no substring or prefix inference.
    if name is None:
        candidates = [f for f in (*_BUILTINS.values(), *_EXTENSIONS.values()) if arch and all(a in f.architectures for a in arch)]
        family = candidates[0] if len(candidates)==1 else None
    else:
        family = _EXTENSIONS.get(name) or _BUILTINS.get(name)
    if not family:
        raise ValueError("no ModelAdapter is registered for {!r} (architectures={!r})".format(name, tuple(arch)))
    if any(a not in family.architectures for a in arch):
        raise ValueError("architecture conflicts with model_type {}: {}".format(family.model_type, arch))
    if family.model_type == "qwen4_moe" and value(value(config,"text_config"),"model_type") != "qwen4_moe_text":
        raise ValueError("Qwen4 wrapper requires qwen4_moe_text text_config")
    if name is None:
        if isinstance(config, Mapping):
            config = dict(config, model_type=family.model_type)
        else:
            from copy import copy
            config = copy(config)
            config.model_type = family.model_type
    return ModelSpec(family, config, task, tuple(arch))

def require_entry(spec, command):
    modes = {"run":("dense_llama","dense_qwen3","moe_olmoe"),
             "serve":("dense_llama","dense_qwen3","moe_olmoe","external"),
             "benchmark":("dense_llama","dense_qwen3"),
             "chat":("dense_llama",), "reference_compare":("dense_llama",)}
    if spec.executor_kind not in modes[command]:
        if spec.model_type in ("qwen4_moe","qwen4_moe_text"):
            raise ValueError("Qwen4 fused/streaming runtime is not qualified for {}; missing integrated GPU operators/state: {}".format(command, ", ".join(spec.missing)))
        raise ValueError("{} does not support model_type {!r}; executor={}{}".format(
            command, spec.model_type, spec.executor_kind, "; requires "+", ".join(spec.missing) if spec.missing else ""))

def inspect_checkpoint(checkpoint, **options):
    from .model_inspection import inspect_checkpoint as inspect
    return inspect(checkpoint, **options)
