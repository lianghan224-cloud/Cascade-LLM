"""Exact architecture discovery. Reading a config is not permission to execute it."""
from dataclasses import dataclass, replace
from importlib import import_module
import json
from threading import RLock
from pathlib import Path
from typing import Mapping

from .model_contracts import (Family, HeadGeometry, LayerSpec, LLAMA_DENSE, QWEN3_DENSE,
                              undeclared, validate_layer, value)
from .model_families import BUILTIN_FAMILIES

def raw_config(source):
    if isinstance(source, (str, Path)):
        from .checkpoint import _unique_json_object
        with (Path(source) / "config.json").open(encoding="utf-8") as f:
            data = json.load(f, object_pairs_hook=_unique_json_object)
        if not isinstance(data, dict):
            raise ValueError("config.json must contain an object")
        return data
    return source

_BUILTINS = {family.model_type: family for family in BUILTIN_FAMILIES}


def builtin_families():
    return BUILTIN_FAMILIES


def registered_family(model_type):
    """Return registered metadata only; never infer identity or execution."""
    if not isinstance(model_type, str):
        return None
    with _LOCK:
        return _EXTENSIONS.get(model_type) or _BUILTINS.get(model_type)


_EXTENSIONS = {}
_LOCK = RLock()

def register_many(model_types, factory, origin=None, *, architectures=(), layer_semantics=None,
                  independent_attention_width=False):
    """Atomic: no partial registration when any key collides."""
    if not callable(factory):
        raise TypeError("adapter factory must be callable")
    if isinstance(model_types, str):
        raise ValueError("model_type keys must be a collection")
    raw_names = tuple(model_types)
    if not all(isinstance(n, str) for n in raw_names):
        raise ValueError("model_type keys must be strings")
    names = tuple(n.strip().lower() for n in raw_names)
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("model_type keys must be nonempty and unique")
    if (not isinstance(architectures,(list,tuple)) or
            any(not isinstance(a,str) or not a for a in architectures) or len(set(architectures))!=len(architectures)):
        raise ValueError("invalid architecture aliases")
    aliases = tuple(architectures)
    if len(names) > 1 and aliases:
        raise ValueError("architecture alias conflict: one alias cannot identify multiple families")
    semantics = undeclared if layer_semantics is None else layer_semantics
    if not callable(semantics) or type(independent_attention_width) is not bool:
        raise TypeError("invalid external model semantics")
    # Only a registered adapter class with an explicit layer declaration can
    # opt into a shared implementation. No checkpoint field selects a class.
    implementation = getattr(factory, "dense_math", None) if layer_semantics is not None else None
    if implementation is not LLAMA_DENSE and implementation is not QWEN3_DENSE:
        implementation = None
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
                pending[name] = Family(name, aliases, factory, "external", origin,
                                       layer_semantics=semantics,
                                       independent_attention_width=independent_attention_width,
                                       dense_math=implementation,
                                       config_loader=("qwen_dense_metadata" if implementation is QWEN3_DENSE
                                                      else "metadata"),
                                       route="external", public_entries=("serve",), execution_style="external",
                                       phased_route="phased", metadata_only_serve=False)
                continue
            if (existing.factory is factory and existing.origin == origin and existing.architectures == aliases
                    and existing.layer_semantics is semantics
                    and existing.dense_math is implementation
                    and existing.independent_attention_width == independent_attention_width):
                continue
            if (name in _BUILTINS and isinstance(existing.factory, str)
                    and layer_semantics is None and not independent_attention_width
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
    def text_config(self):
        config = value(self.config, "text_config") or self.config
        if self.family.dense_math is not None:
            return self.family.dense_math.normalize(config)
        return config
    @property
    def origin(self): return self.family.origin
    @property
    def missing(self):
        get = self.family.requirements
        return tuple(get(self.config)) if get is not None else ()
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
        types = value(t, "layer_types")
        if types is not None and (not isinstance(types, (list, tuple)) or len(types) != n):
            raise ValueError("layer_types must match num_hidden_layers")
        result = []
        for i in range(n):
            declared = types[i] if types else None
            layer = self.family.layer_semantics(t, i, declared)
            result.append(validate_layer(layer, i))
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
    with _LOCK:
        if name is None:
            candidates = [f for f in (*_BUILTINS.values(), *_EXTENSIONS.values())
                          if arch and all(a in f.architectures for a in arch)]
            family = candidates[0] if len(candidates) == 1 else None
        else:
            family = _EXTENSIONS.get(name) or _BUILTINS.get(name)
    if not family:
        raise ValueError("no ModelAdapter is registered for {!r} (architectures={!r})".format(name, tuple(arch)))
    if any(a not in family.architectures for a in arch):
        raise ValueError("architecture conflicts with model_type {}: {}".format(family.model_type, arch))
    if family.validate_identity is not None:
        family.validate_identity(config)
    if name is None:
        if isinstance(config, Mapping):
            config = dict(config, model_type=family.model_type)
        else:
            from copy import copy
            config = copy(config)
            config.model_type = family.model_type
    return ModelSpec(family, config, task, tuple(arch))

def check_dense_execution(spec, geometry, executor_type):
    """Reconcile a trusted Dense implementation with this exact config and layer ABI.

    Physical tensors and their roles are checked separately by lower_dense_layout
    and the checkpoint manifest, before arena allocation.
    """
    impl = spec.family.dense_math
    if (impl is None or resolve_model(spec.config).family is not spec.family
            or spec.family.independent_attention_width is not impl.independent_attention_width
            or executor_type is not getattr(import_module(impl.executor[0]), impl.executor[1])):
        raise ValueError("unregistered or incompatible Dense executor binding")
    # Recompute the canonical geometry, independently of extension overrides.
    base = getattr(import_module(impl.adapter[0], __package__), impl.adapter[1])
    expected = base().build_geometry(spec.config)
    if replace(expected, model_id=geometry.model_id) != geometry:
        raise ValueError("registered Dense geometry disagrees with executor")
    layers = spec.layers
    impl.causal_window(spec.config)
    if (len(layers) != expected.num_hidden_layers
            or any(layer.qk_norm != impl.qk_norm for layer in layers)):
        raise ValueError("registered layer semantics conflict with Dense executor")
    from .dense_weight_layout import slots
    slots(expected, layers)


def require_entry(spec, command):
    if not isinstance(spec, ModelSpec) or resolve_model(spec.config, task=spec.task).family is not spec.family:
        raise ValueError("model declaration is no longer registered for this config")
    if command not in spec.family.public_entries:
        if spec.family.rejection:
            raise ValueError(spec.family.rejection.format(command))
        raise ValueError("{} does not support model_type {!r}; executor={}{}".format(
            command, spec.model_type, spec.executor_kind, "; requires "+", ".join(spec.missing) if spec.missing else ""))


def inspect_checkpoint(checkpoint, **options):
    from .model_inspection import inspect_checkpoint as inspect
    return inspect(checkpoint, **options)
