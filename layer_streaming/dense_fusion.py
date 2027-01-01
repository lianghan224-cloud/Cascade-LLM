"""Explicit, context-local Dense fusion choices. No device discovery here.

The selected projections require packed live rows. No default, environment
override, hardware-based switch or retry is allowed.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import threading

NAMES = ("qkv", "gate_up", "residual_rms", "silu_mul", "rope_kv", "final_head")
MARK = "cascade.r6."
_current = ContextVar("cascade_dense_fusion", default=None)


def normalize(names):
    if not isinstance(names, (list, tuple, set, frozenset)):
        raise ValueError("explicit fusion names required")
    if any(type(k) is not str or k not in NAMES for k in names) or len(names) != len(set(names)):
        raise ValueError("duplicate or unknown Dense fusion")
    return tuple(k for k in NAMES if k in names)


@dataclass(frozen=True)
class _Scope:
    names: tuple
    observer: object
    modules: object
    devices: set
    thread: int


def current():
    state = _current.get()
    if state is not None and state.thread != threading.get_ident():
        raise RuntimeError("Dense fusion execution thread changed")
    return state


def selected():
    state = current()
    return state.names if state else ()


def enabled(name):
    if name not in NAMES:
        raise ValueError("unknown Dense fusion")
    return name in selected()


@contextmanager
def fusion_scope(names, observer=None):
    from .providers.generic_cuda.module_cache import ContextModules
    if current() is not None or (observer is not None and not callable(observer)):
        raise ValueError("overlapping or invalid Dense fusion scope")
    state = _Scope(normalize(names), observer, ContextModules(), set(), threading.get_ident())
    token = _current.set(state)
    try:
        yield state
    finally:
        _current.reset(token)
        # Runtime consumers and completion fences are retired by the caller
        # before leaving the actor. Unload only at actor teardown.
        for index in state.devices:
            state.modules.close_current(index)


@contextmanager
def region(name, layer):
    if not enabled(name):
        raise ValueError("fusion not opted in")
    if current().observer is None:
        yield
    else:
        from torch.autograd.profiler import record_function
        with record_function(MARK + name + "." + ("head" if layer is None else str(layer))):
            yield


def record(name, operation, inputs, outputs, *, layer, precision, **detail):
    if not enabled(name):
        raise ValueError("fusion record outside its contract")
    callback = current().observer
    if callback is None:
        return
    def desc(t):
        return dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype),device=str(t.device))
    callback(dict(name=name,operation=operation,layer=layer,precision=precision,
                  inputs=[desc(t) for t in inputs],outputs=[desc(t) for t in outputs],detail=detail))


@contextmanager
def ordinary_scope():
    """Keep this actor's selection and modules, remove only its profiler."""
    state = current()
    if state is None or state.observer is None:
        yield
        return
    from dataclasses import replace
    token = _current.set(replace(state, observer=None))
    try:
        yield
    finally:
        _current.reset(token)
