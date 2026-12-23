"""Context-scoped bookkeeping, with no driver calls during construction."""
import threading
import ctypes
import os
from functools import lru_cache

class NVRTCError(RuntimeError):
    pass

@lru_cache(maxsize=1)
def _context_driver():
    # Lazy: importing or planning on CPU must not initialize any CUDA API.
    driver = ctypes.CDLL("libcuda.so.1")
    for name, args in (
            ("cuCtxGetCurrent", [ctypes.POINTER(ctypes.c_void_p)]),
            ("cuCtxGetDevice", [ctypes.POINTER(ctypes.c_int)]),
            ("cuCtxGetId", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)])):
        try:
            fn = getattr(driver, name)
        except AttributeError as exc:
            raise NVRTCError("driver cannot identify CUDA context lifetime: " + name) from exc
        fn.argtypes, fn.restype = args, ctypes.c_int
    return driver


def context_identity(device_index):
    """A context address alone may be recycled; require a driver lifetime ID."""
    driver = _context_driver()
    ctx, dev, unique = ctypes.c_void_p(), ctypes.c_int(), ctypes.c_ulonglong()
    if (type(device_index) is not int or device_index < 0
            or driver.cuCtxGetCurrent(ctypes.byref(ctx)) or not ctx.value
            or driver.cuCtxGetDevice(ctypes.byref(dev)) or dev.value != device_index
            or driver.cuCtxGetId(ctx, ctypes.byref(unique))):
        raise NVRTCError("no matching current CUDA context for requested tensor device")
    return os.getpid(), dev.value, unique.value


class ContextModules:
    """One live context per device per cache. Reject implicit context turnover."""
    def __init__(self):
        self._entries = {}
        self._lock = threading.RLock()

    def get(self, device_index, key, factory):
        owner = context_identity(device_index)
        slot = (owner[:2], key)
        with self._lock:
            previous = self._entries.get(slot)
            if previous is not None:
                if previous[0] != owner:
                    raise NVRTCError("CUDA context changed: close in original context or restart")
                return previous[1]
            module = factory(owner)
            self._entries[slot] = (owner, module)
            return module

    def close_current(self, device_index):
        owner = context_identity(device_index)
        with self._lock:
            for slot, (bound, module) in tuple(self._entries.items()):
                if slot[0] == owner[:2]:
                    if bound != owner:
                        raise NVRTCError("cannot unload a foreign CUDA context")
                    module.close()
                    del self._entries[slot]

class ModuleLifecycle:
    """Serialize submissions with draining/unload; a failed close permits only retry."""
    def __init__(self):
        self._lock = threading.Lock()
        self._state = "open"

    def submit(self, operation):
        with self._lock:
            if self._state != "open":
                raise NVRTCError("CUDA module closed or pending failed close")
            return operation()

    def close(self, drain_and_unload):
        with self._lock:
            if self._state == "closed":
                return
            self._state = "closing"
            # Retain this state after an error. No new work may use the handle.
            drain_and_unload()
            self._state = "closed"
