"""One physical transfer-slot owner; does not enqueue a copy, record or wait on a fence."""
from dataclasses import dataclass
from threading import RLock


@dataclass(eq=False, frozen=True)
class TransferLease:
    generation: int


class TransferSlotOwner:
    """Retain the allocation/lease until its consumer returns a matching fence.

    GPU fences are supplied by the real transport. Synchronous simulation is
    explicit; logical completion never asserts PCIe bytes or GPU completion.
    """
    def __init__(self, allocation, *, synchronous=False):
        self._allocation=allocation
        self._pointer=self._address(allocation)
        self._sync=synchronous
        self._lock=RLock()
        self._generation=0
        self._active=None
        self._free=None
        self._ready=None
        self._submitted=False
        self._used=False
        self._failed=False

    @staticmethod
    def _address(obj):
        pointer=getattr(obj,"data_ptr",None)
        return pointer() if callable(pointer) else None

    def _check_allocation(self,live):
        if live is not self._allocation or self._address(live)!=self._pointer:
            raise RuntimeError("transfer slot allocation or data pointer changed")

    def begin(self, live, previous_free):
        with self._lock:
            self._check_allocation(live)
            if self._failed or self._active is not None or self._free is not previous_free:
                raise RuntimeError("transfer slot busy, quarantined or wrong reuse fence")
            self._generation+=1
            self._active=TransferLease(self._generation)
            self._ready=None
            self._submitted=self._used=False
            return self._active

    def _lease(self, token):
        if self._failed or token is None or token is not self._active:
            raise RuntimeError("stale, foreign or quarantined transfer lease")

    def submitted(self, token, ready):
        with self._lock:
            self._lease(token)
            if self._submitted or (ready is None and not self._sync):
                raise RuntimeError("duplicate submission or missing copy fence")
            self._ready=ready
            self._submitted=True

    def consume(self,token,live,ready):
        with self._lock:
            self._lease(token)
            self._check_allocation(live)
            if not self._submitted or self._used or ready is not self._ready:
                raise RuntimeError("wrong copy fence or duplicate transfer consumer")
            self._used=True

    def release(self,token,free):
        with self._lock:
            self._lease(token)
            if not self._used or (free is None and not self._sync):
                raise RuntimeError("premature transfer release or missing consume fence")
            self._free=free
            self._active=None
            self._ready=None

    def quarantine(self,token):
        with self._lock:
            if token is not None and token is self._active:
                self._failed=True


# Failed teardown can outlive an outer ExitStack which closes the model/store.
# Retain the actual allocations, not just containers whose fields can be reset.
_LEGACY_DRAIN_QUARANTINE = {}


def drain_legacy_buffers(runtime):
    key=id(runtime)
    store=runtime.store
    if key not in _LEGACY_DRAIN_QUARANTINE:
        _LEGACY_DRAIN_QUARANTINE[key]=(runtime,getattr(store,"arena",None),
            tuple(getattr(store,"staging_slots",()) or ()),tuple(getattr(store,"pinned_chunks",()) or ()),
            getattr(getattr(runtime,"resident",None),"arena",None))
    runtime.pipeline.close()
    runtime.copy_stream.synchronize()
    runtime.compute_stream.synchronize()
    runtime.pipeline.forget_drained_slots()
    del _LEGACY_DRAIN_QUARANTINE[key]
