"""R6.8 v3 U-1: immutable, validated ready-Q declaration from the producer.

A tensor carries no producing-stream provenance.  The Q-producing site captures
a small ticket naming the producer stream and the exact query storage view.  Dense
records its own dependency Event on that stream, so an *unrecorded* caller Event
can never be accepted.

This is **process-local correctness**, not a security/cryptographic boundary.  The
witness token keeps ordinary call sites from minting tickets; trusted-code and
concurrent-monkeypatch limits are documented in ``package/stream-contract.md``.
"""

import weakref

import torch

from .errors import KVLifecycleError

_CAPTURE_TOKEN = object()


class QueryReadyDeclaration:
    """Immutable ready-Q declaration bound to one producer query view."""

    __slots__ = ("_stream", "_device", "_data_ptr", "_shape", "_dtype",
                 "_stride", "_storage_offset", "_source_ref", "_token", "_frozen")

    def __init__(self, stream, device, data_ptr, shape, dtype, stride,
                 storage_offset, source_ref, *, _token=None):
        if _token is not _CAPTURE_TOKEN:
            raise TypeError(
                "QueryReadyDeclaration must be created by "
                "capture_query_readiness")
        if stream is None:
            raise ValueError("ready-Q declaration requires a producer stream")
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_device", torch.device(device))
        object.__setattr__(self, "_data_ptr", int(data_ptr))
        object.__setattr__(self, "_shape", tuple(int(item) for item in shape))
        object.__setattr__(self, "_dtype", dtype)
        object.__setattr__(self, "_stride", tuple(int(item) for item in stride))
        object.__setattr__(self, "_storage_offset", int(storage_offset))
        # Weak storage/view witness: never keeps the source alive; rejects an
        # old ticket that would certify a different allocation after address reuse.
        object.__setattr__(self, "_source_ref", source_ref)
        object.__setattr__(self, "_token", _token)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name, value):
        if getattr(self, "_frozen", False):
            raise AttributeError("QueryReadyDeclaration is immutable")
        object.__setattr__(self, name, value)

    @property
    def stream(self):
        return self._stream

    @property
    def device(self):
        return self._device

    @property
    def data_ptr(self):
        return self._data_ptr

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def stride(self):
        return self._stride

    @property
    def storage_offset(self):
        return self._storage_offset

    @property
    def source_ref(self):
        return self._source_ref

    def __repr__(self):
        return ("QueryReadyDeclaration(device={!r}, data_ptr={}, shape={}, "
                "stream={!r})").format(
                    self._device, self._data_ptr, self._shape, self._stream)


def capture_query_readiness(query):
    """Capture the producing stream and query view at the Q-producing site."""
    device = getattr(query, "device", None)
    if device is None:
        return None
    device = torch.device(device)
    if device.type != "cuda":
        return None
    try:
        source_ref = weakref.ref(query)
    except TypeError as error:
        raise ValueError(
            "ready-Q declaration requires a weak-referenceable query") from error
    return QueryReadyDeclaration(
        torch.cuda.current_stream(device), device, query.data_ptr(),
        tuple(query.shape), query.dtype, tuple(query.stride()),
        int(query.storage_offset()), source_ref, _token=_CAPTURE_TOKEN)


def validate_query_readiness(declaration, query):
    """Raise ``KVLifecycleError`` unless the declaration witnesses *this* query."""
    if declaration is None:
        raise KVLifecycleError("CORRUPT Dense: missing query readiness declaration")
    if not isinstance(declaration, QueryReadyDeclaration):
        raise KVLifecycleError("CORRUPT Dense: invalid query readiness declaration")
    if declaration._token is not _CAPTURE_TOKEN:
        raise KVLifecycleError("CORRUPT Dense: untrusted query readiness declaration")
    device = torch.device(query.device)
    if declaration.device != device:
        raise KVLifecycleError("CORRUPT Dense: query readiness device mismatch")
    stream = declaration.stream
    stream_device = getattr(stream, "device", None)
    if stream_device is None:
        raise KVLifecycleError("CORRUPT Dense: query readiness stream has no device")
    try:
        stream_device = torch.device(stream_device)
    except (TypeError, ValueError) as error:
        raise KVLifecycleError(
            "CORRUPT Dense: invalid query readiness stream device") from error
    if stream_device != device:
        raise KVLifecycleError(
            "CORRUPT Dense: query readiness stream device mismatch")
    source = declaration.source_ref()
    if source is not query:
        raise KVLifecycleError(
            "CORRUPT Dense: query readiness declaration belongs to another query")
    if (int(query.data_ptr()) != declaration.data_ptr
            or tuple(int(item) for item in query.shape) != declaration.shape
            or query.dtype != declaration.dtype
            or tuple(int(item) for item in query.stride()) != declaration.stride
            or int(query.storage_offset()) != declaration.storage_offset):
        raise KVLifecycleError(
            "CORRUPT Dense: query readiness declaration view mismatch")
    return declaration


def order_query_readiness(declaration, query, stream):
    """Order the declared producer work onto ``stream`` before any Q read.

    Returns ``"same_stream"`` or ``"producer_stream"``.  Raises
    ``KVLifecycleError`` if the dependency cannot be conveyed.
    """
    validate_query_readiness(declaration, query)
    producer = declaration.stream
    if producer == stream:
        return "same_stream"
    # Allocator lifetime registration comes BEFORE any consumer read: an Event
    # dependency orders execution but does not keep the producer storage alive.
    try:
        query.record_stream(stream)
    except BaseException as error:
        raise KVLifecycleError(
            "CORRUPT Dense: query readiness storage registration failed") from error
    try:
        with torch.cuda.device(query.device):
            event = torch.cuda.Event(enable_timing=False)
            event.record(producer)
        stream.wait_event(event)
    except BaseException as error:
        raise KVLifecycleError(
            "CORRUPT Dense: query readiness stream could not be ordered") from error
    return "producer_stream"
