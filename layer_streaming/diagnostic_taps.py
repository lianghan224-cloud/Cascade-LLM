"""Opt-in observation points for the supervised Native diagnostic.

No profiler, tensor copy, synchronization or device query is performed by
this module. The collector owns tensor lifetime and its resource limit.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_receiver = ContextVar("cascade_observer", default=None)
_work = ContextVar("cascade_work", default=None)


def enabled():
    return _receiver.get() is not None


def receiver():
    return _receiver.get()


@contextmanager
def diagnostic_taps(callback):
    if not callable(callback):
        raise TypeError("diagnostic receiver must be callable")
    token = _receiver.set(callback)
    job = _work.set(None)
    try:
        yield
    finally:
        _work.reset(job)
        _receiver.reset(token)


def emit(name, *, tensor=None, **metadata):
    fn = _receiver.get()
    if fn is not None:
        fn(name, tensor=tensor, **metadata)


def begin_layer(meta, layer):
    """Bind immutable host scheduling data, never infer positions from padding."""
    _work.set((meta, layer))


def tensor_point(name, value, *, layout, meta=None, layer=None, selection=None):
    if meta is None:
        meta, layer = _work.get()
    owners, lengths, starts = meta.request_ids, meta.query_lengths, meta.starts
    if selection is not None:
        owners = tuple(owners[i] for i in selection)
        starts = tuple(starts[i] + lengths[i] - 1 for i in selection)
        lengths = (1,) * len(selection)
    emit(name, tensor=value, layer=layer, phase=meta.phase, layout=layout,
         owner_ids=owners, q_lengths=lengths, start_positions=starts)


def gathered(owner, key, value, groups):
    """Read the exact operands selected by Gather, including previous pages."""
    meta, layer = _work.get()
    i = meta.request_ids.index(owner)
    start, count = meta.starts[i], meta.query_lengths[i]
    if key.shape[2] != start + count or key.shape != value.shape:
        raise ValueError("gathered rows disagree with scheduled prefix")
    for suffix, data in (("k", key), ("v", value)):
        heads = data[:, ::groups]
        emit("kv_visible_" + suffix, tensor=heads, layer=layer, phase=meta.phase,
             layout="BHTD", owner_ids=(owner,), q_lengths=(start + count,),
             kv_lengths=(start + count,), start_positions=(0,))
        emit("kv_read_" + suffix, tensor=heads[0, :, start:].transpose(0, 1),
             layer=layer, phase=meta.phase, layout="THD", owner_ids=(owner,),
             q_lengths=(count,), start_positions=(start,))


def page_fields(handle, mapping):
    if len(mapping) != 3 or mapping[0] != "request":
        raise ValueError("diagnostic requires request-private page ownership")
    return dict(owner_id=mapping[1], logical_block=mapping[2],
                page_id=handle.page_id, generation=handle.generation,
                pool=handle.pool_uuid)


def fence_point(name, pool, layer, fence, stream=None):
    """Associate the actual completion event with its operation and generation."""
    if not enabled() or fence.cuda_event is None:
        return
    if stream is not None:
        pages = []
        for handle in fence.source_handles:
            mapping, = pool.descriptor(handle).logical_mappings
            pages.append(page_fields(handle, mapping))
        context = dict(operation_id=fence.operation_id, layer=layer,
                       stream=int(stream.cuda_stream),
                       event_id=int(fence.cuda_event.cuda_event), pages=pages)
        # A reused CUDA event has a separate operation ID on each submission.
        fence._diagnostic_record = context
    else:
        context = getattr(fence, "_diagnostic_record", None)
        if context is None:
            raise ValueError("wait lacks a captured completion event")
    emit(name, **context)


def stream_wait(fence, stream):
    if enabled():
        emit("kv_stream_wait", **fence._diagnostic_record,
             target_stream=int(stream.cuda_stream))


def transfer(callback, name, runtime, unit, slot, stream, event=None, reuse=None, nbytes=None):
    """Called on the actual copy worker or the matching compute consumer."""
    if nbytes is None:
        nbytes = runtime._transfer_ledger.copies[unit.unit_id].bytes
    callback(name, tensor=None, layer=unit.layer_index, slot=slot,
             transfer_id=f"{runtime._runtime_identity}:{runtime._completed_work_items}:{unit.unit_id}",
             nbytes=nbytes, stream=int(stream.cuda_stream),
             phase=runtime._diagnostic_phase, operation=unit.operation,
             event_id=int(event.cuda_event) if event is not None else None,
             reuse_event_id=int(reuse.cuda_event) if reuse is not None else None)


def vocab(name, stream, event, **metadata):
    if enabled():
        emit("vocab_" + name, stream=int(stream.cuda_stream),
             event_id=int(event.cuda_event), **metadata)
