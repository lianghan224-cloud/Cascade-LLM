"""Reconcile the CUDA PP page observations with the scheduled live rows.

A layer owns one append event and one read event over the life of the KV
runtime. A new submission has its own operation ID even on a reused event.
A drain outside the observed stage need not produce a tap. Keep only the
latest observed submissions per layer, including those still pending at a
microbatch boundary. No CUDA or tensor dependency here.
"""
from uuid import UUID

from .t06_gemm_proof import _fields, _int, _need


SUBMISSIONS = ("kv_write", "kv_last_read")
WAITS = ("kv_wait", "kv_stream_wait")
POINTS = frozenset(SUBMISSIONS + WAITS + ("kv_allocate", "kv_release"))
_CONTEXT = ("operation_id", "event_id", "stream", "layer", "pages")


def _handle(n):
    return _int(n) and n < 2**64


def _scope(job, done, page_size):
    # stage_done.kv_pages was checked against the rank allocator and its
    # prior generations. Owners are private, without prefix deduplication.
    allocate, append, visible = [], [], []
    for owner, start, slots in zip(job["ids"], job["starts"], done["kv_pages"], strict=True):
        boundary = (start+page_size-1)//page_size
        for logical, (physical, generation) in enumerate(slots):
            page = dict(owner_id=owner, logical_block=logical, page_id=physical, generation=generation)
            visible.append(page)
            if logical >= start//page_size:
                append.append(page)
            if logical >= boundary:
                allocate.append(page)
    return allocate, append, visible


class KVReceipts:
    """Bounded per-rank state, reused across microbatches on a single stage."""

    def __init__(self):
        self.epoch = 0
        self.pool = None
        self.events = {}
        self.owners = {}
        self.current = {}
        self.waited = set()

    def _operation(self, op, kind):
        # OwnershipManager also consumes epochs during unobserved drains.
        prefix = "kv-" + kind + "-"
        _need(type(op) is str and op.startswith(prefix), "wrong KV operation kind")
        value = op[len(prefix):]
        _need(value.isascii() and value.isdigit() and value[0] != "0" and int(value) > self.epoch,
              "stale KV operation epoch")
        self.epoch = int(value)

    def _page(self, row, expected):
        pool = row["pool"]
        if self.pool is None:
            _need(type(pool) is str, "invalid KV pool")
            identity = UUID(pool)
            _need(identity.hex == pool and identity.version == 4, "invalid KV pool UUID")
            self.pool = pool
        _need(pool == self.pool, "KV pool changed")
        _fields(row, expected, "KV page ownership and generation")

    def allocations(self, rows, job, done, page_size):
        allocate, _, _ = _scope(job, done, page_size)
        _need(len(rows) == len(allocate), "incomplete CPU KV allocation")
        for row, expected in zip(rows, allocate, strict=True):
            self._page(row, expected)

    def _publish(self, row, label, layer, expected, stream):
        write = label == "kv_write"
        kind = "append" if write else f"attention_layer_{layer}"
        self._operation(row["operation_id"], kind)
        event = row["event_id"]
        slot = label, layer
        _need(_handle(event) and self.events.setdefault(slot, event) == event
              and self.owners.setdefault(event, slot) == slot, "changed or aliased KV completion event")
        _fields(row, dict(layer=layer, stream=stream), "KV layer execution")
        _need(len(row["pages"]) == len(expected), "wrong KV page count")
        for page, wanted in zip(row["pages"], expected, strict=True):
            self._page(page, wanted)
        self.current[event] = {k: row[k] for k in _CONTEXT}
        self.waited.discard(event)

    def _wait(self, row, pending):
        event = row["event_id"]
        _need(_handle(event) and event in self.current, "orphan or repeated KV wait")
        _fields(row, self.current[event], "KV wait differs from submission")
        if row["point"] == "kv_wait":
            # Draining an append before the current read and a stream wait
            # on that append are alternatives. A later drain is legal.
            _need(event != pending or event not in self.waited, "duplicate append dependency")
            self.epoch += 1  # mark_completed consumes an operation epoch
            del self.current[event]
            self.waited.discard(event)
        else:
            _need(event == pending and event not in self.waited, "wrong KV append dependency")
            _fields(row, dict(target_stream=row["stream"]), "KV wait on another stream")
            self.waited.add(event)

    def stage(self, rows, job, done, page_size, layers, streams, transfer):
        allocate, append, visible = _scope(job, done, page_size)
        queue = iter((layer, point) for layer in range(layers)
                     for point in (*SUBMISSIONS, "attention_route"))
        pending = None
        awaiting_route = False
        allocated = 0
        for row in rows:
            point = row.get("point", row["event"])
            _need(not awaiting_route or point == "attention_route", "interrupted KV read publication")
            if point in WAITS:
                self._wait(row, pending)
                continue
            if point == "kv_allocate":
                _need(pending is None and allocated < len(allocate), "unexpected KV growth")
                self._page(row, allocate[allocated])
                allocated += 1
                continue
            expected = next(queue, None)
            _need(expected is not None and point == expected[1], "KV submission or route out of order")
            layer = expected[0]
            if point == "attention_route":
                _fields(row["route"], dict(layer=layer), "KV attention route layer")
                # record_attention_kernel and _attention_completion_fence
                # publish two distinct fences consecutively with no drain.
                _fields(row["route"], dict(completion_fence_id=f"kv-attention_call-{self.epoch+1}"),
                        "KV completion after the attention kernel")
                self.epoch += 1
                awaiting_route = False
                continue
            stream = row["stream"]
            _need(_int(stream, 0) and stream < 2**64 and streams.setdefault(0, stream) == stream
                  and (transfer is None or stream == transfer[1])
                  and all(v != stream for k, v in streams.items() if type(k) is int and k > 0),
                  "wrong KV compute stream")
            write = point == "kv_write"
            _need(allocated == len(allocate), "incomplete KV page allocation")
            if not write:
                # begin_attention_kernel waits on the current append event if
                # it was not already drained and unpinned by this stage.
                _need(pending not in self.current or pending in self.waited, "unobserved append dependency")
            self._publish(row, point, layer, append if write else visible, stream)
            pending = row["event_id"] if write else None
            awaiting_route = not write
        _need(next(queue, None) is None, "missing KV append, read or route")


def checked_cpu_pages(entries, limits):
    """Bring the metadata-only CPU archive up to the rank page-map contract.

    This reader runs on ordinary records with observations, not on the timing
    protocol. Reuse just its physical extent, uniqueness and generation test.
    """
    from .t08_timing_trace import _pages

    tracker = KVReceipts()
    live, used, generations = {}, set(), {}
    positions, leases = {}, {}
    epoch = 0
    ticket = None
    for row in entries:
        name = row["event"]
        if name == "admitted":
            rid = row["request_id"]
            epoch += 1
            _need(ticket is None and _int(rid, 0) and rid not in live, "overlapping CPU admission")
            _fields(row, dict(epoch=epoch), "CPU generation")
            live[rid], positions[rid], leases[rid] = [], 0, epoch
        elif name == "stage_start":
            _need(ticket is None, "overlapping CPU ticket")
            ticket, taps = row, []
            for rid, generation, start in zip(row["ids"], row["epochs"], row["starts"], strict=True):
                _need(_int(rid, 0) and rid in live and _int(generation) and generation == leases[rid]
                      and _int(start, 0) and start == positions[rid], "stale CPU page owner")
        elif name == "tap" and row["point"] in POINTS:
            _need(ticket is not None and row["point"] == "kv_allocate", "unexpected CPU KV event")
            taps.append(row)
        elif name == "stage_done":
            _need(ticket is not None, "unbound CPU page map")
            stops = [a+q for a, q in zip(ticket["starts"], ticket["lengths"], strict=True)]
            _fields(row, dict(ids=ticket["ids"], kv_lengths=stops), "CPU KV position")
            _pages(row, live, used, generations, limits)
            tracker.allocations(taps, ticket, row, limits["page_size"])
            positions.update(zip(row["ids"], stops, strict=True))
            ticket = None
        elif name in ("terminal", "released"):
            rid = row["id"]
            _need(ticket is None and _int(rid, 0) and rid in live, "unknown CPU page owner")
            for page, _ in live.pop(rid):
                used.remove(page)
            _fields(row, dict(epoch=leases.pop(rid), free_pages=limits["page_count"]-len(used)),
                    "CPU page retirement")
            del positions[rid]
        yield row
    _need(ticket is None and not live and not used, "incomplete CPU page retirement")
