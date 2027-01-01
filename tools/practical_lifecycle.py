"""Reconstruct the Native diagnostic's page and transfer dependencies offline.

Checks require the real fenced operations. An allocation, a host timestamp
or an active owner on its own is not evidence of completed device work.
"""
from collections import defaultdict

_COPIES = ("weight_h2d_begin", "weight_h2d_end", "weight_wait", "weight_retire")
_LAYOUTS = (("layer",), ("qkv", "o_proj", "gate_up", "down_proj"),
            ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))


def _check(ok, reason):
    if not ok:
        raise ValueError("Native lifecycle: " + reason)


def _int(value, minimum=0):
    _check(type(value) is int and value >= minimum, "invalid counter or identifier")
    return value


def _key(value):
    _check(isinstance(value, str) and value.strip(), "empty identifier")
    return value


def _page(e):
    return (_key(e["pool"]), _int(e["page_id"]), _int(e["generation"], 1),
            _int(e["owner_id"]), _int(e["logical_block"]))


def _schedule(steps, block):
    """Physical pages may vary. The logical writes and visible reads may not."""
    schedule, lengths = {}, {}
    for tick, step in enumerate(steps):
        _check(_int(step["tick"]) == tick and step["phase"] in ("prefill", "decode"),
               "invalid work order")
        owners = step["owners"]
        _check(owners and len(set(owners)) == len(owners), "missing or duplicate owners")
        writes, reads = set(), set()
        for owner, q, start in zip(owners, step["q_lengths"], step["start_positions"], strict=True):
            _int(owner)
            _int(q, 1)
            _check(_int(start) == lengths.get(owner, 0), "non-contiguous owner prefix")
            _check(step["phase"] != "decode" or (start > 0 and q == 1), "invalid Decode")
            lengths[owner] = start + q
            stop = (start + q + block - 1) // block
            writes.update((owner, i) for i in range(start // block, stop))
            reads.update((owner, i) for i in range(stop))
        schedule[tick] = dict(kv_write=writes, kv_last_read=reads)
    return schedule


class _Weights:
    def __init__(self):
        self.inflight = {}
        self.used = set()
        self.retired = {}
        self.live = {}
        self.ops = defaultdict(list)
        self.bytes = defaultdict(int)
        self.runtime = self.executing = None
        self.issued, self.consumed = [], []

    def record(self, e, key):
        name = e["name"]
        uid = _key(e["transfer_id"])
        runtime = _key(uid.partition(":")[0])
        if self.runtime is None:
            self.runtime = runtime
        _check(runtime == self.runtime, "changed weight runtime")
        stream = _int(e["stream"])
        size, slot = _int(e["nbytes"], 1), _int(e["slot"])
        op = _key(e["operation"])
        if name == _COPIES[0]:
            _check(uid not in self.used and slot not in self.live, "duplicate or busy weight slot")
            previous = self.retired.get(slot)
            if previous is not None:
                _check(_int(e["reuse_event_id"], 1) == previous, "wrong weight reuse event")
            else:
                _check(e.get("reuse_event_id") is None, "unobserved earlier slot use")
            self.used.add(uid)
            self.live[slot] = uid
            self.inflight[uid] = dict(index=0, copy=stream, spec=(key, slot, size, op))
            self.issued.append((key, uid))
            self.ops[key].append(op)
            self.bytes[key[0]] += size
        state = self.inflight[uid]
        _check(state["spec"] == (key, slot, size, op) and self.live[slot] == uid
               and _COPIES[state["index"]] == name, "changed transfer or ordering")
        state["index"] += 1
        if name == _COPIES[1]:
            _check(stream == state["copy"], "H2D stream changed")
            state["ready"] = _int(e["event_id"], 1)
        elif name == _COPIES[2]:
            _check(state["ready"] == _int(e["event_id"], 1), "missing H2D dependency")
            _check(self.executing is None, "overlapping transformer consumers")
            self.executing = (key, uid, op, stream)
            self.consumed.append((key, uid))
            state["compute"] = stream
        elif name == _COPIES[3]:
            _check(state["compute"] == stream, "weight consumer changed")
            _check(self.executing == (key, uid, op, stream), "consumer retired out of order")
            self.executing = None
            self.retired[slot] = _int(e["event_id"], 1)
            del self.live[slot], self.inflight[uid]

    def finish(self, keys):
        _check(not self.inflight and not self.live, "unretired H2D slot")
        _check(self.issued == self.consumed and
               [k for k, _ in self.issued] == sorted(k for k, _ in self.issued),
               "weight order disagrees with the executed layer order")
        layouts = {tuple(self.ops[key]) for key in keys}
        _check(len(layouts) == 1 and next(iter(layouts)) in _LAYOUTS, "incomplete weight stream")


def _vocab(entries, step, vocab_size, storage, boundaries):
    """Check chunk coverage and event handoff within each streamed head."""
    cursor = payload = 0
    size = tile = copy = compute = latest = waiting = slot = None
    slots = {}
    state = "idle"
    embedded = None
    recorded = set()
    first_consume, last_retire = boundaries
    for e in entries:
        name = e["name"]
        stream, event = _int(e["stream"]), _int(e["event_id"], 1)
        if name in {"vocab_embedding_ready", "vocab_head_input", "vocab_copy", "vocab_retire"}:
            _check(event not in recorded, "vocabulary event reused inside a work item")
            recorded.add(event)
        if name == "vocab_embedding_ready":
            _check(state == "idle", "duplicate embedding")
            state, embedded = "embedding", event
            payload += _int(e["nbytes"], 1)
        elif name == "vocab_embedding_wait":
            _check(state == "embedding" and embedded == event and e["sequence"] < first_consume,
                   "unordered embedding")
            state = "embedded"
        elif name == "vocab_head_input":
            _check(state in ("idle", "embedded") and storage != "resident", "unexpected streamed head")
            _check(e["sequence"] > last_retire and _int(step["stream"]) == stream,
                   "head before transformer completion or wrong norm producer")
            state, latest = "input", event
            size = _int(e["vocab_size"], 1)
            _check(vocab_size is None or size == vocab_size, "wrong vocabulary")
        elif name == "vocab_head_wait":
            _check(state == "input" and latest == event, "missing norm to head wait")
            state, compute = "ready", stream
        elif name == "vocab_reuse":
            waiting = _int(e["slot"])
            _check(state == "ready" and copy == stream and slots.get(waiting) == event,
                   "head overwrite before retirement")
            state = "reuse"
        elif name == "vocab_copy":
            nxt, dest = _int(e["tile"]), _int(e["slot"])
            _check(state in ("ready", "reuse", "copy") and copy in (None, stream)
                   and _int(e["start"]) == cursor < _int(e["end"]) <= size, "head chunk gap")
            if state == "copy":
                _check((nxt, dest) == (tile, slot), "interleaved head tile")
            else:
                _check(nxt == (0 if tile is None else tile + 1), "head tiles out of order")
                _check((waiting == dest if state == "reuse" else dest not in slots),
                       "missing head reuse wait")
            cursor, tile, slot, copy, latest, state = e["end"], nxt, dest, stream, event, "copy"
            payload += _int(e["nbytes"], 1)
        elif name in ("vocab_copy_wait", "vocab_retire"):
            _check((_int(e["tile"]), _int(e["slot"]), stream) == (tile, slot, compute),
                   "wrong head consumer")
            if name == "vocab_copy_wait":
                _check(state == "copy" and event == latest, "missing head copy dependency")
                state = "consume"
            else:
                _check(state == "consume", "retired unconsumed head slot")
                slots[slot] = latest = event
                state = "ready"
        elif name == "vocab_drained":
            _check(state == "ready" and event == latest and size == cursor, "head incomplete")
            state = "drained"
        else:
            raise ValueError("unknown vocabulary event")
    projected = any(t["name"] == "logits" for t in step.get("tensors", ()))
    expected = storage == "streamed" and projected
    _check(state in ("idle", "embedded", "drained") and (storage is None or expected == (state == "drained")),
           "missing streamed head lifecycle or logit projection")
    return payload


def _validate(events, steps, layers, block_size, vocab_size, head_storage, page_count):
    _check(head_storage in (None, "resident", "streamed"), "invalid head storage")
    vocab = defaultdict(list)
    _check(steps and events, "no observations")
    schedule = _schedule(steps, _int(block_size, 1))
    keys = {(tick, i) for tick in schedule for i in range(_int(layers, 1))}
    live, bound, last, used, pending, history = {}, {}, {}, set(), {}, set()
    writes, reads, consumer = {}, set(), {}
    weights = _Weights()
    last_seq, last_ns = -1, 0
    allocs = reused = waits = 0
    page_limit = _int(page_count, 1) if page_count is not None else 2**31
    requested = set().union(*(row["kv_write"] for row in schedule.values()))
    pools, ids = set(), {}
    observed = []
    boundaries = {}
    for e in events:
        seq, ns = _int(e["sequence"]), _int(e["host_ns"], 1)
        _check(seq > last_seq and ns >= last_ns, "out-of-order host observations")
        last_seq, last_ns = seq, ns
        name = e["name"]
        if e.get("event_id") is not None:
            eid = _int(e["event_id"], 1)
            family = ("ready" if name in ("weight_h2d_end", "weight_wait") else
                      "free" if name == "weight_retire" else name.partition("_")[0])
            _check(ids.setdefault(eid, family) == family, "aliased completion event")
        if name.startswith("vocab_"):
            _check(_int(e["tick"]) in schedule, "unbound vocabulary step")
            vocab[e["tick"]].append(e)
            continue
        if name in ("kv_allocate", "kv_release"):
            p = _page(e)
            physical, logical = p[:2], p[3:]
            pools.add(p[0])
            _check(len(pools) == 1 and p[1] < page_limit and logical in requested,
                   "unknown pool, out-of-range slot or unscheduled allocation")
            if name == "kv_allocate":
                _check(physical not in live and logical not in bound and logical not in history,
                       "page already assigned or stale owner")
                _check(p[2] == last.get(physical, 0) + 1, "incorrect page generation")
                reused += int(physical in last)
                allocs += 1
                last[physical], live[physical], bound[logical] = p[2], p, p
                history.add(logical)
            else:
                _check(live.get(physical) == p and bound.get(logical) == p, "foreign release")
                _check(not any(p in v[2] for v in pending.values()), "release before last wait")
                del live[physical], bound[logical]
            continue
        if name in _COPIES or name in ("kv_write", "kv_last_read"):
            key = (_int(e["tick"]), _int(e["layer"]))
            _check(key in keys, "work item or layer out of bounds")
            if name in _COPIES:
                _check(e["phase"] == steps[key[0]]["phase"], "weight phase changed")
                weights.record(e, key)
                if name == "weight_wait":
                    boundaries.setdefault(key[0], [seq, None])
                elif name == "weight_retire":
                    boundaries[key[0]][1] = seq
                continue
        elif name not in ("kv_wait", "kv_stream_wait"):
            _check(not name.startswith(("kv_", "weight_")), "unknown lifecycle event")
            continue
        oid, stream, event = _key(e["operation_id"]), _int(e["stream"]), _int(e["event_id"], 1)
        pages = tuple(_page(x) for x in e["pages"])
        _check(pages and len(set(pages)) == len(pages)
               and all(live.get(p[:2]) == p for p in pages), "stale or foreign page")
        spec = (_int(e["layer"]), stream, pages, event)
        if name in ("kv_wait", "kv_stream_wait"):
            _check(pending.get(oid) == spec, "completion without matching operation")
            if name == "kv_wait":
                waits += 1
                del pending[oid]
            else:
                _check(oid in writes.values() and oid not in consumer, "unexpected stream wait")
                consumer[oid] = _int(e["target_stream"])
            continue
        _check(oid not in used and all(v[-1] != event for v in pending.values()),
               "duplicate operation or completion event reused before drain")
        _check({p[3:] for p in pages} == schedule[key[0]][name], "page coverage or owner mismatch")
        if name == "kv_write":
            _check(key not in writes, "duplicate write")
            writes[key] = oid
        else:
            _check(key in writes and key not in reads, "missing write or duplicate attention")
            before = writes[key]
            _check(before not in pending or consumer.get(before) == stream,
                   "attention lacks append dependency")
            reads.add(key)
        # In DenseRank the attention call occurs while consuming either
        # the packed layer unit or o_proj (after the three QKV projections).
        current = weights.executing
        _check(current and current[0] == key and current[2] in ("layer", "o_proj")
               and current[3] == stream, "KV outside its ordered weight consumer")
        observed.append((key, name))
        used.add(oid)
        pending[oid] = spec
    _check(allocs and not live and not bound and not pending, "undrained page or fence")
    _check(set(writes) == reads == keys and waits == 2 * len(keys), "incomplete KV trace")
    _check(observed == [(k, op) for k in sorted(keys) for op in ("kv_write", "kv_last_read")],
           "KV layer operation order changed")
    weights.finish(keys)
    transfers = [_vocab(vocab[i], steps[i], vocab_size, head_storage, boundaries[i]) for i in schedule]
    return dict(passed=True, qualification=False, pages=allocs, reuses=reused,
                kv_writes=len(writes), reads=len(reads), waits=waits,
                vocab_payload_bytes=transfers, h2d_transfers=len(weights.used),
                h2d_payload_bytes=[weights.bytes[i] for i in schedule])


def validate_lifecycle(events, *, steps, layers, block_size, vocab_size=None, head_storage=None, page_count=None):
    """Fail closed on malformed captures. No device or framework imports."""
    try:
        return _validate(events, steps, layers, block_size, vocab_size, head_storage, page_count)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as err:
        raise ValueError("Native lifecycle: incomplete evidence") from err
