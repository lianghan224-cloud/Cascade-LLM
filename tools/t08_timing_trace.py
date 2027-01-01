"""Replay of uninstrumented loopback windows. Only rank-local clock comparisons.

The service protocol consumes one complete prompt, then one input per decode.
It cannot attest GPU overlap. A result closes a slot for collection, but the
scheduler cannot issue new work until the entire window has been committed.
"""
from collections import defaultdict
from itertools import accumulate

from .practical_device import require
from .t06_gemm_proof import _fields, _int, _same
from .t07_selection import digest
from .t08_protocol import PERFORMANCE, wire_receipt


def _ticket(c, limits):
    ids = c["ids"]
    require(type(ids) is list and 0 < len(ids) <= limits["max_batch_size"]
            and all(type(c[k]) is list and len(c[k]) == len(ids)
                    and all(_int(x, int(k in ("epochs", "lengths"))) for x in c[k])
                    for k in ("ids", "epochs", "starts", "lengths", "tokens"))
            and len(set(ids)) == len(ids) and _int(c["step"], 0)
            and sum(c["lengths"]) <= limits["max_work_item_tokens"]
            and max(c["lengths"]) <= limits["prefill_chunk_tokens"], "invalid timed work item")
    ends = [n - 1 for n in accumulate(c["lengths"])]
    _fields(c, dict(input_end_rows=ends, valid_rows=ends, head_rows=ends,
                    delivered_rows=ends, cancelled=[]), "timed ordinary delivery")
    intent = {k: c[k] for k in ("step", "microbatch", "phase", "ids", "epochs", "starts", "lengths")}
    stops = [p + n for p, n in zip(c["starts"], c["lengths"], strict=True)]
    return dict(intent, input_end_rows=ends, valid_rows=ends, head_rows=ends), stops, digest(
        dict(intent, rows=digest([ends, ends, ends])))


def _windows(log, commits, capacity, steps):
    """begin_step -> (compute, enqueue)* -> collect all -> consume all."""
    step, dispatched = -1, 0
    active = committing = None
    members, owners, pending, consumed = set(), set(), set(), set()
    collecting = False
    for row in log:
        name, i = row["event"], row.get("microbatch")
        if name == "stage_start":
            if members == consumed:
                step += 1
                members, owners, pending, consumed = set(), set(), set(), set()
                collecting = False
            require(active is None and not collecting and i == dispatched and i in commits
                    and not owners.intersection(commits[i]["ids"]) and len(members) < capacity,
                    "out-of-order PP dispatch, dependent owner or busy window")
            _fields(row, dict(step=step), "PP scheduler")
            active = i
            owners.update(commits[i]["ids"])
            dispatched += 1
        elif name == "inflight":
            require(i == active and i not in members and not collecting, "unmatched PP inflight")
            active = None
            members.add(i)
            pending.add(i)
            _fields(row, dict(step=step, count=len(pending), capacity=capacity), "PP inflight")
        elif name in ("ack", "transfer_complete", "result"):
            require(active is None and i in pending, "early, duplicate or foreign PP result")
            collecting = True
            if name == "result":
                pending.remove(i)
        elif name in ("commit", "token", "last_consume"):
            require(collecting and active is None and not pending and i in members - consumed,
                    "PP commit or consumption before complete result set")
            if name == "commit":
                require(committing is None, "interleaved PP commit blocks")
                committing = i
            else:
                require(committing == i, "unbound PP delivery or consumption")
                if name == "last_consume":
                    consumed.add(i)
                    committing = None
        elif name in ("admitted", "terminal", "drained"):
            require(active is None and members == consumed and not pending, "unfinished PP window")
    require(members == consumed and active is None and committing is None and not pending and dispatched == len(commits)
            and _int(steps) and steps == step + 1, "missing PP work or wrong scheduler step count")


def _packet(events, ticket, rank, count, wire, opened, frame, hidden, device):
    """Per-ticket dependencies, without imposing completion order on unrelated tickets."""
    t, stops, bound = ticket
    step, i, ids, ends = t["step"], t["microbatch"], t["ids"], t["valid_rows"]
    k = opened["limits"]["top_k"]
    returned = len(ids) * k * (4 + 8)  # fp32 scores, int64 indices
    final = rank == count - 1
    it = iter(events)

    def take(event, **fields):
        row = next(it, None)
        require(row is not None and row["event"] == event, f"expected timed {event} at rank {rank}, batch {i}")
        _fields(row, fields, f"timed {event}")
        return row

    def tensor(direction):
        from .t08_event_fields import activation_fields
        row = take("activation_" + direction)
        shape = row["shape"]
        require(type(shape) is list and len(shape) == 3 and _int(shape[-1]), "invalid timed activation")
        width = hidden.get("width")
        require(_int(width), "missing trusted timed activation width")
        _fields(row, activation_fields(t, width, rank, direction), "timed activation geometry")

    if rank and wire:
        take("transfer_complete", direction="recv")
    stage = take("stage_start", **t)
    require(_int(stage.get("thread")), "invalid timed execution thread")
    if rank:
        tensor("recv")
    if device == "cuda":
        take("precision", thread=stage["thread"])
    if final:
        take("candidate_ready", step=step, ids=ids, valid_rows=ends, nbytes=returned, outcome="candidates")
    take("stage_done", **t, thread=stage["thread"], kv_lengths=stops, layer_start=opened["layer_start"],
         layer_stop=opened["layer_stop"], logits_file=None)
    if rank:
        take("last_consume", source="activation")
    if not final:
        tensor("send")
    if rank and wire:
        if final:
            take("return_posted")
        else:
            cap = opened["limits"]["max_inflight"]
            posted = take("middle_forward_posted", capacity=cap)
            # A completed asynchronous send can stay queued until the next reap.
            require(_int(posted["count"]) and posted["count"] <= cap, "invalid timed middle queue")
            take("transfer_complete", direction="forward")
        take("transfer_complete", direction="reply")
    if not rank:
        if wire:
            take("forward_posted", step=step, reserved_replies=count-1,
                 reserved_reply_bytes=(count-1)*frame, reserved_return_bytes=returned)
        take("inflight", step=step)
        if wire:
            for source in range(1, count):
                ack = take("ack", source_rank=source)
                reply = dict(work=bound, step=step, microbatch=i, kv_lengths=stops, consumed=True)
                if source == count - 1:
                    reply.update(ids=ids, shape=[len(ids), k], dtypes=["torch.float32", "torch.int64"],
                                 outcome="candidates")
                _fields(ack, dict(reply=reply), "timed ACK")
            take("transfer_complete", direction="forward")
        take("result", ids=ids, outcome="candidates")
        commit = take("commit", **t)
        limit = PERFORMANCE["prompt_tokens"] + PERFORMANCE["output_tokens"]
        for rid, epoch, stop, token in zip(ids, t["epochs"], stops, commit["tokens"], strict=True):
            take("token", id=rid, epoch=epoch, position=stop-1, token=token,
                 next_input=token if stop + 1 < limit else None)
        take("last_consume", source="candidates")
    require(next(it, None) is None, f"extra timed evidence at rank {rank}, batch {i}")


def _pages(row, live, used, generations, limits):
    require(type(row["kv_pages"]) is list and len(row["kv_pages"]) == len(row["ids"]),
            "missing timed KV page maps")
    size = limits["page_size"]
    for rid, n, pages in zip(row["ids"], row["kv_lengths"], row["kv_pages"], strict=True):
        old = live[rid]
        require(type(pages) is list and len(pages) == (n + size - 1) // size
                and _same(pages[:len(old)], old), "wrong timed KV extent or replaced live page")
        for h in pages[len(old):]:
            require(type(h) is list and len(h) == 2 and _int(h[0], 0) and h[0] < limits["page_count"]
                    and h[0] not in used and _int(h[1]) and h[1] == generations.get(h[0], 0) + 1,
                    "aliased or stale timed page")
            used.add(h[0])
            generations[h[0]] = h[1]
        live[rid] = pages


def _remote(log, wire, last, tickets):
    """One compute driver. Middle stages may retire sends during the next compute."""
    current, step, owned, active = None, -1, [], set()
    previous_count, minimum = 0, 1
    next_batch = 0
    for row in log:
        name, i = row["event"], row.get("microbatch")
        if i is None:
            require(current is None and not owned, "unretired PP work at remote control")
            previous_count = 0
            continue
        if wire and not last and name == "transfer_complete" and row["direction"] != "recv":
            require(owned and owned[0] == i, "out-of-order PP middle retirement")
            if row["direction"] == "reply":
                owned.pop(0)
            continue
        if (wire and name == "transfer_complete" and row["direction"] == "recv") or (
                not wire and name == "stage_start"):
            require(current is None and i == next_batch, "overlapping PP stage work")
            new_step = tickets[i][0]["step"]
            if step != new_step:
                require(not owned, "unretired PP sends at step boundary")
                step, previous_count = new_step, 0
                active.clear()
            current = i
            # The driver reaps exactly once, before the receive. A reply
            # during compute stays in the physical queue through submit.
            minimum = len(owned) + 1
            next_batch += 1
        require(i == current, "interleaved PP remote compute")
        if name == "stage_start":
            require(not active.intersection(row["ids"]), "PP remote owner already dispatched")
            active.update(row["ids"])
        if name == "middle_forward_posted":
            owned.append(i)
            require(_int(row["count"]) and minimum <= row["count"] <= previous_count + 1,
                    "inconsistent PP send occupancy")
            previous_count = row["count"]
            current = None
        if ((wire and last and name == "transfer_complete" and row["direction"] == "reply")
                or (not wire and name == ("last_consume" if last else "activation_send"))):
            current = None
    require(current is None and not owned and next_batch == len(tickets), "PP worker not idle")


def _lifetime(log, rank, limits, tickets):
    live, used, generations, epochs, positions = {}, set(), {}, {}, {}
    prompt = PERFORMANCE["prompt_tokens"]
    capacity = prompt + PERFORMANCE["output_tokens"]
    release = "released" if rank else "terminal"
    last = -1
    for row in log:
        name = row["event"]
        require(_int(row["time_ns"], 0) and row["time_ns"] >= last and _int(row["thread"]),
                "invalid rank-local timed clock or thread")
        last = row["time_ns"]
        if name == "admitted":
            rid = row["request_id"]
            _fields(row, dict(capacity=capacity, prompt_length=prompt, epoch=len(epochs)+1), "timed admission")
            require(_int(rid, 0) and rid not in epochs and len(live) < limits["max_active"]
                    and capacity <= limits["max_context_tokens"], "invalid timed admission")
            epochs[rid], live[rid], positions[rid] = row["epoch"], [], 0
        elif name in ("stage_start", "stage_done"):
            t, stops, _ = tickets[row["microbatch"]]
            for rid, epoch, start, n, stop in zip(t["ids"], t["epochs"], t["starts"], t["lengths"],
                                                  stops, strict=True):
                require(rid in live and epoch == epochs[rid] and start == positions[rid] and stop < capacity
                        and (t["phase"], n) == (("decode", 1) if start else ("prefill", prompt)),
                        "stale timed generation or discontinuous position")
                if name == "stage_done":
                    positions[rid] = stop
            if name == "stage_done":
                _pages(row, live, used, generations, limits)
        elif name == release:
            rid = row["id"]
            require(_int(rid, 0) and rid in live and positions[rid] == capacity-1, "early timed release")
            for page, _ in live.pop(rid):
                used.remove(page)
            _fields(row, dict(epoch=epochs[rid], free_pages=limits["page_count"]-len(used)), "timed release")
        elif name == "drained":
            require(not live and not used and row is log[-1], "late activity or timed owners at drain")
            _fields(row, dict(owners=0, free_pages=limits["page_count"], page_count=limits["page_count"]),
                    "timed drain")
    return epochs


def bind_service(job, manifest):
    """Bind a caller-supplied model to the separately enrolled service and rank cuts."""
    counts = job["work"]["layer_counts"]
    if manifest is None and len(counts) == 1:
        return
    require(type(manifest) is dict and digest(manifest) == job["inputs"]["manifest"],
            "missing or unrelated service model manifest")
    require(len(job["ranks"]) == len(counts), "wrong timed model rank count")
    begin = 0
    for rank, n in enumerate(counts):
        require(_int(n), "invalid timed layer count")
        _fields(job["ranks"][rank], dict(rank=rank, begin=begin, end=begin+n), "timed model partition")
        begin += n


def _activation(manifest, counts):
    """Never take a physical dimension from the trace being checked.

    The caller supplies the approved standalone model. Revalidate its Dense
    geometry against the actual tensor headers, including every rank cut.
    """
    from .t08_model import _geometry, _required, logical_tensors
    require(type(manifest) is dict and manifest.get("schema") == "cascade.t08.model.v1",
            "missing trusted timing model manifest")
    geometry = _geometry(manifest["config"])
    require(_same(manifest["geometry"], geometry) and all(_int(n) for n in counts)
            and geometry["layers"] == sum(counts), "wrong timed model geometry or layer coverage")
    tensors = logical_tensors(manifest)
    require(type(tensors) is dict, "missing timed model tensor headers")
    remaining = set(tensors)
    for name, shape in _required(geometry):
        require(name in remaining, "missing timed model projection")
        _fields(tensors[name], dict(shape=shape, dtype="BF16"), "timed model projection")
        remaining.remove(name)
    require(not remaining, "unexpected timed model projection")
    return {"width": geometry["hidden"]}


def _ticket_thread(events, rank, count, wire, driver, sender):
    """One worker per ticket. Remote middle sends run on a separate single-worker executor."""
    worker = next(r["thread"] for r in events if r["event"] == "stage_start")
    require(not (wire and rank) or worker == driver, "foreign timed stage worker")
    for row in events:
        if (wire and 0 < rank < count - 1 and row["event"] == "transfer_complete"
                and row["direction"] in ("forward", "reply")):
            if sender is None:
                sender = row["thread"]
            require(row["thread"] == sender != worker, "foreign timed middle send completion")
        else:
            require(row["thread"] == worker, "foreign timed ticket worker")
    return sender


def verify_windows(logs, commits, work, result, ready, *, manifest=None):
    """Replay the actual service traces, including local and multi-process cuts."""
    limits = logs[0][0]["limits"]
    require(all(_int(n) for n in limits.values()) and logs and _int(result["microbatches"])
            and len(commits) == result["microbatches"], "invalid timed limits or count")
    tickets = {i: _ticket(c, limits) for i, c in commits.items()}
    count = len(logs)
    wire = count > 1 and not work.get("local")
    frame = None
    if wire:
        receipt = wire_receipt(work, limits, work["session"])
        frame = receipt["frame_bytes"]
    hidden = {}
    if count > 1 or manifest is not None:
        require(len(work["layer_counts"]) == count, "timed model rank count mismatch")
        hidden = _activation(manifest, work["layer_counts"])
    if work["device"] == "cuda":
        from .t08_precision import check_logs
        check_logs(logs, work)
    for rank, log in enumerate(logs):
        packets = defaultdict(list)
        administrative = ["rank_open"]
        if wire:
            administrative.append("connected")
            _fields(log[1], dict(event="connected", control="gloo", ordered_ranks=list(range(count)),
                                activation="nccl" if work["device"] == "cuda" else "gloo",
                                **receipt),
                    "timed PP peers")
        if not rank:
            administrative.append("listening")
            require(ready["host"] == "127.0.0.1" and _int(ready["port"]) and ready["port"] <= 65535,
                    "invalid timing endpoint")
            _fields(log[len(administrative)-1], dict(host=ready["host"], port=ready["port"]), "timed endpoint")
        require([r["event"] for r in log[:len(administrative)]] == administrative
                and log[-1]["event"] == "drained", "invalid timed startup or drain boundary")
        controls = {"admitted", "released"} if rank else {"admitted", "terminal", "client_input", "service_write"}
        for row in log[len(administrative):-1]:
            name = row["event"]
            if name in controls:
                require("microbatch" not in row, "timed control with batch identity")
                continue
            i = row.get("microbatch")
            require(_int(i, 0) and i in commits, f"unbound timed event {name}")
            packets[i].append(row)
        require(packets.keys() == commits.keys(), "missing timed packet")
        sender = None
        for i, events in packets.items():
            _packet(events, tickets[i], rank, count, wire, log[0], frame, hidden, work["device"])
            sender = _ticket_thread(events, rank, count, wire, log[0]["thread"], sender)
        epochs = _lifetime(log, rank, limits, tickets)
        if not rank:
            first = epochs
            _windows(log, commits, limits["max_inflight"], result["steps"])
        else:
            _remote(log, wire, rank == count - 1, tickets)
            require(epochs == first, "timed ranks disagree on admissions")
