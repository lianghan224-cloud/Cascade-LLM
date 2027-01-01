"""Shared CLI receipt and ordered stage checks. No device or model access."""
from collections import Counter, defaultdict
from itertools import accumulate

from .t06_gemm_proof import _fields, _int, _need, _parse, _same


def _entries(path, session, rank, *, last_rank=None, timing=False):
    from .t08_event_fields import validate_event
    prior, pid, cpu = -1, None, False
    with path.open("rb") as handle:
        for line in handle:
            row = _parse(line)
            if pid is None:
                _need(type(row) is dict, "invalid PP event")
                cpu, pid = row.get("local_device") == "cpu", row.get("pid")
            validate_event(row, last_rank=last_rank, timing=timing, cpu=cpu)
            _fields(row, dict(session=session, rank=rank, pid=pid), "PP trace identity")
            _need(_int(pid) and _int(row["thread"]) and _int(row["time_ns"]) and row["time_ns"] >= prior,
                  "unbound process or regressing monotonic trace")
            prior = row["time_ns"]
            _need(row["event"] not in ("isolation_required", "quarantined", "write_unknown"),
                  "incomplete or failed PP session")
            yield row


_TICKET = ("step", "microbatch", "phase", "ids", "epochs", "starts", "lengths",
           "input_end_rows", "valid_rows", "head_rows")
_OPERATORS = ("gemm", "tap", "attention_group", "attention_route", "fusion", "precision",
              "candidate_ready", "inputs", "activation_recv")


_DRIVER = {"submitted", "request_done", "terminal", "cancel", "cancel_inflight", "reorder",
           "inflight", "ack", "result", "commit", "token", "forward_posted"}
_PACKET = {"stage_start", "stage_done", "inflight", "ack", "result", "commit", "token",
           "activation_send", "activation_recv", "last_consume", "forward_posted",
           "middle_forward_posted", "return_posted", "transfer_complete"}
_CONTROL = _DRIVER | _PACKET | {"admitted", "released", "drained"}
_HOLD = {"hold_enter", "hold_exit", "duplex_pending", "hold_release"}


def _cli_trace(entries, spec, index):
    """Bind CLI control to one driver. A remote middle sender owns its own completions."""
    last = len(spec["layer_counts"]) - 1
    wire = last > 0 and not spec.get("local")
    driver = sender = received = None
    loaded = connected = False
    for row in entries:
        event = row["event"]
        _need(event not in ("client_input", "service_write", "listening"), "HTTP receipt in CLI trace")
        if event == "rank_open":
            _need(driver is None and "timing_work" not in row and "prefetch_depth" not in row,
                  "repeated or timed CLI opening")
            driver = row["thread"]
        elif event in _CONTROL or event in _HOLD or event in ("rank_load", "connected"):
            if event == "rank_load":
                from .t08_controls import ComputePolicy, policy_receipt
                policy_receipt(row, active=ComputePolicy.parse(spec.get("options", {})).active)
                _need(not loaded, "duplicate CLI rank load")
                loaded = True
            elif event == "connected":
                _need(wire and loaded and not connected, "unexpected CLI process group")
                connected = True
            else:
                _need(loaded and wire == connected, "CLI control before rank startup")
            if wire and 0 < index < last and event == "transfer_complete" and row["direction"] in ("forward","reply"):
                if sender is None:
                    sender = row["thread"]
                _need(row["thread"] == sender != driver, "foreign intermediate send completion")
            elif event != "cancel_inflight":
                _need(row["thread"] == driver, "foreign CLI control thread")
            if event in _HOLD:
                owner = last if event in ("hold_enter", "hold_exit") else 0
                _need(spec.get("cpu_hold") and wire and spec.get("device","cpu") == "cpu" and index == owner,
                      "unexpected CPU overlap probe")
        if event == "stage_start":
            received = None
        elif event in _OPERATORS:
            copy = event == "tap" and row["point"].startswith("weight_h2d_")
            _need(copy or row["thread"] == driver, "foreign CLI operator thread")
            if event == ("activation_recv" if index else "inputs"):
                received = row["microbatch"]
            elif event != "tap":
                _need(received == row["microbatch"], "CLI operator before ticket input")
        yield row


def _sequence(rows, count, what):
    _need(_same([r["microbatch"] for r in rows], list(range(count))), "wrong sequence for " + what)
    return rows


def _packets(rank, count, local):
    """Check per-ticket order without serializing independent intermediate sends."""
    from .t08_timing_trace import _remote

    first, final = rank.index == 0, rank.index == count-1
    by_id = defaultdict(list)
    for r in rank.timeline:
        name = r["event"]
        if name in _PACKET:
            # A driver's receive loop visits its published ranks in order.
            # Intermediate completion times need not have that order.
            if name == "ack":
                _need(_int(r.get("source_rank")), "missing PP source")
                name = (name, r["source_rank"])
            elif name == "transfer_complete":
                _need(r.get("direction") in ("forward", "recv", "reply"), "invalid PP transfer")
                name = r["direction"]
            by_id[r["microbatch"]].append(name)
    prefix = ["stage_start"]
    if not first:
        if not local:
            prefix.insert(0, "recv")
        prefix.append("activation_recv")
    prefix.append("stage_done")
    if not first:
        prefix.append("last_consume")
    if not final:
        prefix.append("activation_send")
    if first:
        if not local:
            prefix.append("forward_posted")
        prefix.append("inflight")
        if not local:
            prefix.extend(("ack", source) for source in range(1, count))
            prefix.append("forward")
        prefix.extend(["result", "commit"])
    elif not local:
        prefix.extend(["return_posted", "reply"] if final else ["middle_forward_posted", "forward", "reply"])
    _need(len(by_id) == len(rank.jobs), "unbound PP packet")
    for i, job in enumerate(rank.jobs):
        tail = ["token"]*len(job["delivered"]) + ["last_consume"] if first else []
        _need(by_id[i] == prefix + tail, "out-of-order PP packet, delivery or consumption")
    if not first:
        _remote(rank.timeline, not local, final, [(j,) for j in rank.jobs])


def _cli_owners(first, records, result):
    """Replay CLI ticks separately from steps. Idle gaps and queued cancellation have no work."""
    from .t08_timing_trace import _windows

    limits, timeline = first.limits, first.timeline
    capacity = limits["max_inflight"]
    _windows(timeline, dict(enumerate(first.jobs)), capacity, result["steps"])
    actions = _actions(first.spec)
    expected = []
    for tick, action in sorted(actions.items()):
        expected.extend((tick, "cancel", i) for i in action.get("cancel", ()))
        if "reorder" in action:
            expected.append((tick, "reorder", action["reorder"]))
        expected.extend((tick, "cancel_inflight", i) for i in action.get("cancel_inflight", ()))
    submitted = iter(records)
    active, epochs, inputs, retired = {}, {}, {}, {}
    cancellations, pending, observed = set(), set(), []
    window_sizes = Counter(j["step"] for j in first.jobs)
    tick, collecting, busy = 0, False, False
    for r in timeline:
        event = r["event"]
        i = r.get("microbatch")
        rid = r.get("id")
        if event == "stage_start":
            busy = True
        elif event == "inflight":
            pending.add(i)
        elif event in ("ack", "transfer_complete", "result"):
            collecting = True
        elif event == "commit":
            _fields(r, dict(cancelled=[k for k in r["ids"] if k in cancellations]),
                    "CLI cancellation at commit")
        elif event == "last_consume":
            pending.remove(i)
            if not pending:
                tick += 1
                collecting = busy = False
        elif event == "cancel_inflight":
            # before_collect runs after the last submission, even when
            # the current step uses fewer slots than max_inflight.
            _need(busy and not collecting and any(rid in first.jobs[m]["ids"]
                  and len(pending) == window_sizes[first.jobs[m]["step"]] for m in pending)
                  and r["thread"] != first.events["rank_open"][0]["thread"],
                  "cancellation outside its active PP window")
            _fields(r, dict(epoch=epochs[rid], occupied=len(pending), capacity=capacity), "CLI cancellation")
            cancellations.add(rid)
            observed.append((tick, event, rid))
        elif event not in _PACKET:
            _need(not busy, "CLI ownership transition within an active PP window")
            if event == "submitted":
                if not active:
                    _need(r["at"] >= tick, "regressing CLI tick")
                    tick = r["at"]
                _need(rid not in active and _int(rid, 0) and _int(r["at"], 0) and r["at"] == tick,
                      "stale or premature CLI submission")
                active[rid] = next(submitted)
            elif event == "admitted":
                rid, epoch = r["request_id"], r["epoch"]
                request = active[rid]
                _need(rid not in epochs and rid not in retired, "readmission before release")
                _fields(r, dict(prompt_length=len(request["prompt"]),
                        capacity=len(request["prompt"])+request["max_new_tokens"]), "CLI admission")
                epochs[rid] = epoch
                inputs[rid,epoch] = request
            elif event == "cancel":
                _need(rid in active and rid not in retired, "CLI cancellation of an unknown owner")
                _fields(r, dict(at=tick), "CLI cancellation tick")
                cancellations.add(rid)
                observed.append((tick, event, rid))
            elif event == "reorder":
                _fields(r, dict(at=tick), "CLI reorder tick")
                observed.append((tick, event, r["ids"]))
            elif event == "terminal":
                _fields(r, dict(epoch=epochs.pop(rid), status="cancelled" if rid in cancellations else "finished"),
                        "CLI terminal owner")
                retired[rid] = r["epoch"]
            elif event == "request_done":
                _need(rid in active and rid not in epochs and (rid in retired or rid in cancellations),
                      "CLI result before release or without cancellation")
                _fields(r, dict(epoch=retired.pop(rid, None)), "CLI final generation")
                active.pop(rid)
                cancellations.discard(rid)
    _need(not active and not epochs and not retired and not pending and not cancellations
          and _same(observed, expected), "unmatched CLI action, cancellation or terminal owner")
    return inputs


def _outputs(first, result, spec, *, vocab_size):
    jobs, events = first.jobs, first.events
    records = sorted(spec["requests"], key=lambda x:x.get("at",0))
    sizes=spec.get("cohort_sizes",())
    if sizes:
        _need(all(_int(n) and n<=first.limits["max_batch_size"] for n in sizes) and
              sum(sizes)==len(records)==first.limits["max_active"] and
              not any(r.get("at",0) for r in records), "invalid fixed microbatch workload")
        owners=[r["id"] for r in records]
        groups=[owners[end-n:end] for end,n in zip(accumulate(sizes),sizes)]
        _need(len(jobs)%len(sizes)==0 and all(j["ids"]==groups[i%len(groups)]
              and j["step"]==i//min(first.limits["max_inflight"],len(groups))
              for i,j in enumerate(jobs)), "changed fixed cohort, phase ordering or in-flight depth")
    _need(len(events["submitted"]) == len(records) == len(result["requests"]) == len(events["request_done"]),
          "missing request")
    for r, row in zip(records, events["submitted"], strict=True):
        _fields(row, dict(id=r["id"], at=r.get("at",0), requested=r["max_new_tokens"],
                          prompt_length=len(r["prompt"])), "submitted requests")
    inputs, tokens = _cli_owners(first, records, result), defaultdict(list)
    live = {(r["id"], r["epoch"]):r for r in events["terminal"]}
    _need(set(live) == inputs.keys(), "missing or duplicate terminal state")
    token_rows = iter(events["token"])
    for name in ("inflight","result","commit"):
        _sequence(events[name], len(jobs), name)
    step_counts = Counter()
    step_ids = defaultdict(set)
    cancelled = {(r["id"],r["epoch"]) for r in events["cancel_inflight"]}
    for i, job in enumerate(jobs):
        step = job["step"]
        _need(not step_ids[step].intersection(job["ids"]), "same owner repeated before prior token commit")
        step_ids[step].update(job["ids"])
        step_counts[step] += 1
        limit = first.limits["max_inflight"]
        _need(step_counts[step] <= limit, "overflow of bounded pipeline")
        _fields(events["inflight"][i], dict(step=step, count=step_counts[step], capacity=limit), "inflight")
        reply, commit = events["result"][i], events["commit"][i]
        _fields(reply, dict(ids=job["output_ids"], outcome=job["outcome"]), "result")
        _fields(commit, {k:job[k] for k in _TICKET}, "commit owner or position")
        _need(job["end"] <= events["inflight"][i]["time_ns"] <= reply["time_ns"] <= commit["time_ns"],
              "premature result or commit")
        delivered, excluded = [], []
        for rid, ep, start, length, end, seq, token in zip(job["ids"],job["epochs"],job["starts"],
                job["lengths"],job["input_end_rows"],job["tokens_in"],commit["tokens"], strict=True):
            key = rid,ep
            request = inputs[key]
            prompt = request["prompt"]
            forced = request.get("forced_ids")
            previous = tokens[key] if forced is None else forced
            stop = start+length
            expected = prompt[start:stop] if start < len(prompt) else [previous[start-len(prompt)]]
            _need(_same(seq, expected), "actual input rows changed from selected prefix")
            if rid in commit["cancelled"]:
                _need(key in cancelled and token is None, "delivery after cancellation")
                excluded.append(rid)
                continue
            if end not in job["valid_rows"]:
                _need(token is None, "nonterminal Prefill emitted a token")
                continue
            _need(_int(token,0) and token < vocab_size, "invalid candidate token")
            delivered.append(end)
            tokens[key].append(token)
            done = token in request.get("eos_token_ids",()) or len(tokens[key]) == request["max_new_tokens"]
            feed = None if done else token if forced is None else forced[len(tokens[key])-1]
            _fields(next(token_rows), dict(id=rid,epoch=ep,position=stop-1,token=token,next_input=feed,
                                          microbatch=i), "commit token or next input")
        _fields(commit,dict(delivered_rows=delivered, cancelled=excluded), "effective output rows")
        job["delivered"] = delivered
    _need(next(token_rows,None) is None, "extra delivered token")
    for row, record in zip(events["request_done"], result["requests"], strict=True):
        _fields(row,record,"final result")
        rid,ep = record["id"],record["epoch"]
        if ep is None:
            _fields(record,dict(status="cancelled",tokens=[]), "queued cancellation")
            continue
        key = rid,ep
        state = live.pop(key)
        actual = tokens[key]
        _fields(state,dict(status=record["status"],generated=len(actual)), "terminal status")
        _fields(record,dict(tokens=actual), "request output")
        r = inputs[key]
        _need((record["status"] == "finished" and actual and (
              len(actual) == r["max_new_tokens"] or actual[-1] in r.get("eos_token_ids", ())))
              or record["status"] == "cancelled", "incomplete output")
    _need(not live, "missing request result")
    return len(events["token"])


def _actions(spec):
    by_round = {}
    for action in spec.get("actions", ()):
        if (set(action) - {"at", "cancel", "reorder", "cancel_inflight"}
                or type(action["at"]) is not int or action["at"] < 0
                or action["at"] in by_round):
            raise ValueError("each PP action round must be unique and nonnegative")
        by_round[action["at"]] = action
    return by_round


def _archive_ack(job, reply, final, top_k):
    """Rebuild the reply from the ticket. No torch or transport required."""
    from .t07_selection import digest
    row_keys = ("input_end_rows", "valid_rows", "head_rows")
    intent = {k:job[k] for k in _TICKET if k not in row_keys}
    intent["rows"] = digest([job[k] for k in row_keys])
    expected = dict(work=digest(intent), step=job["step"], microbatch=job["microbatch"], consumed=True,
                    kv_lengths=[p+n for p,n in zip(job["starts"],job["lengths"],strict=True)])
    if final:
        expected.update(ids=job["output_ids"], shape=[len(job["valid_rows"]),top_k],
                        dtypes=["torch.float32","torch.int64"],outcome=job["outcome"])
    _need(_same(reply, expected), "archived acknowledgement body")


def archived_schedule(entries, spec, index, physical, result, config, limits):
    """Recheck ordered CLI receipts. No loading of model or activation payloads."""
    from types import SimpleNamespace
    from .t08_protocol import wire_receipt
    from .t08_event_fields import activation_fields

    count, jobs = len(spec["layer_counts"]), []
    local = count == 1 or spec.get("local", False)
    first, final = index == 0, index == count-1
    wire = None if local else wire_receipt(spec, limits, spec["session"])
    work = physical["work"]
    _need(type(work) is list and work and len(work) == result["microbatches"], "incomplete archived schedule")
    events, timeline = defaultdict(list), []
    active = None
    acks = set()
    for row in entries:
        name = row["event"]
        _need(not events["drained"], "archived work after drain")
        if name == "connected":
            _need(wire, "unexpected local connection")
            _fields(row, dict(control="gloo", ordered_ranks=list(range(count)),
                              activation="nccl" if spec["device"]=="cuda" else "gloo", **wire),
                    "archive PP receipt")
        if name in _CONTROL:
            _need(name not in _DRIVER if index else name != "released", "wrong archived driver")
            if name in _PACKET:
                i = row["microbatch"]
                _need(_int(i, 0) and i < len(work), "invalid archived batch")
                claimed = work[i]
                if name in ("activation_send", "activation_recv"):
                    direction = "send" if name == "activation_send" else "recv"
                    _fields(row, activation_fields(claimed, config["hidden_size"], index, direction,
                                                   spec.get("capture_activations", False)), "archive activation")
            else:
                _need("microbatch" not in row, "unexpected archived batch")
            timeline.append(row)
        if name == "stage_start":
            _need(active is None and i == len(jobs), "invalid archived stage sequence")
            active = {k:claimed[k] for k in _TICKET}
            _fields(row, active, "archived ticket")
            _fields(active, dict(microbatch=i), "archived index")
            valid = [owner for owner,end in zip(active["ids"],active["input_end_rows"],strict=True)
                     if end in active["valid_rows"]]
            active.update(begin=row["time_ns"], output_ids=valid, delivered=claimed["delivered"],
                          outcome="candidates" if valid else "no_output")
            candidates = inputs = 0
        elif name in _OPERATORS:
            _need(active is not None and _int(row["microbatch"], 0)
                  and row["microbatch"] == active["microbatch"], "unbound archived operator")
            if name == "fusion":
                _need(spec["options"]["fusions"], "unplanned fusion in archived rank")
            elif name == "inputs":
                inputs += 1
                active["tokens_in"] = row["tokens"]
            elif name == "candidate_ready":
                candidates += 1
                _fields(row, dict(step=active["step"], ids=active["output_ids"], valid_rows=active["valid_rows"],
                        outcome=active["outcome"], nbytes=len(active["valid_rows"])*limits["top_k"]*12),
                        "archived candidates")
        elif name == "stage_done":
            _need(active is not None and candidates==int(final) and inputs==int(first),
                  "incomplete archived stage")
            _fields(row, {k:active[k] for k in _TICKET}, "archived stage completion")
            _fields(row, dict(layer_start=sum(spec["layer_counts"][:index]),
                              layer_stop=sum(spec["layer_counts"][:index+1]),
                              kv_lengths=[x+y for x,y in zip(active["starts"],active["lengths"],strict=True)]),
                    "archived stage coordinates")
            active.update(end=row["time_ns"])
            jobs.append(active)
            active = None
        elif name == "forward_posted":
            _need(wire and first, "unexpected local forwarding receipt")
            _fields(row, dict(step=claimed["step"], reserved_replies=count-1,
                              reserved_reply_bytes=(count-1)*wire["frame_bytes"],
                              reserved_return_bytes=len(claimed["valid_rows"])*limits["top_k"]*12),
                    "archived posted reply")
        elif name == "ack":
            src = row["source_rank"]
            _need(wire and first and _int(src) and src<count and (src,i) not in acks and i<len(jobs),
                  "invalid archived acknowledgement")
            acks.add((src,i))
            _archive_ack(jobs[i], row["reply"], src==count-1, limits["top_k"])
        elif name == "last_consume":
            _fields(row, dict(source="candidates" if first else "activation"), "archived consumption")
        elif name == "middle_forward_posted":
            _fields(row, dict(capacity=limits["max_inflight"]), "archived middle queue")
            _need(_int(row["count"]) and row["count"] <= row["capacity"], "invalid archived queue depth")
        elif name not in _CONTROL | _HOLD | {"rank_open","rank_load","connected","attention_completion"}:
            raise ValueError("unknown archived CLI event")
        if name in _CONTROL | _HOLD | {"rank_open","rank_load","connected"}:
            events[name].append(row)
    _need(len(events["rank_open"])==len(events["rank_load"])==len(events["drained"])==1
          and len(events["connected"])==int(not local) and active is None and len(jobs)==len(work),
          "incomplete archived CLI activity")
    _fields(events["drained"][0], dict(owners=0, free_pages=limits["page_count"], page_count=limits["page_count"]),
            "archive rank drain")
    rank = SimpleNamespace(index=index, jobs=jobs, spec=spec, events=events, timeline=timeline, limits=limits)
    _packets(rank,count,local)
    if first:
        delivered = _outputs(rank,result,spec,vocab_size=config["vocab_size"])
        _fields(physical,dict(delivered=delivered,decode_widths=[len(j["ids"]) for j in jobs if j["phase"]=="decode"]),
                "archived ordinary output")
        for j,record in zip(jobs,work,strict=True):
            _fields(record,dict(delivered=j["delivered"]), "archived delivered rows")
