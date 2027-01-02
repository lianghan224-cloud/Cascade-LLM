"""Timed loopback client. Operates only on a running, separate local service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
from time import monotonic_ns

from .practical_device import require
from .practical_launch import load,save
from .t08_plan import check_policies, ordinary_controls
from .t08_event_fields import validate_event, validate_group, validate_ready, validate_result
from .t08_protocol import PERFORMANCE, timing
from .t07_selection import digest


def request(host, tokens, count):
    client=HTTPConnection(host["host"],host["port"],timeout=120)
    body=dict(prompt_tokens=tokens,eos_token_ids=[],sampling=dict(max_new_tokens=count,temperature=0))
    received=[]
    start=monotonic_ns()
    try:
        client.request("POST","/v1/generate",json.dumps(body))
        with client.getresponse() as response:
            require(response.status==200 and "text/event-stream" in response.getheader("Content-Type"),"not SSE")
            for i in range(count+1):
                key=response.readline().decode().strip()
                data=response.readline().decode()
                require(key==("event: done" if i==count else "event: token") and data.startswith("data: ")
                        and response.readline()==b"\n","interrupted or incomplete stream")
                received.append((monotonic_ns(),json.loads(data[6:])))
            require(not response.read(1) and received[-1][1]["finish_reason"]=="length","early or duplicate output")
    finally:
        client.close()
    rid=received[0][1]["request_id"]
    require(type(rid) is int and all(type(row["request_id"]) is int and row["request_id"]==rid and type(row["token_id"]) is int
                                     for _,row in received[:-1])
            and type(received[-1][1]["output_tokens"]) is int and received[-1][1]==dict(status="finished",finish_reason="length",output_tokens=count),
            "client stream crossed owners or terminal count changed")
    return dict(submit_ns=start,id=rid,received_ns=[n for n,_ in received[:-1]],
                delivered_ids=[row["token_id"] for _,row in received[:-1]],done_ns=received[-1][0])


def _check_workload(requests, expected):
    require(type(requests) is list and len(requests) in PERFORMANCE["widths"]
            and type(expected) is list and len(expected) == len(requests),
            "independent per-request predictions required before timing")
    for case, target in zip(requests, expected, strict=True):
        require(type(case) is dict and set(case) == {"prompt", "max_new_tokens"}
                and type(case["prompt"]) is list and len(case["prompt"]) == PERFORMANCE["prompt_tokens"]
                and type(case["max_new_tokens"]) is int and case["max_new_tokens"] == PERFORMANCE["output_tokens"]
                and type(target) is list and len(target) == case["max_new_tokens"]
                and all(type(t) is int and t >= 0 for t in case["prompt"]+target),
                "wrong timing workload or expected output")


def collect(directory, requests, destination, expected=None):
    ready = _raw(directory/"ready.json")
    validate_ready(ready)
    require(not (directory/"stop").exists(), "stale service")
    try:
        _check_workload(requests, expected)
        destination.mkdir(parents=True, exist_ok=False)
        from .t08_clock import pair, stamp
        clock = stamp(ready["session"], "client")
        pair(_raw(directory/"clock.json"), clock, ready["session"])
        save(destination/"clock.json", clock)
        save(destination/"workload.json", dict(requests=requests, policy=PERFORMANCE, session=ready["session"],
                                               expected_sha256=digest(expected)))
        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            for i in range(PERFORMANCE["warmups"]+PERFORMANCE["repetitions"]):
                start = monotonic_ns()
                rows = list(pool.map(lambda x: request(ready, x["prompt"], x["max_new_tokens"]), requests))
                end = monotonic_ns()
                save(destination/f"sample-{i}.json", dict(start_ns=start, end_ns=end, requests=rows,
                                                          warmup=i < PERFORMANCE["warmups"]))
                require([r["delivered_ids"] for r in rows] == expected,
                        f"timing sample {i} differs from independent predictions")
    finally:
        (directory/"stop").touch(exist_ok=False)


def _indexed(log, name):
    selected = [r for r in log if r["event"] == name]
    require(all(type(r.get("microbatch")) is int and r["microbatch"] >= 0 for r in selected),
            "invalid microbatch in " + name)
    index = {r["microbatch"]: r for r in selected}
    require(len(index) == len(selected), "duplicate "+name)
    return index


def timing_identity(spec):
    # CUDA adjusts per-rank resource caps after binding. The approval and
    # peak receipts bind those caps separately from immutable work controls.
    return digest({k:v for k,v in spec.items() if k!="rank_options"})


def _stages(log, commits):
    from .t06_gemm_proof import _fields
    # An admission receives the next epoch on every participating rank.
    # A consistent but stale epoch in start/done/commit is not sufficient.
    admitted = {}
    active = None
    for row in log:
        if row["event"] == "admitted":
            rid, epoch = row["request_id"], row["epoch"]
            require(type(rid) is int and type(epoch) is int and epoch == len(admitted)+1
                    and rid not in admitted, "reused timed admission or generation")
            admitted[rid] = epoch
        elif row["event"] == "stage_done":
            require(active is not None and row["microbatch"] == active, "unmatched or early timed stage_done")
            active = None
        elif row["event"] == "stage_start":
            require(active is None, "overlapping timed stage work")
            active = row["microbatch"]
            require(all(rid in admitted and admitted[rid] == epoch
                        for rid, epoch in zip(row["ids"], row["epochs"], strict=True)),
                    "unbound timed admission or generation")
    require(active is None, "missing timed stage_done")
    require(admitted.keys() == {rid for c in commits.values() for rid in c["ids"]},
            "different timed admissions and committed owners")
    # The scheduler numbers submissions, not completions. Keep step local to
    # this run: split and pipelined execution can issue a round in different
    # numbers of scheduler steps.
    for event in ("stage_start", "stage_done"):
        phases = _indexed(log, event)
        require(phases.keys() == commits.keys() and
                (event != "stage_start" or list(phases) == list(range(len(commits)))),
                "rank timing spans not in dispatch order")
        for i, row in commits.items():
            _fields(phases[i], {k:row[k] for k in ("step", "ids", "epochs", "starts", "lengths", "phase")},
                    "rank timing spans not joined to committed work")


def _raw(path):
    from .t06_gemm_proof import _parse
    return _parse(path.read_bytes())


def _observed(directory, work, result, pids, manifest):
    from .t06_gemm_proof import _parse, _int, _fields
    from .t08_protocol import logical_devices
    count=len(work["layer_counts"])
    uid=work["session"]
    ready = _raw(directory/"ready.json")
    validate_ready(ready)
    validate_result(result, False, timing=True)
    require(type(uid) is str and uid and result["session"]==uid==ready["session"]
            and {p.name for p in directory.glob("rank-*.jsonl")}=={f"rank-{k}.jsonl" for k in range(count)},
            "foreign service session or rank set")
    require(_int(result["microbatches"]) and _int(result["steps"])
            and type(work["layer_counts"]) is list and all(_int(n) for n in work["layer_counts"])
            and count > 0 and work["device"] in ("cpu", "cuda") and type(work.get("local", False)) is bool,
            "invalid timing topology or result")
    resolved=work
    legacy_cpu_group=work["device"]=="cpu" and count>1 and not work.get("local")
    if legacy_cpu_group:
        resolved=_raw(directory/"worker-spec.json")
        group=_raw(directory/"group.json")
        require(digest(resolved)==digest(dict(work,init_method=work.get("init_method",resolved["init_method"]))),
                "unbound CPU timing task")
        recorded = validate_group(group, uid, count)
        require(pids is None or (type(pids) in (list,tuple) and all(_int(pid) for pid in pids)
                                 and list(pids) == recorded), "different CPU timing worker group")
        pids = recorded
    if pids is not None:
        require(len(pids)==count and all(_int(pid) for pid in pids) and
                len(set(pids))==(1 if work.get("local") else count),"invalid timing worker PIDs")
    require(work["device"]=="cpu" or pids is not None,"missing protected process receipts")
    labels=logical_devices(work)
    options=work["options"]
    start=0
    logs = []
    for k in range(len(work["layer_counts"])):
        rows = [_parse(line) for line in (directory/f"rank-{k}.jsonl").read_bytes().splitlines()]
        for row in rows:
            validate_event(row, timing=True, cpu=work["device"]=="cpu",
                           last_rank=len(work["layer_counts"])-1)
        require(rows and sum(r["event"]=="rank_open" for r in rows)==1,"missing or duplicate timed rank")
        opened=rows[0]
        pid=pids[k] if pids is not None else opened["pid"]
        stop=start+work["layer_counts"][k]
        _fields(opened,dict(event="rank_open",pid=pid,rank=k,session=uid,layer_start=start,layer_stop=stop,
                logical_device=labels[k],local_device="cpu" if work["device"]=="cpu" else "cuda:0",
                precision="torch.bfloat16",attention_mode=options["attention_mode"],
                requestwise_linear=options["requestwise_linear"],fusions=options["fusions"],
                limits={key:work[key] for key in ("max_active","max_batch_size","prefill_chunk_tokens",
                        "max_context_tokens","page_size","page_count","max_work_item_tokens","top_k","max_inflight")}),
                "timing rank or arm")
        # A legacy CPU Gloo file contains the exact resolved spec and child PIDs.
        # This exception cannot supply any evidence for a CUDA selection.
        if not legacy_cpu_group or "timing_work" in opened:
            _fields(opened,dict(timing_work=timing_identity(resolved),
                                prefetch_depth=options["prefetch_depth"]), "timing plan")
        check_policies(opened, options, legacy=work["device"] == "cpu")
        start=stop
        require(_int(pid) and all(_int(r["rank"],0) and _int(r["pid"]) and r["pid"]==pid for r in rows),
                "foreign process in timing log")
        require(rows and all(r["rank"] == k and r["session"] == result["session"] and
                             r["event"] not in ("write_unknown", "quarantined", "isolation_required", "gemm",
                                                "tap", "fusion", "attention_group", "rank_load") for r in rows),
                "wrong rank, unknown delivery or intrusive observation")
        drain = [e for e in rows if e["event"] == "drained"]
        require(len(drain) == 1 and drain[0]["owners"] == 0 and drain[0]["free_pages"] == work["page_count"],
                "incomplete timed rank")
        logs.append(rows)
    commits = _indexed(logs[0], "commit")
    flight = _indexed(logs[0], "inflight")
    require(commits and len(commits) == result["microbatches"]
            and set(commits) == set(flight) == set(range(len(commits)))
            and all(type(f["count"]) is int and 1 <= f["count"] <= f["capacity"] == work["max_inflight"]
                    for f in flight.values()), "wrong microbatch set or inflight depth")
    results = _indexed(logs[0], "result")
    require(results.keys() == commits.keys(), "missing or foreign timed result")
    for log in logs:
        _stages(log, commits)
    from .t08_timing_trace import verify_windows
    verify_windows(logs, commits, work, result, ready, manifest=manifest)
    return logs[0], commits, flight


def _receipts(row, target, request_spec, data, log, slots):
    from .t06_gemm_proof import _fields, _int, _same
    require(type(row) is dict and set(row) == {"id", "submit_ns", "received_ns", "delivered_ids", "done_ns"}
            and type(row["received_ns"]) is type(row["delivered_ids"]) is list,
            "raw timing request must contain only client observations")
    rid = row["id"]
    tokens = [r for r in log if r["event"] == "token" and r["id"] == rid]
    sent = [r for r in log if r["event"] == "service_write" and r["id"] == rid]
    submitted = [r for r in log if r["event"]=="client_input" and r["id"]==rid]
    require(len(submitted)==1 and row["submit_ns"] <= submitted[0]["time_ns"]
            and submitted[0]["prompt_sha256"]==digest(request_spec["prompt"]),
            "timed client used another prompt")
    admitted = [r for r in log if r["event"] == "admitted" and r["request_id"] == rid]
    terminal = [r for r in log if r["event"] == "terminal" and r["id"] == rid]
    count, first = len(target), len(request_spec["prompt"])-1
    positions = list(range(first, first+count))
    require(len(admitted) == len(terminal) == 1 and admitted[0]["prompt_length"] == first+1
            and submitted[0]["time_ns"] <= admitted[0]["time_ns"] and terminal[0]["status"] == "finished"
            and terminal[0]["generated"] == count and len(tokens) == count and len(sent) == count+1
            and len({r["epoch"] for r in tokens+sent+admitted+terminal}) == 1,
            "missing, reused or incomplete timed request")
    epoch = admitted[0]["epoch"]
    _fields(terminal[0], dict(id=rid, epoch=epoch, generated=count), "timed terminal")
    require(terminal[0]["time_ns"] <= row["done_ns"]
            and tokens[-1]["time_ns"] <= terminal[0]["time_ns"], "invalid timed terminal causality")
    _fields(sent[-1], dict(id=rid, epoch=epoch, sse="done", position=None, client_receipt="unknown",
                          value=dict(status="finished", finish_reason="length", output_tokens=count)),
            "timed terminal write")
    # PipelineTrace stamps and appends under the same per-rank lock.
    # Tied nanoseconds still have a definite order in this file.
    require(slots[id(terminal[0])] < slots[id(sent[-1])]
            and terminal[0]["time_ns"] <= sent[-1]["time_ns"], "early timed terminal write")
    # A write callback is not a client receipt and can run after the client read.
    for token, write, pos, value in zip(tokens, sent[:-1], positions, target, strict=True):
        _fields(token, dict(id=rid, epoch=epoch, position=pos, token=value), "timed token")
        _fields(write, dict(id=rid, epoch=epoch, position=pos, sse="token", client_receipt="unknown",
                            value=dict(request_id=rid, token_id=value)), "timed token write")
        require(slots[id(token)] < slots[id(write)] and token["time_ns"] <= write["time_ns"],
                "early timed write")
    require(_same(row["delivered_ids"], target), "output or token position changed")
    stamps = [row["submit_ns"], *row["received_ns"], row["done_ns"]]
    require(len(stamps) == count+2 and all(_int(t, 0) for t in stamps)
            and data["start_ns"] <= min(stamps) and max(stamps) <= data["end_ns"] and sorted(stamps) == stamps,
            "invalid client timestamps")
    # Keep the historical summary ABI: committed_ns is the per-token publish
    # stamp. The preceding commit record is checked separately in the trace.
    return dict(row, epoch=epoch, committed_ns=[x["time_ns"] for x in tokens],
                outputs=count, expected_ids=target)


def _groups(log, commits, requests, numbers):
    """Normalize local generations to client ordinals after the raw token join."""
    width = len(requests)
    prompt, count = PERFORMANCE["prompt_tokens"], PERFORMANCE["output_tokens"]
    owners = {}
    for index, row in enumerate(requests):
        rid, epoch = row["id"], row["epoch"]
        require(type(rid) is int and type(epoch) is int and epoch > 0 and rid not in owners
                and len(row["delivered_ids"]) == count, "invalid timed generation")
        owners[rid] = (index, epoch)
    tokens = {}
    for event in log:
        if event["event"] == "token" and event["id"] in owners:
            key = (event["id"], event["epoch"], event["position"])
            require(all(type(n) is int for n in (*key, event["microbatch"], event["token"]))
                    and key not in tokens, "invalid or duplicated timed token")
            tokens[key] = event["microbatch"], event["token"]
    groups = []
    seen = set()
    turn = 0
    for i in numbers:
        row = commits[i]
        vectors = [row[k] for k in ("ids", "epochs", "starts", "lengths", "tokens")]
        require(turn < count and row["phase"] == ("prefill" if not turn else "decode")
                and all(type(v) is list and len(v) == len(row["ids"]) > 0
                        and all(type(x) is int for x in v) for v in vectors),
                "invalid timed group fields or phase")
        start, length = (prompt + turn - 1, 1) if turn else (0, prompt)
        group = []
        for rid, epoch, p, q, token in zip(*vectors, strict=True):
            require(rid in owners and rid not in seen and owners[rid][1] == epoch
                    and (p, q) == (start, length), "wrong timed generation, position or request")
            index = owners[rid][0]
            require(tokens.pop((rid, epoch, p + q - 1), None) == (i, token)
                    and requests[index]["delivered_ids"][turn] == token, "unbound timed token or delivery")
            seen.add(rid)
            group.append(index)
        groups.append(group)
        if len(seen) == width:
            turn += 1
            seen.clear()
    require(turn == count and not seen and not tokens, "incomplete timed rounds")
    return groups


def _sample(data, request_specs, expected, log, commits, flight, seen):
    owners = set()
    joined = []
    slots = {id(event): index for index, event in enumerate(log)}
    for row, target, spec in zip(data["requests"], expected, request_specs, strict=True):
        rid = row["id"]
        require(type(rid) is int and rid not in seen, "reused timed request")
        joined.append(_receipts(row, target, spec, data, log, slots))
        seen.add(rid)
        owners.add(rid)
    data = dict(data, requests=joined)
    require(max(slots[id(r)] for r in log if r["event"] == "client_input" and r["id"] in owners)
            < min(slots[id(r)] for r in log if r["event"] == "admitted" and r["request_id"] in owners),
            "early timed admission before complete input cohort")
    numbers = sorted(i for i, c in commits.items() if owners.intersection(c["ids"]))
    require(numbers and all(set(commits[i]["ids"]) <= owners and not commits[i]["cancelled"]
                            and data["start_ns"] <= commits[i]["time_ns"] <= data["end_ns"] for i in numbers),
            "timed requests span sample boundaries")
    _groups(log, commits, data["requests"], numbers)
    require(max(r["submit_ns"] for r in data["requests"]) < min(r["done_ns"] for r in data["requests"]),
            "requested clients never overlapped")
    if data["warmup"]:
        for row in data["requests"]:
            require(sorted(row["committed_ns"]) == row["committed_ns"] and
                    all(c <= r for c, r in zip(row["committed_ns"], row["received_ns"], strict=True)),
                    "invalid warmup receipt")
        measured = dict(requests=[{} for _ in owners], wall_ns=data["end_ns"]-data["start_ns"])
    else:
        measured = timing(dict(data, drained=True, readback=False, profile=False))
        # Explicitly distinguish queueing inside the service from client wall time.
        latency = []
        for row in joined:
            rid = row["id"]
            arrived, = (e["time_ns"] for e in log if e["event"] == "client_input" and e["id"] == rid)
            admitted, = (e["time_ns"] for e in log if e["event"] == "admitted" and e["request_id"] == rid)
            stamps = row["received_ns"]
            latency.append(dict(id=rid, epoch=row["epoch"], queue_ns=admitted-arrived,
                                end_to_end_ns=row["done_ns"]-row["submit_ns"],
                                inter_token_ns=[y-x for x,y in zip(stamps, stamps[1:])]))
        measured.update(latency=latency, effective_tokens=sum(r["outputs"] for r in joined))
    measured["requests"] = [dict(row, **stats) for row, stats in
                            zip(joined, measured["requests"], strict=True)]
    measured.update(start_ns=data["start_ns"], end_ns=data["end_ns"], warmup=data["warmup"],
                    microbatches=len(numbers), peak_inflight=max(flight[i]["count"] for i in numbers),
                    widths=[len(commits[i]["ids"]) for i in numbers],
                    prefill_widths=[len(commits[i]["ids"]) for i in numbers if commits[i]["phase"] == "prefill"],
                    decode_widths=[len(commits[i]["ids"]) for i in numbers if commits[i]["phase"] == "decode"])
    return measured


def validate(directory, work, expected=None, *, requests=None, pids=None, manifest=None):
    """Pass the independently trusted model manifest for any multi-stage run."""
    try:
        return _validate(directory, work, expected, requests, pids, manifest)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("malformed timing evidence") from error


def _validate(directory, work, expected, requests, pids, manifest):
    from .t06_gemm_proof import _int, _same
    ordinary_controls(work)
    require(work.get("timing") is True and all(work[k] is False for k in
            ("capture_logits", "capture_activations", "diagnostic", "observe")), "instrumented timing")
    result = _raw(directory/"result.json")
    require(result["drained"] is True, "service did not drain")
    log, commits, flight = _observed(directory, work, result, pids, manifest)
    directory = directory/"client"
    case = _raw(directory/"workload.json")
    _check_workload(case["requests"], expected)
    require(set(case) == {"session", "policy", "requests", "expected_sha256"}
            and _same(work["http"]["paired_prompts"], [r["prompt"] for r in case["requests"]]),
            "prompts differ from timed plan")
    require(case["session"] == result["session"] and _same(case["policy"], PERFORMANCE)
            and case["expected_sha256"] == digest(expected)
            and (requests is None or digest(requests) == digest(case["requests"])), "different timing workload")
    seen, stats, warmups = set(), [], []
    count = PERFORMANCE["warmups"]+PERFORMANCE["repetitions"]
    require({f.name for f in directory.glob("sample-*.json")} == {f"sample-{i}.json" for i in range(count)},
            "missing or extra sample")
    last = 0
    arrivals = [e for e in log if e["event"] == "client_input"]
    width = len(expected)
    require(len(arrivals) == width * count and all(_int(e["id"], 0) and _int(e["index"], 0)
            and e["index"] == j for j, e in enumerate(arrivals)), "wrong timed input sequence")
    for i in range(count):
        data = _raw(directory/f"sample-{i}.json")
        require(type(data) is dict and set(data) == {"start_ns", "end_ns", "requests", "warmup"}
                and type(data["requests"]) is list and len(data["requests"]) == width,
                "wrong raw timing sample fields or width")
        require(_int(data["start_ns"], 0) and _int(data["end_ns"], 0)
                and data["warmup"] is (i < PERFORMANCE["warmups"]) and last <= data["start_ns"] < data["end_ns"],
                "wrong timing role or overlapping repetitions")
        trial = arrivals[i*width:(i+1)*width]
        require([e["id"] for e in trial] == [r["id"] for r in data["requests"]]
                and trial[-1]["time_ns"] <= min(e["time_ns"] for e in log if e["event"] == "admitted"
                    and e["request_id"] in {r["id"] for r in data["requests"]}),
                "timed input order or arrival barrier changed")
        last = data["end_ns"]
        sample = _sample(data, case["requests"], expected, log, commits, flight, seen)
        (warmups if data["warmup"] else stats).append(sample)
    require(seen == {x["id"] for x in log if x["event"] in ("token", "service_write", "terminal")}
            == {x["request_id"] for x in log if x["event"] == "admitted"}
            and sum(r["microbatches"] for r in stats+warmups) == len(commits), "unrequested output or work")
    from .t08_clock import verify
    clock = verify(directory.parent, log, warmups[0]["start_ns"], stats[-1]["end_ns"])
    return dict(scope="LOOPBACK_REHEARSAL", qualification=False, clock=clock, samples=stats, warmups=warmups,
                widths=[len(x["ids"]) for x in commits.values()], microbatches=len(commits),
                peak_inflight=max(r["count"] for r in flight.values()), workload=digest(case["requests"]),
                output=digest(expected))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--expected-tokens", type=Path, required=True)
    args = ap.parse_args()
    collect(args.server, load(args.requests), args.server/"client", load(args.expected_tokens))
