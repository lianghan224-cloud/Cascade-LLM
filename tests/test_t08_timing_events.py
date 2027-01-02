"""Loopback receipt replay. Synthetic nanoseconds do not qualify performance."""
from copy import deepcopy
from unittest import TestCase

from tools.t07_selection import digest
from tools.t08_client import _sample, _stages
from tools.t08_protocol import PERFORMANCE, timing
from tools.t08_timing_trace import _remote, _windows, verify_windows


def fixture():
    # One complete, uninstrumented local trial at the service protocol lengths.
    p, n = PERFORMANCE["prompt_tokens"], PERFORMANCE["output_tokens"]
    prompt = list(range(p))
    requests = [dict(prompt=prompt, max_new_tokens=n)]
    expected = [list(range(n))]
    limits = dict(max_inflight=1, max_batch_size=1, max_active=1, page_count=1, page_size=p+n,
                  max_context_tokens=p+n, max_work_item_tokens=p, prefill_chunk_tokens=p, top_k=1)
    events, commits, flight = [], {}, {}
    ready = dict(host="127.0.0.1", port=1234)
    result = dict(steps=n, microbatches=n)
    client = dict(id=1, submit_ns=1, delivered_ids=expected[0], received_ns=[])

    def log(event, **fields):
        row = dict(event=event, thread=1, time_ns=len(events)+1, **fields)
        events.append(row)
        return row

    log("rank_open", limits=limits, layer_start=0, layer_stop=1)
    log("listening", **ready)
    log("client_input", id=1, index=0, prompt_sha256=digest(prompt))
    log("admitted", request_id=1, epoch=1, prompt_length=p, capacity=p+n)
    for i in range(n):
        length = 1 if i else p
        ends = [length-1]
        ticket = dict(step=i, microbatch=i, ids=[1], epochs=[1], phase="decode" if i else "prefill",
                      starts=[p+i-length], lengths=[length], input_end_rows=ends, head_rows=ends, valid_rows=ends)
        log("stage_start", **ticket)
        log("candidate_ready", step=i, microbatch=i, valid_rows=ends, ids=[1], outcome="candidates", nbytes=12)
        log("stage_done", **ticket, kv_lengths=[p+i], kv_pages=[[[0, 1]]], logits_file=None,
            layer_start=0, layer_stop=1)
        flight[i] = log("inflight", step=i, microbatch=i, count=1, capacity=1)
        log("result", microbatch=i, ids=[1], outcome="candidates")
        commits[i] = log("commit", **ticket, delivered_rows=ends, tokens=[i], cancelled=[])
        token = log("token", microbatch=i, id=1, epoch=1, position=p+i-1, token=i,
                    next_input=i if i+1 < n else None)
        log("last_consume", microbatch=i, source="candidates")
        client["received_ns"].append(token["time_ns"]+1)
        log("service_write", id=1, epoch=1, sse="token", position=p+i-1, client_receipt="unknown",
            value=dict(request_id=1, token_id=i))
    log("terminal", id=1, epoch=1, generated=n, status="finished", free_pages=1)
    client["done_ns"] = len(events)
    log("service_write", id=1, epoch=1, sse="done", position=None, client_receipt="unknown",
        value=dict(status="finished", finish_reason="length", output_tokens=n))
    log("drained", owners=0, free_pages=1, page_count=1)
    data = dict(requests=[client], warmup=False, start_ns=0, end_ns=len(events))
    return events, commits, flight, data, requests, expected, result, ready


def replay(args):
    log, commits, flight, data, requests, expected, result, ready = args
    _stages(log, commits)
    verify_windows([log], commits, dict(device="cpu"), result, ready)
    return _sample(data, requests, expected, log, commits, flight, set())


class TimedEvents(TestCase):
    def test_archived_wire_receipt_matches_encoder_and_recorded_linux_identity(self):
        from layer_streaming.pipeline_wire import PipelineWire, header_limit, fingerprint
        from tools.t08_protocol import logical_devices, wire_receipt
        from tools.t08_worker import _layout
        work = dict(device="cpu", devices=["late", "first", "next"], layer_counts=[3, 1, 5],
                    options={"slots": 2}, checkpoint="/recorded/tiny", observe=False,
                    capture_activations=True, cohort_sizes=[2, 1])
        for bound in (3, 7, 19):
            limits = dict(max_active=bound)
            agreement = dict(topology=_layout(work), limits=limits, options=work["options"],
                             diagnostic=False, observe=False, capture=False, activations=True,
                             cohorts=[2, 1], checkpoint=work["checkpoint"])
            version, limit = PipelineWire._VERSION, header_limit(bound)
            spans = [(0, 0, 3), (1, 3, 4), (2, 4, 9)]
            actual = wire_receipt(work, limits, "seen")
            self.assertEqual(actual, dict(version=version, frame_bytes=PipelineWire._LENGTH_BYTES+limit,
                contract=fingerprint([version, spans, limit, agreement, "seen"])))
            self.assertNotEqual(actual, wire_receipt(work, limits, "other"))
            self.assertNotEqual(actual, wire_receipt(dict(work, devices=work["devices"][::-1]), limits, "seen"))
            with self.assertRaises(ValueError):
                logical_devices(dict(work, devices=["duplicate"] * len(spans)))
            for bad in ([3, True, 5], [3, 0, 5], [3, 1.0, 5]):
                with self.subTest(counts=bad), self.assertRaisesRegex(ValueError, "PP envelope"):
                    wire_receipt(dict(work, layer_counts=bad), limits, "seen")

    def test_archived_cli_startup_and_peer_consumption(self):
        from tools.t08_cli_trace import _archive_ack, _cli_trace
        spec = dict(layer_counts=[2, 3])
        opened = dict(event="rank_open", thread=7)
        loaded = dict(event="rank_load", thread=7)
        connected = dict(event="connected", thread=7)
        stage = dict(event="stage_start", thread=7)
        trace = [opened, loaded, connected, stage]
        self.assertEqual(list(_cli_trace(trace, spec, 0)), trace)
        for k in ("timing_work", "prefetch_depth"):
            with self.subTest(field=k), self.assertRaisesRegex(ValueError, "timed CLI opening"):
                list(_cli_trace([dict(opened, **{k:False}), *trace[1:]], spec, 0))
        with self.assertRaisesRegex(ValueError, "before rank startup"):
            list(_cli_trace([opened, loaded, stage, connected], spec, 0))

        intent = dict(step=3, microbatch=5, ids=[1, 2], epochs=[2, 3], phase="decode",
                      starts=[6, 10], lengths=[1, 1])
        selected = [0, 1]
        ticket = dict(intent, input_end_rows=selected, valid_rows=selected, head_rows=selected,
                      output_ids=intent["ids"], outcome="candidates")
        peer = dict(work=digest(dict(intent, rows=digest([selected]*3))), step=3, microbatch=5,
                    consumed=True, kv_lengths=[7, 11])
        final = dict(peer, ids=[1, 2], shape=[2, 1], dtypes=["torch.float32","torch.int64"],
                     outcome="candidates")
        for reply, last in ((peer, False), (final, True)):
            _archive_ack(ticket, reply, last, 1)
            for bad in (dict(consumed=1), dict(kv_lengths=[7, 10]), dict(work=digest(intent)),
                        dict(microbatch=4), dict(ids=[2, 1])):
                with self.subTest(last=last, fields=bad), self.assertRaisesRegex(ValueError, "acknowledgement"):
                    _archive_ack(ticket, dict(reply, **bad), last, 1)

    def test_latency_is_derived_only(self):
        source = fixture()
        log, _, _, raw, *_ = source
        client = raw["requests"][0]
        stamps = client["received_ns"]
        saved = deepcopy(raw)
        answer = replay(source)
        reported = answer["requests"][0]
        self.assertEqual(reported["ttft_ns"], stamps[0]-client["submit_ns"])
        self.assertEqual(reported["tpot_ns"], (stamps[-1]-stamps[0])/(len(stamps)-1))
        self.assertEqual(answer["wall_ns"], raw["end_ns"]-raw["start_ns"])
        self.assertEqual(saved, raw)
        self.assertLess(stamps[0], next(r["time_ns"] for r in log if r["event"] == "service_write"))
        for key in ("ttft_ns", "tpot_ns", "outputs", "expected_ids", "committed_ns", "epoch"):
            for warmup in (False, True):
                mutated = deepcopy(source)
                mutated[3]["warmup"] = warmup
                mutated[3]["requests"][0][key] = 1
                with self.subTest(key=key, warmup=warmup), self.assertRaisesRegex(ValueError, "raw timing"):
                    replay(mutated)
        raw["warmup"] = True
        self.assertFalse({"tpot_ns", "ttft_ns"}.intersection(replay(source)["requests"][0]))

    def test_stage_result_and_commit(self):
        source = fixture()
        replay(source)
        for case, reason in (("lost", "result"), ("duplicate", "commit"), ("reverse", "stage_done"),
                             ("late", "clock"), ("wrong", "ids"), ("early", "inflight"),
                             ("bad_depth", "count"), ("type", "capacity"), ("stale", "next_input")):
            changed = deepcopy(source)
            events, commits, flight, data, *_ = changed
            at = {r["event"]: j for j, r in enumerate(events) if r.get("microbatch") == 0}
            i = at["result"]
            if case == "lost":
                events.pop(i)
            elif case == "duplicate":
                events.insert(i, dict(events[i]))
            elif case == "reverse":
                a, b = at["stage_start"], at["stage_done"]
                x, y = events[a], events[b]
                events[a], events[b] = dict(y, time_ns=x["time_ns"]), dict(x, time_ns=y["time_ns"])
            elif case == "early":
                events.insert(at["inflight"], events.pop(i))
            elif case == "late":
                commits[0]["time_ns"] = data["requests"][0]["received_ns"][0]+1
            elif case == "wrong":
                events[i]["ids"] = [True]
            elif case == "bad_depth":
                flight[0]["count"] = 2
            elif case == "type":
                flight[0]["capacity"] = 1.0
            elif case == "stale":
                events[at["token"]]["next_input"] = False
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, reason):
                replay(changed)

    def test_bulk_collect_with_decreasing_width(self):
        # These are scheduler event fragments, not a complete timing trial.
        log, commits = [], {}
        for step, groups in enumerate((([1, 2], [3]), ([1], [3]), ([1],))):
            ids = []
            for count, group in enumerate(groups, 1):
                i = len(commits)
                ids.append(i)
                commits[i] = dict(ids=group)
                log.extend([dict(event="stage_start", microbatch=i, step=step),
                            dict(event="stage_done", microbatch=i, step=step),
                            dict(event="inflight", step=step, microbatch=i, count=count, capacity=2)])
            log.extend(dict(event="result", microbatch=i) for i in reversed(ids))
            for i in reversed(ids):
                log.extend([dict(event="commit", microbatch=i), dict(event="last_consume", microbatch=i)])
        _windows(log, commits, 2, 3)
        bad = deepcopy(log)
        bad[2]["count"] = 2
        with self.assertRaisesRegex(ValueError, "count"):
            _windows(bad, commits, 2, 3)
        bad = deepcopy(log)
        bad[7], bad[8] = bad[8], bad[7]
        with self.assertRaisesRegex(ValueError, "complete result set"):
            _windows(bad, commits, 2, 3)

        bad = deepcopy(log)
        bad[9], bad[10] = bad[10], bad[9]
        with self.assertRaisesRegex(ValueError, "interleaved PP commit"):
            _windows(bad, commits, 2, 3)

    def test_equal_clock_ticks_preserve_local_publication_order(self):
        for event, dependent, reason in (("client_input", "admitted", "admission"),
                                          ("token", "service_write", "timed write"),
                                          ("terminal", "service_write", "terminal write")):
            args = fixture()
            log = args[0]
            start = next(i for i, row in enumerate(log) if row["event"] == event)
            end = next(i for i, row in enumerate(log) if i > start and row["event"] == dependent)
            for i in range(start+1, end+1):
                log[i]["time_ns"] = log[start]["time_ns"]
            replay(args)
            log.insert(start, log.pop(end))
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, reason):
                replay(args)

    def test_middle_queue_reaps_only_before_receive(self):
        tickets = {i: (dict(step=0),) for i in range(2)}

        def transfer(i, direction):
            return dict(event="transfer_complete", microbatch=i, direction=direction)

        def post(i, count):
            return dict(event="middle_forward_posted", microbatch=i, count=count)

        # Reply before receive is ambiguous: it might have arrived after reap.
        log = [transfer(0, "recv"), post(0, 1), transfer(0, "forward"), transfer(0, "reply"),
               transfer(1, "recv"), post(1, 1), transfer(1, "forward"), transfer(1, "reply")]
        _remote(log, True, False, tickets)
        log[5]["count"] = 2
        _remote(log, True, False, tickets)
        log[3], log[4] = log[4], log[3]
        _remote(log, True, False, tickets)
        for invalid in (1, True, 2.0, 3):
            log[5]["count"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "occupancy"):
                _remote(log, True, False, tickets)

    def test_strict_integers_in_service_protocol(self):
        data = replay(fixture())
        row = data["requests"][0]
        for k in ("ttft_ns", "tpot_ns"):
            del row[k]
        data.update(drained=True, readback=False, profile=False)
        timing(data)
        for key in ("id", "submit_ns", "epoch", "outputs"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                timing(dict(data, requests=[dict(row, **{key:float(row[key])})]))
