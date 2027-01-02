"""Observed CLI windows with independent asynchronous cancellation and local CPU cuts."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from tests.test_t08_rank_local import weights
from tools.t08_physical import _cli_trace, _joint, _observed_wire, verify
from tools.t08_worker import run_rank


def _request(rid, at, length):
    return dict(id=rid, at=at, prompt=[rid+at]*length, max_new_tokens=3)


class CliLifecycle(TestCase):
    def test_remote_wire_uses_recorded_absolute_path_and_local_relative_input(self):
        from layer_streaming.pipeline_wire import PipelineWire, fingerprint, header_limit
        session = "wire"
        limits = dict(max_active=5, top_k=7)
        spec = dict(checkpoint="/former/run/checkpoint", layer_counts=[3,1,4],
                    devices=["cpu:5","cpu:9","cpu:1"], cohort_sizes=[3,2], capture_logits=True)
        limit, version = header_limit(limits["max_active"]), PipelineWire._VERSION
        spans = [(0,0,3),(1,3,4),(2,4,8)]
        def expected(checkpoint):
            contract = dict(topology=[("cpu:5",3),("cpu:9",1),("cpu:1",4)], limits=limits,
                            options={}, cohorts=[3,2], diagnostic=False, observe=True, capture=True,
                            activations=False, checkpoint=checkpoint)
            return dict(version=version, frame_bytes=limit + PipelineWire._LENGTH_BYTES,
                        contract=fingerprint([version, spans, limit, contract, session]))
        self.assertEqual(_observed_wire(spec, limits, session), expected(spec["checkpoint"]))
        direct = dict(spec, checkpoint=".")
        self.assertEqual(_observed_wire(direct, limits, session), expected(str(Path.cwd().resolve())))
        self.assertEqual(direct["checkpoint"], ".")

    def test_remote_middle_thread_and_optional_probe(self):
        spec = dict(layer_counts=[2,3,4], cpu_hold=True)
        rows = [dict(event=e, thread=7) for e in ("rank_open", "rank_load", "connected", "admitted")]
        rows.extend(dict(event="transfer_complete", thread=t, direction=d)
                    for d,t in (("recv",7), ("forward",9), ("reply",9)))
        self.assertEqual(list(_cli_trace(rows, spec, 1)), rows)
        for i, updates in ((0,dict(timing_work={})), (3,dict(thread=8)), (5,dict(thread=7)),
                           (6,dict(thread=10)), (3,dict(event="hold_enter")), (3,dict(event="listening"))):
            bad = deepcopy(rows)
            bad[i].update(updates)
            with self.assertRaises(ValueError):
                list(_cli_trace(bad, spec, 1))
        with self.assertRaises(ValueError):
            list(_cli_trace(rows[:2]+rows[3:4]+rows[2:3], spec, 1))

    def test_cpu_overlap_probe_binds_last_dispatched_ticket(self):
        def job(i, owners, start, stop):
            return dict(step=0, microbatch=i, ids=owners, groups=[owners], buckets=[owners],
                        begin=start, first_gemm=start+1, last_gemm=stop-1, end=stop)

        first = SimpleNamespace(limits=dict(max_inflight=5),
            jobs=[job(0,[1,2],1,5), job(1,[3,4],12,16), job(2,[5,6],18,23)],
            events=dict(forward_posted=[dict(time_ns=n) for n in (6,17,24)],
                        hold_release=[dict(microbatch=2, time_ns=25)],
                        duplex_pending=[dict(microbatch=2, time_ns=35)], ack=[dict(time_ns=36)]))
        last = SimpleNamespace(jobs=[job(0,[1,2],7,33)],
            events=dict(hold_enter=[dict(microbatch=0,time_ns=10)], hold_exit=[dict(microbatch=0,time_ns=28)],
                        return_posted=[dict(time_ns=34)]))
        args = ([first, last], False, dict(cpu_hold=True), True)
        self.assertTrue(_joint(*args)["duplex_pending"])
        for invalid in (1,3):
            for event in ("hold_release", "duplex_pending"):
                first.events[event][0]["microbatch"] = invalid
            with self.assertRaises(ValueError):
                _joint(*args)

    def test_cancel_then_reissue_active_and_queued(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            spec = dict(session="cpu-cli", checkpoint=str(weights(root, "llama")), output=str(out),
                        layer_counts=[1,4,2], local=True, device="cpu", top_k=5, observe=True,
                        prefill_chunk_tokens=8, max_context_tokens=32, page_count=4, page_size=16,
                        max_inflight=2, max_active=2, max_batch_size=1, max_work_item_tokens=8,
                        requests=[_request(1,0,8), _request(2,0,8), _request(1,1,9),
                                  _request(9,2,5), _request(8,2,3), _request(8,3,7), _request(7,25,4)],
                        actions=[dict(at=0, cancel_inflight=[1]), dict(at=1, reorder=[1,2]),
                                 dict(at=2, cancel=[2]), dict(at=3, cancel=[8]),
                                 dict(at=25, cancel_inflight=[7])],
                        options=dict(requestwise_linear=False, dense_compute_mode="packed_live_rows",
                                     attention_mode="bucketed_sdpa"))
            run_rank(spec, 0, device="cpu")
            original = verify(out, spec)
            self.assertTrue(original["passed"])
            records = json.loads((out/"result.json").read_bytes())["requests"]
            self.assertEqual([r["status"] for r in records if r["id"] == 1], ["cancelled", "finished"])
            queued, replacement = (r for r in records if r["id"] == 8)
            self.assertIsNone(queued["epoch"])
            self.assertIsNotNone(replacement["epoch"])
            inflight = [r["occupied"] for r in map(json.loads, (out/"rank-0.jsonl").read_bytes().splitlines())
                        if r["event"] == "cancel_inflight"]
            self.assertEqual(inflight, [2, 1])

            def reject(rank, edit, *, preserve_slots=True):
                path = out / f"rank-{rank}.jsonl"
                data = path.read_bytes()
                rows = list(map(json.loads, data.splitlines()))
                original_times = [r["time_ns"] for r in rows]

                def at(event, mb=None):
                    return next(i for i,r in enumerate(rows) if r["event"] == event
                                and (mb is None or r.get("microbatch") == mb))

                edit(rows, at)
                if preserve_slots and len(original_times) == len(rows):
                    for r, t in zip(rows, original_times, strict=True):
                        r["time_ns"] = t
                path.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
                try:
                    with self.assertRaises(ValueError):
                        verify(out, spec)
                finally:
                    path.write_bytes(data)

            def swap(a, b):
                def edit(rows, at):
                    i, j = at(*a), at(*b)
                    rows[i], rows[j] = rows[j], rows[i]
                return edit

            reject(0, swap(("commit",0), ("result",1)))
            reject(0, swap(("token",1), ("commit",1)))
            reject(0, swap(("last_consume",1), ("token",1)))
            reject(0, swap(("cancel_inflight",), ("result",0)))
            reject(0, swap(("terminal",), ("request_done",)))

            def partial(rows, at):
                row = rows.pop(at("cancel_inflight"))
                i = at("inflight",0)
                rows.insert(i+1, dict(row, time_ns=rows[i]["time_ns"], occupied=1, free_pages=3))

            def late(rows, at):
                row = rows.pop(at("last_consume",0))
                i = at("commit",1)
                rows.insert(i+1, dict(row, time_ns=rows[i]["time_ns"]))

            reject(0, partial, preserve_slots=False)
            reject(0, late, preserve_slots=False)
            reject(0, lambda r,at: r.pop(at("cancel")))
            reject(0, lambda r,at: r[at("rank_open")].update(timing_work={}))
            reject(0, lambda r,at: r[at("inflight")].update(thread=r[0]["thread"]+1))
            for event in ("hold_release", "client_input", "service_write", "listening"):
                reject(0, lambda r,at: r.insert(2, dict(r[1], event=event)))
            reject(0, lambda r,at: r[at("reorder")]["ids"].reverse())
            for key, value in dict(occupied=1, capacity=3, free_pages=0, epoch=2).items():
                reject(0, lambda r,at: r[at("cancel_inflight")].update({key:value}))
            reject(0, lambda r,at: r[at("terminal")].update(free_pages=-1))
            reject(2, lambda r,at: r[at("released")].update(free_pages=-1))

            def skipped_generation(rows, at):
                page, _ = rows[at("stage_done",0)]["kv_pages"][0][0]
                for row in rows:
                    for pages in row.get("kv_pages", ()):
                        for pair in pages:
                            if pair[0] == page:
                                pair[1] += 1

            reject(1, skipped_generation)

            def foreign(rows, at):
                i = at("last_consume", 0)
                rows.insert(i, dict(rows[i], event="result", ids=[1], outcome="candidates"))

            reject(1, foreign)
            bad = deepcopy(spec)
            bad["actions"][0]["cancel_inflight"] = [2]
            with self.assertRaises(ValueError):
                verify(out, bad)
            self.assertEqual(verify(out, spec), original)
