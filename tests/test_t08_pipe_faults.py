"""Linux CPU-only failures against actual Gloo links, with bounded worker teardown."""

from contextlib import redirect_stderr, redirect_stdout
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import traceback
import unittest
from unittest.mock import patch
import uuid

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_t08_rank_local import weights
from layer_streaming.pipeline_trace import PipelineTrace
from layer_streaming.pipeline_wire import PipelineWire
from layer_streaming.pipeline_window import PipelineStage
from tools.t08_worker import run_rank


def _child(spec, rank, fault):
    """Only the fault harness modifies I/O. Production has no injected exception switch."""
    path = Path(spec["output"]) / f"child-{rank}.log"
    send = PipelineWire.send
    reconstruct = PipelineStage.reconstruct
    point = PipelineTrace.point
    injected = False
    target = 2 if fault == "old_generation" else 1

    def trigger(trace):
        nonlocal injected
        injected = True
        trace("fault_injection", kind=fault, microbatch=target)

    def broken_send(self, edge, body, pending):
        if not injected and edge.kind == "pp" and body.get("microbatch") == target:
            if fault in ("duplicate", "reorder"):
                trigger(self.trace)
                self.sent[edge] += -1 if fault == "duplicate" else 1
            elif fault == "wrong_dtype":
                trigger(self.trace)
                body = dict(body, dtype="torch.float32")
            elif fault == "wrong_segment":
                trigger(self.trace)
                self.spans[edge.target_rank] = self.spans[edge.source_rank]
            elif fault == "wrong_session":
                trigger(self.trace)
                self.contract = "foreign"
        if (not injected and edge.kind == "pp_control" and body.get("op") == "work"
                and body["intent"]["microbatch"] == target):
            if fault in ("old_generation", "wrong_position", "wrong_phase"):
                trigger(self.trace)
                change = {"old_generation": dict(epochs=[1]), "wrong_position": dict(starts=[0]),
                          "wrong_phase": dict(phase="prefill")}[fault]
                body = dict(body, intent=dict(body["intent"], **change))
        if not injected and edge.kind == "pp_ack" and body.get("microbatch") == target:
            if fault == "wrong_owner":
                trigger(self.trace)
                body = dict(body, ids=[999])
            elif fault == "lost_reply":
                trigger(self.trace)
                return
        return send(self, edge, body, pending)

    def broken_page(self, intent, **kwargs):
        if (not injected and rank and intent["microbatch"] == target and fault == "stale_page"):
            trigger(self.trace)
            state = self.states[intent["ids"][0]]
            state.block_table.handles[0].generation -= 1
        return reconstruct(self, intent, **kwargs)

    def broken_compute(self, name, ticket, **details):
        if not injected and rank and ticket.microbatch == target:
            if name == "gemm" and fault in ("crash", "partial_stage"):
                trigger(self)
                if fault == "crash":
                    os._exit(17)
                raise RuntimeError("injected middle of a real local stage")
            if name == "before_return" and fault in ("late", "timeout"):
                trigger(self)
                sleep(0.15 if fault == "late" else spec["timeout_seconds"] + 0.3)
        return point(self, name, ticket, **details)

    with path.open("x") as log, redirect_stdout(log), redirect_stderr(log), \
            patch.object(PipelineWire, "send", broken_send), \
            patch.object(PipelineStage, "reconstruct", broken_page), \
            patch.object(PipelineTrace, "point", broken_compute):
        try:
            run_rank(spec, rank, device="cpu")
        except BaseException:
            traceback.print_exc()
            raise SystemExit(1)


def _rows(folder, rank):
    return [json.loads(line) for line in (folder / f"rank-{rank}.jsonl").read_text().splitlines()]


@unittest.skipUnless(sys.platform.startswith("linux") and torch.version.cuda is None
                     and torch.version.hip is None, "requires Linux CPU-only torch")
class PipelineFaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if "T08_PIPE_EVIDENCE" in os.environ:
            cls.root = Path(os.environ["T08_PIPE_EVIDENCE"]).resolve() / "faults"
            cls.root.mkdir(parents=True)
        else:
            temp = TemporaryDirectory()
            cls.addClassCleanup(temp.cleanup)
            cls.root = Path(temp.name)
        cls.model = weights(cls.root, "llama")

    def trial(self, fault):
        out = self.root / fault
        out.mkdir()
        spec = dict(checkpoint=str(self.model), output=str(out), layer_counts=[3, 4],
                    requests=[dict(id=9, prompt=[1, 3, 6], max_new_tokens=2),
                              dict(id=9, prompt=[7, 8, 2], max_new_tokens=2, at=2)],
                    max_active=1, max_batch_size=1, max_work_item_tokens=4,
                    prefill_chunk_tokens=4, max_context_tokens=12, page_size=16, page_count=1,
                    session=uuid.uuid4().hex, timeout_seconds=1.5, idle_timeout_seconds=3,
                    init_method=(out / "store").as_uri(), observe=True)
        (out / "spec.json").write_text(json.dumps(spec, indent=2))
        context = multiprocessing.get_context("fork")
        workers = [context.Process(target=_child, args=(spec, rank, fault))
                   for rank in range(len(spec["layer_counts"]))]
        start = monotonic()
        for worker in workers:
            worker.start()
        try:
            for worker in workers:
                worker.join(timeout=max(0, 12 - (monotonic() - start)))
            self.assertFalse(any(w.is_alive() for w in workers), "stuck Gloo peer")
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.kill()
                    worker.join(2)
            (out / "exits.json").write_text(json.dumps(
                dict(elapsed=monotonic() - start, codes=[w.exitcode for w in workers])))
        rows = [_rows(out, rank) for rank in range(len(workers))]
        injections = [r for rs in rows for r in rs if r["event"] == "fault_injection"]
        self.assertEqual(len(injections), int(fault != "restart"))
        commits = [r for r in rows[0] if r["event"] == "commit"]
        if fault in ("late", "restart"):
            self.assertEqual([w.exitcode for w in workers], [0] * len(workers))
            self.assertEqual([r["microbatch"] for r in commits], [0, 1, 2, 3])
            self.assertEqual([r["epochs"] for r in commits], [[1], [1], [2], [2]])
            if fault == "late":
                self.assertGreaterEqual(commits[1]["time_ns"] - injections[0]["time_ns"], 140_000_000)
            for log in rows:
                self.assertEqual([r["free_pages"] for r in log if r["event"] == "drained"], [1])
            self.assertTrue(json.loads((out / "result.json").read_text())["drained"])
        else:
            target = injections[0]["microbatch"]
            self.assertNotEqual(workers[0].exitcode, 0)
            self.assertFalse((out / "result.json").exists())
            self.assertEqual([r["microbatch"] for r in commits], list(range(target)))
            self.assertTrue(any(r["event"] == "quarantined" and not r["reusable"] for r in rows[0]))
            self.assertFalse(any(r["event"] == "drained" for r in rows[0]))
            self.assertFalse(any(r["event"] == "token" and r["microbatch"] >= target for r in rows[0]))

    def test_link_and_lifecycle_fail_closed_then_fresh_session(self):
        for fault in ("duplicate", "reorder", "wrong_dtype", "wrong_segment", "wrong_session",
                      "wrong_position", "wrong_phase", "old_generation", "wrong_owner", "stale_page",
                      "partial_stage", "lost_reply", "timeout", "late", "crash", "restart"):
            with self.subTest(fault=fault):
                self.trial(fault)


if __name__ == "__main__":
    unittest.main()
