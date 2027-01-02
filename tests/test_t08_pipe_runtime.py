"""Positive, replayable Linux CPU/Gloo CLI and loopback checks using actual tiny weights."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns, sleep
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_t08_rank_local import weights
from layer_streaming.dense_fusion import NAMES


def request(i, n, count=4, **kwargs):
    return dict(id=i, prompt=[(j + i) % 101 for j in range(n)], max_new_tokens=count, seed=200+i, **kwargs)


def events(out, rank, event=None):
    rows = [json.loads(line) for line in (out / f"rank-{rank}.jsonl").read_text().splitlines()]
    return [row for row in rows if event is None or row["event"] == event]


def raw(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
        raise ValueError(f"missing or invalid tensor {path.name}")
    return value


def bitwise(a, b):
    x, y = raw(a), raw(b)
    return (x.dtype == y.dtype and x.shape == y.shape and
            torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)))


def capture_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)


def cpu_spec(root, name, model, cuts, requests, **kw):
    spec = dict(checkpoint=str(root / model), output=str(root / name), layer_counts=cuts,
                requests=requests, max_active=len(requests), max_batch_size=len(requests),
                page_count=40, page_size=16, prefill_chunk_tokens=64, max_context_tokens=160,
                top_k=10, capture_activations=True, capture_logits=True, timeout_seconds=12,
                observe=True, options=dict(requestwise_linear=False, dense_compute_mode="packed_live_rows",
                                           attention_mode="bucketed_sdpa", fusions=NAMES))
    spec.update(kw)
    path = root / (name + ".json")
    capture_json(path, spec)
    return [sys.executable, "-B", "-I", str(ROOT / "tools" / "t08_worker.py"), "--spec", str(path)]


@unittest.skipUnless(sys.platform.startswith("linux") and torch.version.cuda is None
                     and torch.version.hip is None, "requires Linux CPU-only torch")
class PipelineExecution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if "T08_PIPE_EVIDENCE" in os.environ:
            cls.root = Path(os.environ["T08_PIPE_EVIDENCE"]).resolve() / "execution"
            cls.root.mkdir(parents=True)
        else:
            temp = TemporaryDirectory()
            cls.addClassCleanup(temp.cleanup)
            cls.root = Path(temp.name)
        cls.models = ("llama", "qwen3")
        for model in cls.models:
            weights(cls.root, model, tied=model == "qwen3")

    def cli(self, name, model, cuts, requests, **kw):
        cmd = cpu_spec(self.root, name, model, cuts, requests, **kw)
        out = self.root / name
        with (self.root / (name + ".log")).open("x") as log:
            subprocess.run(cmd, check=True, cwd=ROOT, timeout=90, stdout=log, stderr=log)
        self.check_group(out, cuts, kw.get("local", False))
        return out

    def check_group(self, out, cuts, local):
        result = json.loads((out / "result.json").read_text())
        self.assertTrue(result["drained"])
        mb = list(range(result["microbatches"]))
        commits = events(out, 0, "commit")
        self.assertEqual([x["microbatch"] for x in commits], mb)
        pids = set()
        for rank, count in enumerate(cuts):
            log = events(out, rank)
            self.assertTrue(all(e["session"] == result["session"] and e["rank"] == rank for e in log))
            pids.add(log[0]["pid"])
            self.assertEqual(log[-1]["event"], "drained")
            self.assertEqual(log[-1]["owners"], 0)
            self.assertEqual(log[-1]["free_pages"], log[-1]["page_count"])
            stages = events(out, rank, "stage_done")
            self.assertEqual([s["microbatch"] for s in stages], mb)
            for stage, commit in zip(stages, commits, strict=True):
                self.assertEqual(stage["layer_start"], sum(cuts[:rank]))
                self.assertEqual(stage["layer_stop"], sum(cuts[:rank])+count)
                for key in ("phase", "ids", "epochs", "starts", "lengths", "valid_rows", "head_rows"):
                    self.assertEqual(stage[key], commit[key])
                self.assertEqual(stage["kv_lengths"], [s + n for s, n in zip(stage["starts"], stage["lengths"])])
                if rank + 1 < len(cuts):
                    self.assertIsNone(stage["logits_file"])
                    i = stage["microbatch"]
                    if (out / f"activation-{rank}-{i}-send.pt").exists():
                        self.assertTrue(bitwise(out / f"activation-{rank}-{i}-send.pt",
                                                out / f"activation-{rank+1}-{i}-recv.pt"))
                elif stage["logits_file"]:
                    self.assertEqual(raw(out / stage["logits_file"]).shape, (len(stage["head_rows"]), 131))
        self.assertEqual(len(pids), 1 if local else len(cuts))
        if not local and len(cuts) > 1:
            workers = json.loads((out / "group.json").read_text())["workers"]
            self.assertEqual({r["pid"] for r in workers if r["exit"] == 0}, pids)

    def test_prefill_boundary_no_output_and_fixed_trajectory(self):
        inputs = [request(i, n, 3, forced_ids=[11+i, 23+i]) for i, n in enumerate((127, 128, 129), 1)]
        for model in self.models:
            with self.subTest(model=model):
                base = self.cli("ordinary-" + model, model, [2, 5], inputs, max_work_item_tokens=192)
                diag = self.cli("diagnostic-" + model, model, [2, 5], inputs, max_work_item_tokens=192,
                                diagnostic=True)
                ordinary = events(base, 0, "commit")
                expanded = events(diag, 0, "commit")
                self.assertEqual([len(x["delivered_rows"]) for x in ordinary if x["phase"] == "prefill"],
                                 [0, 2, 1])
                self.assertEqual(ordinary[0]["head_rows"], [])
                self.assertEqual(ordinary[0]["input_end_rows"], [63, 127, 191])
                self.assertEqual(events(base, 1, "candidate_ready")[0]["outcome"], "no_output")
                self.assertFalse(any(r["operation"] == "lm_head" and r["microbatch"] == 0
                                     for r in events(base, 1, "gemm")))
                for a, b in zip(ordinary, expanded, strict=True):
                    self.assertEqual(a["head_rows"], a["valid_rows"])
                    self.assertEqual(b["head_rows"], list(range(sum(b["lengths"]))))
                    for key in ("ids", "phase", "starts", "lengths", "delivered_rows", "epochs"):
                        self.assertEqual(a[key], b[key])
                for output in (base, diag):
                    for req in inputs:
                        token_events = [e for e in events(output, 0, "token") if e["id"] == req["id"]]
                        self.assertEqual([r["next_input"] for r in token_events], req["forced_ids"] + [None])
                        self.assertEqual([r["position"] for r in token_events],
                                         list(range(len(req["prompt"])-1, len(req["prompt"])+2)))

    def test_joint_overlap_return_pressure_and_local_cuts(self):
        inputs = [request(i, 5, 3) for i in range(1, 7)]
        kw = dict(max_batch_size=3, prefill_chunk_tokens=8, max_work_item_tokens=24,
                  max_inflight=2, actions=[dict(at=0, cancel_inflight=[4])])
        for model in self.models:
            with self.subTest(model=model):
                cuts = [1, 4, 2] if model == "qwen3" else [3, 4]
                last = len(cuts) - 1
                pair = self.cli("joint-" + model, model, cuts, inputs, cpu_hold=True, **kw)
                oracle = self.cli("local-" + model, model, cuts, inputs, local=True, **kw)
                from tools.t08_physical import verify
                spec = json.loads((self.root / ("joint-" + model + ".json")).read_text())
                report = verify(pair, spec, require_joint=True)
                self.assertTrue(report["passed"])
                capture_json(self.root / ("joint-" + model + ".physical.json"), report)
                files = {p.name for p in pair.glob("*.pt")}
                self.assertEqual(files, {p.name for p in oracle.glob("*.pt")})
                self.assertTrue(files and all(bitwise(pair / name, oracle / name) for name in files))
                for rank in range(len(cuts)):
                    for output in (pair, oracle):
                        self.assertTrue(events(output, rank, "fusion"))
                        self.assertTrue(all(e["microbatch"] is not None for e in events(output, rank, "fusion")))
                        for mb in (0, 1):
                            gemms = [e for e in events(output, rank, "gemm")
                                     if e["microbatch"] == mb and e["layer"] is not None]
                            self.assertTrue(gemms and all(e["m"] == 15 for e in gemms))
                            groups = [e for e in events(output, rank, "attention_group") if e["microbatch"] == mb]
                            self.assertEqual([e["batch_size"] for e in groups], [3] * cuts[rank])
                hold = events(pair, last, "hold_enter")[0]["time_ns"]
                done = events(pair, 0, "stage_done")[1]
                cancel = events(pair, 0, "cancel_inflight")[0]
                self.assertEqual((cancel["occupied"], cancel["capacity"]), (2, 2))
                self.assertNotEqual(cancel["thread"], done["thread"])
                self.assertTrue(hold < done["time_ns"] < cancel["time_ns"]
                                < events(pair, last, "hold_exit")[0]["time_ns"])
                self.assertTrue(events(pair, 0, "forward_posted")[1]["time_ns"]
                                < events(pair, last, "return_posted")[0]["time_ns"]
                                < events(pair, 0, "duplex_pending")[0]["time_ns"])
                self.assertFalse(any(row["id"] == 4 for row in events(pair, 0, "token")))
                self.assertEqual([r["status"] for r in events(pair, 0, "terminal") if r["id"] == 4],
                                 ["cancelled"])

    def test_sampling_reorder_dynamic_reuse_and_depth(self):
        sampling = dict(top_k=7, temperature=0.84, top_p=0.92, min_p=0.01,
                        presence_penalty=0.3, repetition_penalty=1.15, frequency_penalty=0.1,
                        min_new_tokens=2)
        inputs = [request(i, 1 + i % 3, n, sampling=sampling)
                  for i, n in enumerate((3, 5, 5, 3, 4, 6, 4), 1)]
        kw = dict(page_count=7, max_active=7, max_batch_size=7, prefill_chunk_tokens=4,
                  options=dict(requestwise_linear=True, attention_mode="requestwise"))
        base = self.cli("sampling-base", "llama", [2, 5], inputs, **kw)
        actions = [dict(at=1, reorder=[5, 4, 1, 7, 3, 2, 6]), dict(at=2, cancel=[3])]
        reborn = request(3, 1, 3, sampling=sampling, at=2)
        trial = self.cli("sampling-reordered", "llama", [2, 5], inputs+[reborn], actions=actions, **kw)
        stages = events(trial, 0, "stage_done")
        self.assertEqual(stages[1]["ids"], actions[0]["reorder"])
        self.assertTrue(any(len(row["ids"]) < 7 for row in stages))
        old = [r for r in events(trial, 0, "terminal") if r["id"] == 3]
        self.assertEqual([r["status"] for r in old], ["cancelled", "finished"])
        self.assertNotEqual(old[0]["epoch"], old[1]["epoch"])
        pages = [r["kv_pages"][r["ids"].index(3)][0] for r in stages if 3 in r["ids"]]
        self.assertEqual(pages[0][0], pages[-1][0])
        self.assertGreater(pages[-1][1], pages[0][1])
        for rid in (1, 2, 4, 5, 6, 7):
            expected = [r["token"] for r in events(base, 0, "token") if r["id"] == rid]
            self.assertEqual(expected, [r["token"] for r in events(trial, 0, "token") if r["id"] == rid])
        first = {r["id"]: r["token"] for r in reversed(events(base, 0, "token"))}
        masked = [dict(row, eos_token_ids=[first[row["id"]]]) for row in inputs]
        deep = self.cli("sampling-depth", "llama", [2, 5], masked, **dict(kw, max_batch_size=3,
                         max_inflight=3))
        self.assertEqual(max(e["count"] for e in events(deep, 0, "inflight")), 3)
        for rid, banned in first.items():
            tokens = [r["token"] for r in events(deep, 0, "token") if r["id"] == rid]
            self.assertGreaterEqual(len(tokens), 2)
            self.assertNotIn(banned, tokens[:2])


    def test_http_disconnect_refill_and_sse(self):
        for model in self.models:
            with self.subTest(model=model):
                name = "http-" + model
                out = self.root / name
                cmd = cpu_spec(self.root, name, model, [2, 5], [], max_batch_size=3, max_active=6,
                               max_inflight=2, max_queued=10, prefill_chunk_tokens=8,
                               http=dict(port=0, timeout_seconds=30, idle_lease_seconds=8),
                               capture_activations=False, capture_logits=False)
                with (self.root / (name + ".log")).open("x") as log:
                    child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
                    try:
                        ready = out / "ready.json"
                        deadline = monotonic() + 35
                        while not ready.is_file():
                            if child.poll() is not None or monotonic() >= deadline:
                                self.fail("HTTP group did not become ready")
                            sleep(0.025)
                        host = json.loads(ready.read_text())
                        self.assertEqual(host["host"], "127.0.0.1")

                        def run_request(owner, count, *, reset=False, eos=()):
                            client = HTTPConnection(host["host"], host["port"], timeout=10)
                            inputs = dict(prompt_tokens=[owner]*9, sampling=dict(max_new_tokens=count),
                                          eos_token_ids=list(eos))
                            try:
                                client.request("POST", "/v1/generate", json.dumps(inputs))
                                s = client.sock
                                response = client.getresponse()
                                self.assertEqual(response.status, 200)
                                self.assertIn("text/event-stream", response.getheader("Content-Type"))
                                rows = []
                                while True:
                                    header = response.readline().decode().rstrip()
                                    if not header:
                                        break
                                    self.assertTrue(header.startswith("event: "))
                                    payload = json.loads(response.readline().decode().removeprefix("data: "))
                                    self.assertEqual(response.readline(), b"\n")
                                    rows.append(dict(event=header[7:], value=payload, time_ns=monotonic_ns()))
                                    if reset:
                                        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                                        response.close()
                                        break
                                capture_json(out / f"client-{owner}-{count}.json", rows)
                                return rows
                            finally:
                                client.close()

                        with ThreadPoolExecutor(max_workers=4) as clients:
                            results = list(clients.map(lambda i: run_request(i, 4), (5, 7, 9, 11)))
                        for stream in results:
                            self.assertEqual([e["event"] for e in stream], ["token"]*4+["done"])
                            self.assertEqual(stream[-1]["value"]["finish_reason"], "length")
                        partial = run_request(18, 120, reset=True)
                        self.assertEqual(len(partial), 1)
                        cancelled = partial[0]["value"]["request_id"]
                        # Natural EOS uses the model's observed first greedy token
                        # as this new request's stop ID. No generated token is fed.
                        stop = results[0][0]["value"]["token_id"]
                        complete = run_request(5, 6, eos=[stop])
                        self.assertEqual([e["event"] for e in complete], ["token", "done"])
                        self.assertEqual(complete[-1]["value"]["finish_reason"], "eos")
                        (out / "stop").touch()
                        self.assertEqual(child.wait(timeout=20), 0)
                    finally:
                        if child.poll() is None:
                            import signal
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait(timeout=5)
                self.check_group(out, [2, 5], False)
                terminal = events(out, 0, "terminal")
                self.assertEqual(len({r["id"] for r in terminal}), 6)
                self.assertEqual([r["status"] for r in terminal if r["id"] == cancelled], ["cancelled"])
                written = [r for r in events(out, 0, "service_write") if r["sse"] == "token"]
                for stream in results + [complete]:
                    rid = stream[0]["value"]["request_id"]
                    receipts = [r for r in written if r["id"] == rid]
                    self.assertEqual([e["value"] for e in stream[:-1]], [r["value"] for r in receipts])
                    self.assertEqual([r["position"] for r in receipts], list(range(8, 8+len(receipts))))
                    self.assertTrue(all(r["epoch"] for r in receipts))


if __name__ == "__main__":
    unittest.main()
