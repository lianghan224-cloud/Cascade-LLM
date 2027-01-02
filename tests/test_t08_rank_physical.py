"""Positive physical replay and tamper rejection for resident CPU PP ranks."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from layer_streaming.dense_fusion import NAMES
from tools.t08_physical import verify
from tools.t08_worker import run_rank
from tests.test_t08_rank_local import weights


class PhysicalReplay(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        if "T08_RANK_EVIDENCE" in os.environ:
            self.tmp = Path(os.environ["T08_RANK_EVIDENCE"]).resolve()/self._testMethodName
            self.tmp.mkdir(parents=True)
        else:
            self.tmp = Path(stack.enter_context(TemporaryDirectory()))
        for name in ("is_available", "get_device_capability", "current_device", "device_count", "_lazy_init"):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError("driver discovery")))

    def execute(self, model, arm, requests, *, diagnostic=False, chunk=40, name=None):
        path = self.tmp / (name or arm)
        packed, grouped = arm in "BD", arm in "CD"
        spec = dict(checkpoint=str(model), output=str(path), session=path.name, layer_counts=[2,5],
                    requests=requests, observe=True, local=True, max_active=len(requests),
                    max_batch_size=len(requests), max_context_tokens=160, prefill_chunk_tokens=chunk,
                    diagnostic=diagnostic, top_k=5, capture_activations=True, capture_logits=True,
                    options=dict(requestwise_linear=not packed, fusions=NAMES if arm=="D" else (),
                                 attention_mode="bucketed_sdpa" if grouped else "requestwise",
                                 dense_compute_mode="packed_live_rows" if packed else None))
        run_rank(spec,0,device="cpu")
        if "T08_RANK_EVIDENCE" in os.environ:
            (path/"spec.json").write_text(json.dumps(spec))
        return path,spec

    def save_report(self, path, report):
        if "T08_RANK_EVIDENCE" in os.environ:
            (path/"physical.json").write_text(json.dumps(report, allow_nan=False))

    @staticmethod
    def wide(n):
        return [dict(id=i, prompt=[i+1]*(33+i), max_new_tokens=i+2, forced_ids=[i+2]*(i+1))
                for i in reversed(range(n))]

    def test_width_and_actual_operators_for_four_arms(self):
        model = weights(self.tmp,"qwen3",tied=True)
        for arm in "ABCD":
            with self.subTest(arm=arm):
                width = 7 if arm in "CD" else 5
                path,spec = self.execute(model,arm,self.wide(width))
                report = verify(path,spec,required_width=width)
                self.save_report(path, report)
                self.assertTrue(report["passed"])
                self.assertFalse(report["qualification"])
                self.assertEqual(report["delivered"], sum(range(2,width+2)))
                self.assertEqual(report["decode_widths"],list(range(width,0,-1)))
                tick = report["work"][1]
                self.assertEqual(len(tick["groups"]),1 if arm in "BD" else width)
                self.assertEqual(len(tick["buckets"]),1 if arm in "CD" else width)
                self.assertEqual(tick["ids"],list(reversed(range(width))))
                self.assertEqual(report["ranks"][1]["layers"],(2,3,4,5,6))
                json.dumps(report, allow_nan=False)
                with self.assertRaises(ValueError):
                    verify(path,spec,require_joint=True)
                with self.assertRaises(ValueError):
                    verify(path,spec,required_width=width-1)

    def test_chunked_head_applicability_and_ordinary_progress(self):
        requests = [dict(id=n,prompt=[2]*n,max_new_tokens=1) for n in (127,128,129)]
        model = weights(self.tmp,"llama")
        for diag in (False,True):
            path,spec = self.execute(model,"D",requests,name=str(diag),chunk=64,diagnostic=diag)
            report = verify(path,spec)
            self.save_report(path, report)
            self.assertEqual([len(r["valid_rows"]) for r in report["work"]],[0,2,1])
            self.assertEqual([len(r["head_rows"]) for r in report["work"]],
                             [192,191,1] if diag else [0,2,1])
            first, last = (r["fusions"] for r in report["ranks"])
            head, = (r for r in last if r["name"]=="final_head")
            self.assertEqual(head["cpu_reference"],2+int(diag))
            self.assertEqual(head["actual"],0)
            self.assertEqual(head["exclusions"]["empty_head_selection"],int(not diag))
            self.assertEqual(sum(r["exclusions"]["pipeline_boundary"] for r in first),3)
            self.assertEqual(sum(r["exclusions"]["model_end"] for r in last),3)
            self.assertEqual(sum(r["exclusions"]["non_terminal_rank"] for r in first),3)

    @unittest.skipUnless(sys.platform.startswith("linux") and torch.version.cuda is None
                         and torch.version.hip is None, "Linux CPU-only torch required")
    def test_joint_two_five_owner_microbatches(self):
        model = weights(self.tmp, "llama")
        requests = [dict(id=i+1, prompt=[i+2]*(33+i%5), max_new_tokens=i%5+2,
                         forced_ids=[i+1]*(i%5+1), at=0, eos_token_ids=[]) for i in range(10)]
        path = self.tmp/"joint"
        spec = dict(checkpoint=str(model), output=str(path), layer_counts=[2,5],
                    requests=requests, actions=[], max_active=10, max_batch_size=5, max_inflight=2,
                    page_count=36, page_size=16, prefill_chunk_tokens=40, max_work_item_tokens=200,
                    max_context_tokens=47, top_k=10, observe=True, diagnostic=False, cpu_hold=True,
                    capture_activations=True, capture_logits=True,
                    options=dict(requestwise_linear=False, dense_compute_mode="packed_live_rows",
                                 attention_mode="bucketed_sdpa", fusions=NAMES))
        source = self.tmp/"spec.json"
        source.write_text(json.dumps(spec))
        worker = Path(__file__).resolve().parents[1]/"tools"/"t08_worker.py"
        subprocess.run([sys.executable,"-B","-I",str(worker),"--spec",str(source)],
                       check=True,timeout=120)
        report = verify(path,spec,require_joint=True)
        self.save_report(path,report)
        self.assertEqual(report["joint"]["owners"],[[1,2,3,4,5],[6,7,8,9,10]])
        self.assertTrue(report["joint"]["duplex_pending"])
        self.assertFalse(report["joint"]["gpu_overlap_proven"])
        self.assertEqual(report["delivered"],40)
        log = path/"rank-1.jsonl"
        original = log.read_bytes()
        try:
            log.write_bytes(b"".join(line for line in original.splitlines(keepends=True)
                                     if json.loads(line)["event"] != "hold_enter"))
            with self.assertRaises(ValueError):
                verify(path,spec,require_joint=True)
        finally:
            log.write_bytes(original)

    def test_tamper_rejection(self):
        model = weights(self.tmp,"llama")
        path,spec = self.execute(model,"D",self.wide(7))
        verify(path,spec,required_width=7)
        log = path / "rank-1.jsonl"
        original = log.read_bytes()

        def corrupted(kind, change, *, phase=None, point=None):
            rows = list(map(json.loads, original.splitlines()))
            row = next(r for r in rows if r["event"]==kind and (
                phase is None or phase==r["phase"]) and (point is None or r["point"]==point))
            change(row)
            log.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
            with self.assertRaises(ValueError):
                verify(path,spec,required_width=7)

        corrupted("attention_group", lambda r:r.update(batch_size=4,owner_ids=r["owner_ids"][:4]),
                  phase="decode")
        corrupted("gemm", lambda r:r.update(m=1,owner_ids=r["owner_ids"][:1]),phase="decode")
        corrupted("gemm", lambda r:r.update(layer=0))
        corrupted("gemm", lambda r:r.update(event="missing"))
        corrupted("fusion", lambda r:r.update(event="missing"))
        corrupted("attention_route", lambda r:r["route"].update(layer=2))
        corrupted("rank_load", lambda r:r["weights"][0].update(arena_offset=1))
        corrupted("tap", lambda r:r.update(consumers={}),point="rank_cpu_unit")
        corrupted("stage_done", lambda r:r["kv_pages"][0][0].__setitem__(1,0))
        corrupted("stage_done", lambda r:r.update(head_rows=[]))
        corrupted("stage_start", lambda r:r.update(session="foreign"))
        corrupted("candidate_ready", lambda r:r.update(outcome="no_output"))
        log.write_bytes(original)
        post = path / "activation-1-0-recv.pt"
        values = torch.load(post,map_location="cpu",weights_only=True)
        values[0,0,0] += 1
        torch.save(values,post)
        with self.assertRaisesRegex(ValueError,"transfer differs bitwise"):
            verify(path,spec,required_width=7)
