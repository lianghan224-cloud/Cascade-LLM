"""CPU/Gloo integration. Synthetic token IDs exercise the real T07 request geometry."""
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

import torch
from safetensors.torch import save_file

from tests import test_r1_rank_gloo as gloo
from tools.t07_scenes import build
from tools.t07_selection import digest
from tools.t08_model import prepare, _geometry, _required
from tools.t08_physical import verify
from tools.t08_score import compare, extract
from tools.t08_study import job


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False)


def model(root, family):
    qwen = family == "qwen3"
    config = dict(model_type=family, hidden_size=40 if qwen else 24, intermediate_size=77,
                  num_hidden_layers=5, num_attention_heads=4 if qwen else 3, head_dim=8,
                  num_key_value_heads=2 if qwen else 1, tie_word_embeddings=qwen,
                  rms_norm_eps=1e-5, rope_theta=10000., hidden_act="silu", torch_dtype="bfloat16",
                  vocab_size=263, max_position_embeddings=160)
    rng = torch.Generator(device="cpu").manual_seed(3719)
    tensors = {name: (.035*torch.randn(shape, generator=rng)+int("norm" in name)).bfloat16()
               for name, shape in _required(_geometry(config))}
    path = root/family
    path.mkdir()
    save(path/"config.json", config)
    save_file(tensors, str(path/"model.safetensors"))
    return path, prepare(path)


@unittest.skipUnless("fork" in multiprocessing.get_all_start_methods() and
                     torch.version.cuda is None and torch.version.hip is None, "CPU-only fork Gloo")
class JointShapes(unittest.TestCase):
    def setUp(self):
        before = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, before)
        if "T08_JOINT_EVIDENCE" in os.environ:
            self.root = Path(os.environ["T08_JOINT_EVIDENCE"]).resolve()/self._testMethodName
            self.root.mkdir(parents=True)
        else:
            tmp = TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            self.root = Path(tmp.name)

    def execute(self, path, manifest, case, *, width=None):
        cuts = [1, 3, 1] if manifest["geometry"]["qk_norm"] else [2, 1, 2]
        joint = width is None
        profile = dict(arm="D", device="cpu", layer_counts=cuts, max_inflight=2 if joint else 1,
                       joint=joint, fusions=[], depth=0, model=path.name)
        role = "teacher-ordinary"
        plan = job(path, manifest, profile, case, "pp", role, {})
        out = self.root/(path.name+"-"+case["case_id"])
        spec = dict(plan["work"], output=str(out), session=uuid4().hex, init_method=(out/"store").as_uri())
        if joint:
            # Explicit transport probe. The extra cancellation is outside T07 scoring.
            spec["actions"] = [dict(at=0, cancel_inflight=[5])]
        save(self.root/(out.name+".plan.json"), plan)
        self.assertEqual(gloo.Forwarding.run_group(self, spec), [0]*len(cuts))
        report = verify(out, spec, required_width=width, require_joint=joint)
        save(out/"physical.json", report)
        self.assertEqual(report["transport"], "gloo")
        self.assertFalse(report["qualification"])
        self.assertEqual(len({r["pid"] for r in report["ranks"]}), len(cuts))
        for r, stage in zip(report["ranks"], plan["ranks"], strict=True):
            self.assertEqual(list(r["layers"]), list(range(stage["begin"], stage["end"])))
            self.assertEqual(r["loaded_weight_bytes"], stage["budget"]["host_weight_bytes"])
            opened, = gloo.rows(out, r["rank"], "rank_open")
            self.assertEqual(digest(opened["local_weights"]), stage["weight_roles"])
            drained, = gloo.rows(out, r["rank"], "drained")
            self.assertEqual((drained["owners"], drained["free_pages"]), (0, spec["page_count"]))
        self.assertEqual(len(gloo.rows(out, 1, "middle_forward_posted")), report["microbatches"])
        self.assertEqual(len(gloo.rows(out, 0, "ack")), (len(cuts)-1)*report["microbatches"])
        for live in report["work"]:
            self.assertTrue(all(n > 0 for n in live["gemms"]))
            self.assertEqual(live["groups"], [live["ids"]])
        if joint:
            self.assertEqual(report["joint"]["owners"], [[1, 2, 3], [4, 5, 6]])
            self.assertTrue(report["joint"]["duplex_pending"])
            self.assertFalse(report["joint"]["gpu_overlap_proven"])
            self.assertEqual(report["delivered"], 15)
            cancel, = gloo.rows(out, 0, "cancel_inflight")
            self.assertEqual((cancel["id"], cancel["occupied"]), (5, 2))
            return out, spec
        self.assertEqual([len(r["ids"]) for r in report["work"]], plan["expected"]["widths"])
        self.assertEqual(report["decode_widths"], list(range(width, 0, -1)))
        self.assertEqual(report["delivered"], sum(range(2, width+2)))
        return extract(out, case, role, cuts, manifest["geometry"]["vocab"])

    def test_width_order_and_shrink(self):
        data = dict(prompt_ids=[(i*73 + i//17) % 263 for i in range(2048)])
        for family in ("llama", "qwen3"):
            path, manifest = model(self.root, family)
            for scene in ("wide5", "wide7", "reorder7"):
                _, case, _ = build("llama" if family == "llama" else "qwen", scene,
                                   dict(limits={}, native={}), {}, data)
                rows = self.execute(path, manifest, case, width=5 if scene == "wide5" else 7)
                if scene == "wide7":
                    reference = rows
                    original = case["requests"]
                if scene == "reorder7":
                    self.assertEqual(case["requests"], original[::-1])
                    verdict = compare(case, "teacher-ordinary", rows, reference, against="scene")
                    save(self.root/(family+"-order.json"), verdict)
                    self.assertTrue(verdict["passed"])

    def test_multirequest_and_clock(self):
        case = dict(schema="cascade.d2.case.v1", case_id="overlap", panel="boundary",
                    requests=[dict(id=f"r{i}", prompt_ids=[i, 23, 17, 7, 2], forced_ids=[2, i]) for i in range(6)],
                    limits=dict(max_active=6, max_batch_requests=3, max_batch_tokens=24, page_count=12,
                                page_size=16, prefill_chunk_tokens=8, max_context_tokens=16))
        for family in ("llama", "qwen3"):
            path, manifest = model(self.root, family)
            out, spec = self.execute(path, manifest, case)
            self.clock_negatives(out, spec)

    def clock_negatives(self, out, spec):
        # Never mutate originals. Overlay only the selected in-memory log.
        from io import BytesIO
        from unittest.mock import patch
        from tools.t08_cli_trace import _entries
        log = out/"rank-1.jsonl"
        rows = [json.loads(line) for line in log.read_bytes().splitlines()]
        original = Path.open
        def replay(path, *args, **kwargs):
            if path == log and args == ("rb",):
                return BytesIO(content)
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", replay):
            for change in ("clock", "pid", "session", "earlier", "truncated"):
                edited = deepcopy(rows)
                if change == "clock":
                    edited[-1]["time_ns"] = edited[-2]["time_ns"]-1
                elif change == "pid":
                    edited[-1]["pid"] += 1
                elif change == "session":
                    edited[-1]["session"] = uuid4().hex
                elif change == "earlier":
                    # Entire ledger is monotonic but predates its sender.
                    for i, r in enumerate(edited, 1):
                        r["time_ns"] = i
                else:
                    edited.pop()
                content = b"".join(json.dumps(row).encode()+b"\n" for row in edited)
                with self.assertRaises(ValueError):
                    if change in ("clock", "pid", "session"):
                        list(_entries(log, spec["session"], 1))
                    else:
                        verify(out, spec, require_joint=True)
