"""T08 R7 positive and negative replay fixtures. No hardware qualification."""
from copy import deepcopy
import math
import os
from unittest import TestCase, mock

import torch

from layer_streaming.cli import legacy_dense_arguments
from tools.t08_score import compare
from tools.t08_review import conclusive


def example(change):
    requests = [dict(id=k, prompt_ids=[1, 2], forced_ids=[3]) for k in ("red", "blue")]
    case = dict(requests=requests, limits=dict(page_size=8, page_count=8, max_active=2,
                max_batch_requests=2, max_batch_tokens=8, prefill_chunk_tokens=8))
    y = torch.arange(15, -1, -1, dtype=torch.float32)
    if change == "swap":
        y[9:11] = torch.tensor([6.01, 6.])
    x = y.clone()
    if change == "tail":
        x[-1] = .03125
    if change == "swap":
        x[9:11] = x[9:11].flip(0)
    if change == "offset":
        x += .125
    if change == "winner":
        x[0] = -1
    def group(v):
        return {r["id"]: {i: v.clone() for i in [1, 2]} for r in requests}
    return case, group(x), group(y)


class R7(TestCase):
    def test_host_storage_preflight_keeps_explicit_contracts(self):
        from layer_streaming import ExecutionPolicy
        from tools.run_llama31 import resolve_host_storage
        old = ExecutionPolicy(cpu_weight_mode="full_pinned")
        auto = dict(weight_store="default", vocab_chunk_mib="default")
        for limit in (None, 17, 18):
            self.assertEqual(resolve_host_storage(old, auto, 17, limit), (old, None))
        self.assertEqual(resolve_host_storage(old, auto, 17, 19, embedding_bytes=2), (old, None))
        self.assertEqual(resolve_host_storage(old, auto, 17, 19, embedding_bytes=3)[0].cpu_weight_mode,
                         "pinned_staging")
        selected, record = resolve_host_storage(old, auto, 17, 16)
        self.assertEqual(selected.cpu_weight_mode, "pinned_staging")
        self.assertEqual(record["memlock_limit_bytes"], 16)
        self.assertLess(selected.vocab_chunk_bytes, old.vocab_chunk_bytes)
        for source in ("cli", "config"):
            self.assertEqual(resolve_host_storage(old, dict(auto, weight_store=source), 17, 16), (old, None))
            selected, _ = resolve_host_storage(old, dict(auto, vocab_chunk_mib=source), 17, 16)
            self.assertEqual(selected.vocab_chunk_bytes, old.vocab_chunk_bytes)
        self.assertEqual(resolve_host_storage(old, auto, 17, 16, respect_limit=False), (old, None))

    def test_five_controls(self):
        role = "teacher-ordinary"
        for key in ("equal", "tail", "swap", "offset", "winner"):
            with self.subTest(key=key):
                case, x, y = example(key)
                result = compare(case, role, x, y)
                self.assertIs(result["practical"], key != "winner")
                ok = key not in ("offset", "winner")
                self.assertIs(conclusive(case, role, result), ok)
                self.assertIs(result["r7"]["passed"], ok)
                self.assertIs(compare(case, role, x, y, exact=True)["passed"], key == "equal")
                if key == "offset":
                    self.assertEqual(result["r7"]["outside"], 8)

    def test_replay_rejects_invalid_evidence(self):
        case, x, y = example("equal")
        role = "teacher-ordinary"
        result = compare(case, role, x, y)
        for corrupt in (lambda r: r["rows"].clear(), lambda r: r["phases"].pop("decode"),
                        lambda r: r.update(passed="true"), lambda r: r.update(strict=False),
                        lambda r: r["first"].update(element=["red",1]), lambda r: r.pop("r7"),
                        lambda r: r["r7"].update(version="old"), lambda r: r["r7"].update(passed=1),
                        lambda r: r["rows"][0].update(outside=1),
                        lambda r: r["rows"][0].update(kl=True),
                        lambda r: r["phases"]["decode"].update(element_failed_rows=1),
                        lambda r: r["divergences"].update(red=1),
                        lambda r: r["different_prefix"].append(["blue", 2])):
            bad = deepcopy(result)
            corrupt(bad)
            with self.assertRaises(ValueError):
                conclusive(case, role, bad)
        changed = deepcopy(case)
        changed["requests"][0]["prompt_ids"][0] += 1
        with self.assertRaises(ValueError):
            conclusive(changed, role, result)

    def test_thresholds(self):
        from tools.t08_policy import limits
        stats = dict(rows=100, top1_hits=99, top5_hits=490, mean_kl_hf_to_cascade_nats=.001,
                     min_raw_cosine=.995)
        self.assertFalse(limits(stats, 0))
        self.assertTrue(limits(stats, 1))
        for key, value in dict(top1_hits=98, top5_hits=489, mean_kl_hf_to_cascade_nats=math.nextafter(.001, 1.),
                               min_raw_cosine=math.nextafter(.995, 0.)).items():
            self.assertTrue(limits(dict(stats, **{key: value}), 0))
        with self.assertRaises(ValueError):
            limits(dict(stats, rows=0), 0)

    def test_host_and_container(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(legacy_dense_arguments("run", [])[-1], os.path.join("results", "run_report.json"))
            os.environ["CASCADE_RESULT_ROOT"] = "/results"
            self.assertEqual(legacy_dense_arguments("run", [])[-1], os.path.join("/results", "run_report.json"))
            self.assertEqual(legacy_dense_arguments("run", ["--output=foo"]), ["--output=foo"])

    def test_tie_across_cutoff_and_nonfinite(self):
        from layer_streaming.cpu_reference import _select
        for size in (9, 10, 11, 257):
            row = torch.ones(1, size)
            row[0, 0] = 0
            for k in (1, 5, size-1):
                values, ids = _select(row, k)
                self.assertEqual(ids.tolist(), [list(range(1,k+1))])
                self.assertEqual(values.tolist(), [[1.]*k])
            row[0,0] = torch.nan
            with self.assertRaises(ValueError):
                _select(row, 1)

    def test_binary32_threshold_representation(self):
        case, x, y = example("equal")
        x["red"][1][-1] = .05
        stats = compare(case, "teacher-ordinary", x, y)
        self.assertTrue(stats["practical"])
        self.assertEqual(stats["rows"][0]["outside"], 0)
        self.assertFalse(stats["passed"])
        self.assertEqual(stats["r7"]["outside"], 1)

    def test_empty_or_mislabelled_panel(self):
        from tools.t08_policy import VERSION, panel, require_panel
        from tools.t07_scenes import ROLES
        with self.assertRaises(ValueError):
            panel({}, {r:{} for r in ROLES}, {}, full=True)
        with self.assertRaises(ValueError):
            require_panel(dict(pairs={}, passed=True, r7=dict(version=VERSION, roles=[], failed=[], passed=True)), {})

    def test_controls_and_subset(self):
        from tools.t08_score import score_roles
        from tools.t08_policy import require_panel
        from tools.t07_scenes import ROLES
        case, _, y = example("equal")
        case["case_id"] = "repeat"
        rows = {k:dict(d, **{}) for k,d in y.items()}
        for k in rows:
            rows[k][0] = rows[k][1].clone()
        caps = {k:deepcopy(y if k.endswith("-ordinary") else rows) for k in ROLES}
        ref = {k:dict(logits=torch.stack([v[i] for i in range(3)])) for k,v in rows.items()}
        hf = dict(teacher=ref,free=ref)
        def run(c):
            return score_roles(case,hf,c,None,exact=True)
        report = run(caps)
        require_panel(report,case)
        self.assertEqual(len(report["r7"]["comparisons"]),10)
        subset = run({k:v for k,v in caps.items() if k.endswith("-ordinary")})
        self.assertEqual(subset["r7"]["scope"],"subset")
        self.assertEqual(len(subset["r7"]["comparisons"]),2)
        for k in ("serial2", "teacher-ordinary", "teacher"):
            candidate = deepcopy(caps)
            candidate[k]["red"][1][-1] += .03125 if k=="serial2" else .125
            bad=run(candidate)
            self.assertFalse(bad["passed"])
            bad["passed"]=bad["r7"]["passed"]=True
            bad["r7"]["failed"]=[]
            with self.assertRaises(ValueError):
                require_panel(bad,case)
