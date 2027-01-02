"""Practical numerical policy and compact-output evidence. CPU fixtures only."""
import copy
import io
import json
import unittest

import torch

from tools.practical_score import aggregate, check_coverage, check_sources, measure, score_case
from tools.release_d2_evidence import check_ordinary_projection
from tools.release_d2_evidence import score as legacy_score


def fixture():
    request = dict(id="r", prompt_ids=[1, 2, 3], forced_ids=[2, 4])
    limits = dict(max_active=1, max_batch_requests=1, max_batch_tokens=2, prefill_chunk_tokens=2,
                  max_context_tokens=8, page_count=2, page_size=4)
    case = dict(schema="cascade.d2.case.v1", case_id="tiny", panel="boundary", limits=limits,
                requests=[request], assertions=dict(require_q1_suffix=True, require_cross_page=True))
    mat = torch.arange(12, dtype=torch.float32).repeat(5, 1)
    ref = dict(producer="transformers.independent.cache")
    caps = {}
    for role in ("teacher", "free"):
        seq = request["prompt_ids"] + ([11, 11] if role == "free" else request["forced_ids"])
        stop = "max_new_tokens_eos_disabled" if role == "free" else "fixed_trajectory"
        ref[role] = {"r":dict(logits=mat.clone(), positions=list(range(5)), inputs=seq, tokens=[11]*3, stop=stop)}
        calls = []
        for tick, pos in enumerate(([0,1], [2], [3], [4])):
            calls.append(dict(tick=tick, phase="prefill" if tick < 2 else "decode", owners=["r"],
                              active=[["r",1,1,tick]], request_ids=[1], gens=[[1,tick]], positions=[pos],
                              ids=[[seq[i] for i in pos]], selected=[11 if tick else None],
                              decode_ready=["r"] if tick >= 2 else [], remaining=[1] if tick < 3 else []))
        cap = dict(raw={"r":mat.clone()}, terminal={"r":dict(tokens=[11]*3,status="finished")},
                   calls=calls, projection="diagnostic_all")
        caps[role] = cap
        control = copy.deepcopy(cap)
        control.update(projection="ordinary_selected", raw={"r":mat[2:].clone()})
        caps[role+"-ordinary"] = control
    for role in ("serial", "serial2"):
        caps[role] = copy.deepcopy(caps["teacher"])
    return case, ref, caps


class PracticalScore(unittest.TestCase):
    def test_coverage_binds_case_partition_peak_and_entry(self):
        case, _, caps = fixture()
        policy = dict(schema="cascade.d2.capacity.v1", mode="fixed_chunks", prefill_peak=1,
                      decode_peak=1, case_sha256="a"*64, entry_sha256="b"*64)
        report = check_coverage(case, caps, policy, "a"*64, "b"*64)
        self.assertTrue(report["passed"])
        for key, value in (("case_sha256","c"*64),("entry_sha256","d"*64),("decode_peak",2)):
            with self.assertRaisesRegex(ValueError,"coverage"):
                check_coverage(case,caps,dict(policy, **{key:value}),"a"*64,"b"*64)
        case["limits"]["prefill_chunk_tokens"] = 3
        with self.assertRaisesRegex(ValueError,"partition"):
            check_coverage(case,caps,policy,"a"*64,"b"*64)

    def test_dirty_or_truncated_source_witness_rejected(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        checkout = dict(head="A",tree="B",dirty=True)
        obs = dict(commit_tree=["A","B"], source=dict(sources={}), runtime_sources={})
        with self.assertRaisesRegex(ValueError,"dirty"):
            check_sources(obs,root,checkout,obs["source"])
        checkout["dirty"] = False
        with self.assertRaisesRegex(ValueError,"missing loaded"):
            check_sources(obs,root,checkout,obs["source"])

    def test_ties_and_kl_direction_match_frozen_metrics(self):
        hf = torch.tensor([0, 0, -3, 2, 2, 3, 3, 4, 1, 1, 3, 3], dtype=torch.float32)
        x = hf.clone()
        x[0] = 4.5
        row = measure(x, hf)
        self.assertNotAlmostEqual(row["kl"], measure(hf, x)["kl"])
        self.assertEqual(row["top5_hits"], 4)
        checked = aggregate([row])
        legacy = legacy_score([(x,hf)])
        for key, value in legacy.items():
            if key in checked:
                self.assertAlmostEqual(checked[key], value)

    def test_inclusive_practical_limits_and_phase_denominator(self):
        x = torch.arange(12, dtype=torch.float32)
        pair = measure(x, x)
        near = dict(pair, kl=.001, cosine=.995)
        off = dict(near, candidate=0, top5_hits=4)
        # 99/100 Top-1, 490/500 Top-5. Nine-row decode cannot hide one miss.
        rows = [off]+[dict(near, top5_hits=4)]*9+[near]*90
        self.assertTrue(aggregate(rows)["practical_pass"])
        self.assertFalse(aggregate(rows[:9])["practical_pass"])
        for k,v in (("kl",.00101), ("cosine",.99499), ("top5_hits",4)):
            self.assertFalse(aggregate([dict(near, **{k:v})])["practical_pass"])

    def test_compact_projection_disjoint_phases_and_strict_diagnostics(self):
        case, hf, caps = fixture()
        # The compact head can differ in rounding without changing greedy delivery.
        caps["teacher-ordinary"]["raw"]["r"][0,0] = .06
        out = io.StringIO()
        report = score_case(case,hf,caps,12,out)
        self.assertTrue(report["practical"])
        self.assertFalse(report["strict"])
        numbers = report["by_role"]
        self.assertEqual(numbers["teacher"]["prefill"]["rows"],3)
        self.assertEqual(numbers["teacher-ordinary"]["prefill"]["rows"],1)
        self.assertEqual(numbers["teacher-ordinary"]["decode"]["rows"],2)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["position"] for r in lines if r["role"]=="teacher-ordinary"],[2,3,4])
        caps["teacher-ordinary"]["raw"]["r"][-1,0] = -100.
        report = score_case(case,hf,caps,12,io.StringIO())
        self.assertFalse(report["practical"])
        self.assertTrue(report["phases"]["decode"]["practical_pass"])
        self.assertFalse(report["by_role"]["teacher-ordinary"]["decode"]["practical_pass"])

    def test_bitwise_serial_and_nonfinite_rejection(self):
        case,hf,caps = fixture()
        caps["serial2"]["raw"]["r"][0,0] = -0.
        report = score_case(case,hf,caps,12,io.StringIO())
        self.assertFalse(report["practical"])
        self.assertFalse(report["serial_independent_bitwise"]["r"])
        caps["free-ordinary"]["raw"]["r"][1,0] = float("nan")
        with self.assertRaisesRegex(ValueError,"ordinary"):
            score_case(case,hf,caps,12,io.StringIO())

    def test_free_stops_scoring_after_generated_divergence(self):
        case,hf,caps = fixture()
        for role,j in (("free",2), ("free-ordinary",0)):
            d = caps[role]
            d["raw"]["r"][j,1] = 50
            d["calls"][1]["selected"] = [1]
            d["calls"][2]["ids"] = [[1]]
            d["terminal"]["r"]["tokens"][0] = 1
        out = io.StringIO()
        report = score_case(case,hf,caps,12,out)
        self.assertEqual(report["natural_greedy"]["r"]["first_divergent_generated_index"],0)
        self.assertEqual(report["natural_greedy"]["r"]["same_prefix_rows"],3)
        self.assertNotIn("decode",report["by_role"]["free"])
        self.assertFalse(report["strict"])

    def test_owner_lifetime_and_prefix_must_match(self):
        case,hf,caps = fixture()
        caps["teacher"]["calls"][2]["ids"][0][0] += 1
        with self.assertRaisesRegex(ValueError,"prefix"):
            score_case(case,hf,caps,12,io.StringIO())
        case,hf,caps = fixture()
        hf["free"]["r"]["positions"][1] += 1
        with self.assertRaisesRegex(ValueError,"positions"):
            score_case(case,hf,caps,12,io.StringIO())

    def test_intermediate_selection_or_extra_projection_rejected(self):
        case, _, caps = fixture()
        full, ordinary = caps["teacher"],caps["teacher-ordinary"]
        for cap in (full,ordinary):
            cap["calls"][0]["selected"] = [11]
        with self.assertRaisesRegex(ValueError,"unused"):
            check_ordinary_projection(full,ordinary,practical=True,case=case)
        for cap in (full,ordinary):
            cap["calls"][0]["selected"] = [None]
        ordinary["raw"]["r"] = full["raw"]["r"].clone()
        with self.assertRaisesRegex(ValueError,"extra ordinary"):
            check_ordinary_projection(full,ordinary,practical=True,case=case)

    def test_c8_includes_all_intermediate_endpoints(self):
        case,hf,caps = fixture()
        for cap in caps.values():
            cap["calls"][0]["selected"] = [11]
        for arm in ("teacher","free"):
            caps[arm+"-ordinary"]["raw"]["r"] = caps[arm]["raw"]["r"][1:].clone()
        out = io.StringIO()
        report = score_case(case,hf,caps,12,out,c8=True)
        self.assertTrue(report["practical"])
        numbers = report["by_role"]["teacher-ordinary"]
        self.assertEqual(numbers["prefill"]["rows"],1)
        self.assertEqual(numbers["decode"]["rows"],2)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["position"] for r in lines if r["role"]=="teacher-ordinary"],[2,3,4])
        # The obsolete chunk endpoint still needs to match the full head.
        caps["teacher-ordinary"]["raw"]["r"][0,0] = .06
        with self.assertRaisesRegex(ValueError, "widened"):
            score_case(case,hf,caps,12,io.StringIO(),c8=True)

    def test_c8_only_allows_changed_sdpa_profile(self):
        from tools.practical_score import check_entry_pair, c8_root
        from pathlib import Path
        from unittest.mock import patch
        reference = dict(profile="native_practical_sdpa", limits={"page_size":16},
                         checkpoint="same", native={"sm":"sm86"})
        candidate = dict(reference, profile="native_gather_sdpa")
        check_entry_pair(candidate,reference)
        for change in (dict(limits={"page_size":32}),dict(checkpoint="other"),
                       dict(native={"sm":"sm89"}),dict(profile="native_practical_sdpa")):
            with self.assertRaisesRegex(ValueError,"profile"):
                check_entry_pair(dict(candidate,**change),reference)
        with patch("tools.practical_score.subprocess.check_output",side_effect=[str(Path.cwd()),"0"*40]):
            with self.assertRaisesRegex(ValueError, "clean frozen"):
                c8_root(Path.cwd())
