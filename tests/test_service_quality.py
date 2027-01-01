"""Independent counterexamples for the 531f277 practical review. CPU only."""
import copy
import io
import json
import unittest

import torch
from tests.test_ordinary_independent import long_fixed_case

from tests.test_practical_score import fixture
from tools.practical_bench import validate_metrics
from tools.practical_campaign import score_status
from tools.practical_quality import quality
from tools.practical_score import score_case


def result(case, hf, caps):
    stream = io.StringIO()
    data = score_case(case, hf, caps, 12, stream)
    data.update(scope="PRACTICAL_NUMERICAL_ONLY", coverage=dict(passed=True))
    return data, [json.loads(line) for line in stream.getvalue().splitlines()]


def fork(cap, pos, token=1, logit=50):
    cap["raw"]["r"][1 if cap["projection"]=="ordinary_selected" else 3, token] = logit
    cap["calls"][pos]["selected"] = [token]
    cap["calls"][pos+1]["ids"] = [[token]]
    cap["terminal"]["r"]["tokens"][1] = token


class ServiceQuality(unittest.TestCase):
    def test_high_confidence_fork_does_not_pass_service_by_fixed_score(self):
        case, hf, caps = fixture()
        for role in ("free", "free-ordinary"):
            fork(caps[role], 2)
        report, _ = result(case, hf, caps)
        self.assertTrue(report["fixed_trajectory_pass"])
        self.assertFalse(report["strict"])
        self.assertEqual(report["service_quality"]["status"], "INVESTIGATE")
        self.assertEqual(score_status(report), 1)
        track = report["natural_by_role"]["free-ordinary"]["r"]
        self.assertEqual(track["first_divergent_generated_index"], 1)
        self.assertEqual(track["stop"], "finished")
        self.assertEqual(track["hf_stop"], "max_new_tokens_eos_disabled")
        self.assertEqual(track["deliveries"][-1]["hf_top2_gap"], 1.)
        self.assertAlmostEqual(track["deliveries"][-1]["kl"], 38.53992477698)
        with self.assertRaisesRegex(ValueError, "INVESTIGATE"):
            validate_metrics(report)
        report["service_quality"].update(status="PASS", eligible=True)
        with self.assertRaisesRegex(ValueError, "INVESTIGATE"):
            validate_metrics(report)

    def test_independent_same_history_denominators(self):
        for role in ("free", "free-ordinary"):
            case, hf, caps = fixture()
            fork(caps[role], 2)
            report, rows = result(case, hf, caps)
            self.assertTrue(report["fixed_trajectory_pass"])
            for side in ("free", "free-ordinary"):
                self.assertEqual([r["position"] for r in rows if r["role"] == side and r["phase"] == "decode"],
                                 [3] if role == side else [3,4])
            self.assertEqual(report["cross_projection_differences"]["free"]["r"], [1])
            self.assertEqual(report["service_quality"]["eligible"], role == "free")

    def test_small_ambiguous_split_separate_review_never_added_to_fixed(self):
        case, hf, caps = fixture()
        hf["free"]["r"]["logits"][3, 10] = 10.999
        fork(caps["free-ordinary"], 2, 10, 11.001)
        report, _ = result(case, hf, caps)
        self.assertTrue(report["fixed_trajectory_pass"])
        self.assertFalse(report["practical"])
        self.assertEqual(report["service_quality"]["status"], "REVIEW")
        paths = report["natural_by_role"]["free-ordinary"]
        bad = copy.deepcopy(paths)
        bad["r"]["deliveries"].pop()
        with self.assertRaisesRegex(ValueError, "evidence"):
            quality(bad, ["r"])

    def test_near_tie_at_threshold_can_qualify_but_serious_fork_never_diluted(self):
        case, hf, caps = fixture()
        hf["free"]["r"]["logits"][3,10] = 10.999
        fork(caps["free-ordinary"], 2, 10, 11.001)
        r, _ = result(case, hf, caps)
        path = r["natural_by_role"]["free-ordinary"]["r"]
        path.update(hf_tokens=[11]*2, candidate_tokens=[11,10])
        paths = {"r":path}
        for i in range(99):
            ok = copy.deepcopy(path)
            ok.update(first_divergent_generated_index=None, candidate_tokens=[11,11])
            ok["deliveries"][-1].update(candidate=11, kl=0., cosine=1.,
                                        hf_candidate_logit=11., hf_candidate_gap=0.)
            paths[str(i)] = ok
        self.assertTrue(quality(paths, paths)["eligible"])
        path["deliveries"][-1]["kl"] = .02
        verdict = quality(paths, paths)
        self.assertTrue(verdict["phases"]["decode"]["practical_pass"])
        self.assertEqual(verdict["status"], "INVESTIGATE")

    def test_tied_runners_have_same_risk_without_relaxing_top1(self):
        for token in (1, 2):
            case, hf, caps = long_fixed_case()
            target = torch.tensor([1.]*3+[0.]*9, dtype=torch.float32)
            hf["free"]["r"]["logits"][-1] = target
            hf["free"]["r"]["tokens"][-1] = 0
            for role, choice in (("free",0),("free-ordinary",token)):
                cap = caps[role]
                cap["raw"]["r"][-1] = target
                if choice:
                    cap["raw"]["r"][-1,choice] += 1/128
                cap["calls"][-1]["selected"] = [choice]
                cap["terminal"]["r"]["tokens"][-1] = choice
            report, _ = result(case,hf,caps)
            validate_metrics(report)
            self.assertEqual(report["service_quality"]["phases"]["decode"]["top1_hits"], 99)
            row = report["natural_by_role"]["free-ordinary"]["r"]["deliveries"][-1]
            self.assertEqual((row["hf_top2_gap"],row["hf_candidate_gap"]),(0.,0.))
            row["hf_candidate_logit"] = -20.
            with self.assertRaisesRegex(ValueError,"logit gaps"):
                validate_metrics(report)

    def test_missing_or_changed_evidence_is_not_eligibility(self):
        good, _ = result(*fixture())
        self.assertEqual(score_status(good), 0)
        validate_metrics(good)
        for key in ("service_quality", "natural_by_role", "fixed_trajectory_pass"):
            bad = copy.deepcopy(good)
            del bad[key]
            with self.assertRaises(ValueError):
                validate_metrics(bad)
        for field, value in (("hf_top2_gap",float("nan")), ("position", 0), ("candidate", 6)):
            bad = copy.deepcopy(good)
            bad["natural_by_role"]["free-ordinary"]["r"]["deliveries"][-1][field] = value
            with self.assertRaises(ValueError):
                validate_metrics(bad)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            score_status(dict(scope="INCOMPLETE"))
