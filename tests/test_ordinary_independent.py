"""Synthetic trajectory counterexamples. These tests never issue a device qualification."""
import copy
import io
import unittest

import torch

from tests.test_practical_score import fixture
from tools.d2_coverage import evaluate
from tools.practical_score import score_case
from tools.release_d2_evidence import check_ordinary_projection, validate_runs


def controls(case, caps, *, practical=True):
    policy = dict(schema="cascade.d2.capacity.v1", mode="fixed_chunks", prefill_peak=1,
                  decode_peak=1, case_sha256="a"*64, entry_sha256="b"*64)
    data = dict(s1=caps["serial"], s2=caps["serial2"])
    for role in ("teacher","free"):
        data[role] = dict(caps[role], ordinary_control=caps[role+"-ordinary"])
    return evaluate(case, data, policy, "a"*64, "b"*64, practical=practical)


def replace_prediction(cap, index, value, *, free):
    offset = 2 if cap["projection"] == "diagnostic_all" else 0
    cap["raw"]["r"][offset+index,10] = value
    cap["calls"][index+1]["selected"] = [10]
    cap["terminal"]["r"]["tokens"][index] = 10
    if free:
        cap["calls"][index+2]["ids"] = [[10]]


def long_fixed_case():
    case, hf, caps = fixture()
    n = 100
    case["limits"].update(max_context_tokens=104, page_count=26)
    case["requests"][0]["forced_ids"] = [2]*n
    for mode in ("teacher", "free"):
        seq = [1,2,3]+([2]*n if mode=="teacher" else [11]*n)
        mat = torch.arange(12,dtype=torch.float32).repeat(n+3,1)
        mat[-1,10] = 10.999
        hf[mode]["r"].update(inputs=seq, positions=list(range(n+3)), logits=mat, tokens=[11]*(n+1))
        for kind in (mode, mode+"-ordinary"):
            cap = caps[kind]
            cap["terminal"]["r"]["tokens"] = [11]*(n+1)
            cap["raw"]["r"] = mat[2 if kind.endswith("-ordinary") else 0:].clone()
            base = cap["calls"][2]
            cap["calls"] = cap["calls"][:2]
            for i in range(n):
                t = i+2
                cap["calls"].append(dict(base,tick=t,active=[["r",1,1,t]],gens=[[1,t]],
                                         positions=[[i+3]],ids=[[seq[i+3]]],remaining=[1] if i+1<n else []))
    for role in ("serial","serial2"):
        caps[role] = copy.deepcopy(caps["teacher"])
    return case, hf, caps


class IndependentOrdinary(unittest.TestCase):
    def test_one_near_tie_in_100_does_not_invalidate_fixed_or_coverage(self):
        case, hf, caps = long_fixed_case()
        replace_prediction(caps["teacher-ordinary"],100,11.001,free=False)
        report = score_case(case,hf,caps,12,io.StringIO())
        self.assertTrue(report["practical"])
        self.assertFalse(report["strict"])
        self.assertEqual(report["by_role"]["teacher-ordinary"]["decode"]["top1_hits"],99)
        self.assertEqual(report["by_role"]["teacher"]["decode"]["top1_hits"],100)
        self.assertTrue(controls(case,caps)["passed"])
        self.assertFalse(controls(case,caps,practical=False)["passed"])
        with self.assertRaisesRegex(ValueError,"ordinary execution"):
            check_ordinary_projection(caps["teacher"],caps["teacher-ordinary"])

    def test_fixed_uses_forced_inputs_even_when_predictions_change(self):
        case, _, caps = fixture()
        ordinary = caps["teacher-ordinary"]
        replace_prediction(ordinary,0,11.001,free=False)
        self.assertTrue(controls(case,caps)["passed"])
        ordinary["calls"][2]["ids"] = [[10]]  # Valid emission, wrong forced input.
        self.assertFalse(controls(case,caps)["passed"])

    def test_free_uses_each_arms_previous_emission_even_after_rejoining(self):
        case, _, caps = fixture()
        replace_prediction(caps["free-ordinary"],0,11.001,free=True)
        # The two paths consume 10 and 11, then both select 11. Their histories differ.
        self.assertTrue(controls(case,caps)["passed"])
        self.assertEqual(check_ordinary_projection(caps["free"],caps["free-ordinary"],
                                                   practical=True,case=case,arm="free"),3)
        for role, tick, wrong in (("free-ordinary",2,11),("free",2,10),("free-ordinary",3,10)):
            with self.subTest(role=role,tick=tick):
                alt = copy.deepcopy(caps)
                alt[role]["calls"][tick]["ids"] = [[wrong]]
                self.assertFalse(controls(case,alt)["passed"])

    def test_forged_prediction_terminal_or_late_nonfinite_after_fork(self):
        case, _, caps = fixture()
        replace_prediction(caps["free-ordinary"],0,11.001,free=True)
        for mutation in ("logits","delivery","selected","nonfinite","position","projection","status"):
            with self.subTest(mutation=mutation):
                alt = copy.deepcopy(caps)
                cap = alt["free-ordinary"]
                if mutation=="logits":
                    cap["raw"]["r"][-1,10] = 12.
                elif mutation=="delivery":
                    cap["terminal"]["r"]["tokens"][-1] = 10
                elif mutation=="selected":
                    cap["calls"][-1]["selected"] = [10]
                elif mutation=="nonfinite":
                    cap["raw"]["r"][-1,3] = float("nan")
                elif mutation=="position":
                    cap["calls"][-1]["positions"] = [[3]]
                elif mutation=="projection":
                    cap["calls"][-1]["output_indices"] = []
                else:
                    cap["terminal"]["r"]["status"] = "cancelled"
                self.assertFalse(controls(case,alt)["passed"])

    def test_schedule_identity_and_lifetime(self):
        case, _, caps = fixture()
        for mutation in ("generation","version","owner","remaining","ready","phase"):
            with self.subTest(mutation=mutation):
                alt = copy.deepcopy(caps)
                calls = alt["teacher-ordinary"]["calls"]
                if mutation=="generation":
                    # Valid internally, but this is not the same paired schedule.
                    for call in calls:
                        call["active"][0][2] = call["gens"][0][0] = 2
                elif mutation=="version":
                    calls[2]["active"][0][3] = calls[2]["gens"][0][1] = 1
                elif mutation=="owner":
                    calls[2]["active"][0][1] = calls[2]["request_ids"][0] = 2
                elif mutation=="remaining":
                    calls[2]["remaining"] = []
                elif mutation=="ready":
                    calls[2]["decode_ready"] = []
                else:
                    calls[2]["phase"] = "prefill"
                self.assertFalse(controls(case,alt)["passed"])

    def test_cancelled_before_first_emission_has_no_projection(self):
        case, _, caps = fixture()
        case["requests"][0]["cancel_tick"] = 1
        case["assertions"] = {}
        for role, rows in (("teacher",2),("teacher-ordinary",0)):
            cap = caps[role]
            cap["calls"] = cap["calls"][:1]
            cap["raw"]["r"] = cap["raw"]["r"][:rows]
            cap["terminal"]["r"] = dict(status="cancelled",tokens=[])
        self.assertEqual(check_ordinary_projection(caps["teacher"],caps["teacher-ordinary"],
                                                   practical=True,case=case),0)
        case["requests"][0]["cancel_tick"] = 2
        with self.assertRaisesRegex(ValueError,"cancellation"):
            validate_runs(case,caps["teacher-ordinary"],"teacher",practical=True,ordinary=True)
