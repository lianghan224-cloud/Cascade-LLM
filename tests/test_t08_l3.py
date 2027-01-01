import math
import unittest
from copy import deepcopy

from tools import t08_l3 as l3
from tools import t08_l3_score as score


def fixture():
    return dict(schema="cascade.t08.l3.panel.v1", split="public", page_size=4, prefill_chunk_tokens=5,
                max_new_tokens=3, top_k=2, temperature=0.8, seeds=[22, 9, 91],
                items=[dict(id="x", kind="instruction", turns=["print six"], target="6"),
                       dict(id="y", kind="dialog", turns=["What?", "A cat", "Repeat."], target="A cat")])


class Quality(unittest.TestCase):
    def test_causal_cross_block_and_overlap(self):
        # Prompt [0,2], labels [1,0,3,2], right padding [-1,-1].
        ids = [0, 2, 1, 0, 3, 2, -1, -1]
        for windows in [[(0, 8)], [(0, 2), (2, 4), (4, 6)], [(0, 3), (1, 4), (3, 8)]]:
            rows = list(score.targets(ids, 2, 6, windows, 4))
            self.assertEqual([(p,t) for _,_,p,t in rows], [(1,1), (2,0), (3,3), (4,2)])
            self.assertTrue(all(windows[i][0]+j == p for i,j,p,_ in rows))

    def test_empty_bad_or_truncated_labels(self):
        for seq, valid, windows in [
                ([0,1], 2, [(0,2)]), ([1,0,2,3], 4, [(0,1), (2,4)]),
                ([1,2,3,4], 4, [(0,2)]), ([1,0,3,1], 4, [(0,2), (0,4)]),
                ([1,1,True], 3, [(0,3)]), ([0,0,-1], 3, [(0,3)])]:
            with self.assertRaises(ValueError):
                list(score.targets(seq, 2, valid, windows, 5))
        with self.assertRaises(ValueError):
            score.summary([])

    def test_hand_bias_and_token_weighting(self):
        a = score.teacher([1], [0], [(0, 0, [math.log(3), 0])], 2)
        self.assertAlmostEqual(a["ppl"], 4/3)
        self.assertAlmostEqual(a["sum_nll"], math.log(4/3))
        b = score.teacher([1], [0], [(0, 0, [0, math.log(3)])], 2)
        self.assertAlmostEqual(score.paired(a,b)["mean_nll"], math.log(3))
        c = score.summary(a["nll"] + b["nll"]*3)
        self.assertAlmostEqual(c["ppl"], ((4/3)*4**3)**0.25)
        self.assertNotAlmostEqual(c["ppl"], (a["ppl"]+b["ppl"])/2)
        with self.assertRaises(ValueError):
            score.paired(c,b)
        self.assertTrue(score.summary([1000.])["overflow"])

    def test_shift_gap_duplicate_or_nonfinite(self):
        valid = [(1,0,[1.,0.]), (2,1,[0.,1.])]
        for rows in [valid[:1], valid+valid, valid[::-1], [(1,1,[1.,0.]), valid[1]],
                     [valid[0], (3,1,[0.,1.])], [valid[0],(2,1,[math.nan,1.])],
                     [valid[0],(2,1,[math.inf,1.])], [valid[0],(2,1,[1.])]]:
            with self.assertRaises(ValueError):
                score.teacher([1,0], [0,1], rows, 2)

    def test_stopping_and_repeated_span(self):
        self.assertTrue(score.delivered([1], [1], 5, 3)["empty_eos"])
        self.assertEqual(score.delivered([0,1], [1,2], 2, 3)["reason"], "eos")
        self.assertEqual(score.delivered([0,0,0], [1], 3, 3)["repeated_bigrams"], 1)
        for values in [[], [0], [0,1,0], [1,1], [2,3], [True], [0,0,0,0]]:
            with self.assertRaises(ValueError):
                score.delivered(values, [1], 3, 3)

    def test_sampling_is_distributional(self):
        obs = score.sample_comparison([4,8,4], [8,4,4], [17,19,23])
        self.assertEqual(obs["empirical_total_variation"], 0)
        self.assertLess(obs["hf"]["4"]["low"], 2/3)
        self.assertGreater(obs["hf"]["4"]["high"], 2/3)
        self.assertEqual(score.sample_comparison([1,1], [2,2], [17,19])["empirical_total_variation"], 1)
        for seeds in [[1], [1,1]]:
            with self.assertRaises(ValueError):
                score.distribution([0,1], seeds)

    def test_panel_alias_and_invalid_settings(self):
        for kwargs in [dict(top_k=True), dict(temperature=float("inf")), dict(seeds=[]), dict(seeds=[2,2]),
                       dict(items=[fixture()["items"][0]]*2), dict(schema="old"), dict(limit=5),
                       dict(items=[dict(fixture()["items"][0],turns=["a","b"])])]:
            with self.assertRaises(ValueError):
                l3.panel(dict(fixture(), **kwargs))

    def test_registration_checks_cpu_backend_contract(self):
        from layer_streaming.attention.paged.reference import LegacyGatherSDPAReferenceBackend
        pages = LegacyGatherSDPAReferenceBackend().capability().page_sizes
        for page in pages:
            l3.check_capabilities(l3.panel(dict(fixture(), page_size=page)), dict(vocab_size=2))
        for page, width in [(max(pages)+1, 2), (min(pages), 3)]:
            with self.assertRaises(ValueError):
                config = l3.panel(dict(fixture(), page_size=page, top_k=width))
                l3.check_capabilities(config, dict(vocab_size=2))

    def test_no_labels_in_free_and_actual_long_short_order(self):
        reg = dict(panel=l3.panel(fixture()), rows=[dict(prompt=[0,1], labels=[2,3], limit=4),
                  dict(prompt=[1,0,1,2], labels=[2,0,3], limit=4)], layers=3, eos=[3])
        alt = deepcopy(reg)
        alt["rows"][0]["labels"] = [1,0,3]
        for key, requests in l3.protocols(reg).items():
            other = l3.protocols(alt)[key]
            if key == "teacher":
                self.assertNotEqual(requests, other)
                self.assertEqual(requests[0]["max_new_tokens"], 2)
            else:
                self.assertEqual(requests, other)
                self.assertTrue(all("forced_ids" not in r and r["eos_token_ids"] == [3] for r in requests))
            spec = l3.specification(reg, requests, "ckpt", "root")
            self.assertEqual(spec["device"], "cpu")
            self.assertGreaterEqual(spec["page_count"]*spec["page_size"],
                                    sum(len(r["prompt"])+r["max_new_tokens"] for r in requests))
        cases = l3.protocols(reg)
        self.assertEqual(cases["free"], cases["reverse"][::-1])

    def test_exact_and_termination_are_distinct(self):
        class Codec:
            @staticmethod
            def decode(ids, **kwargs):
                return "".join(map(str, ids))
        reg = dict(eos=[2], vocab=4, rows=[dict(expected="01")])
        for tokens, exact, stopped in [([0,1], True, False), ([0,1,2], True, True), ([2], False, False)]:
            row = l3._free(dict(tokens=tokens), dict(id=1, max_new_tokens=max(2,len(tokens))), reg, Codec())
            self.assertEqual((row["exact"], row["matched_before_stop"]), (exact,stopped))


    def test_external_capture_pins_survive_reindex_attack(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            root, pins = Path(d), {}
            for role in ("candidate", "hf"):
                path = root/role
                path.mkdir()
                (path/"raw").write_bytes(b"original")
                obj = dict(registration="original", role=role, files=l3.index(path))
                l3.save(path/"index.json", obj)
                pins[role] = l3.digest(obj)
            l3.bind(root, "original", pins)
            with self.assertRaises(ValueError):
                l3.bind(root, "original", dict(pins,hf=None))
            with self.assertRaises(ValueError):
                l3.bind(root, "other", pins)
            for role in pins:
                path = root/role
                (path/"raw").write_bytes(b"rewritten")
                obj = dict(registration="original", role=role, files=l3.index(path))
                (path/"index.json").unlink()
                l3.save(path/"index.json", obj)
                with self.assertRaises(ValueError):
                    l3.bind(root, "original", pins)
                pins[role] = l3.digest(obj)
