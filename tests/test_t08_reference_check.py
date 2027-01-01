import math
import random
import unittest
from tools.t08_reference_check import causal_lengths, check_reference


class TestDiagnosticReference(unittest.TestCase):
    def test_splits_and_causal_boundaries(self):
        rng = random.Random(9007)
        for width in [7, 15, 16, 17, 127, 128, 129, *range(510, 527)]:
            n = rng.randint(1, 4)
            lengths = causal_lengths(width-n, n)
            xs = [[rng.uniform(-3, 4) for _ in range(width)] for i in lengths]
            ys = []
            for x, limit in zip(xs, lengths):
                den = sum(math.exp(v) for v in x[:limit])
                ys.append([math.exp(v)/den if j < limit else 0. for j, v in enumerate(x)])
            for log in (True, False):
                ref = [[math.log(x) if x else -math.inf for x in y] for y in ys] if log else ys
                with self.subTest(width=width, log=log):
                    result = check_reference(xs, ref, lengths, logarithmic=log, tolerance=1e-12)
                    self.assertFalse(result["quarantined"])
                    ref[-1][0], ref[-1][1] = ref[-1][1], ref[-1][0]
                    row = check_reference(xs, ref, lengths, logarithmic=log, tolerance=1e-12)["rows"][-1]
                    self.assertEqual(row["reasons"], ["formula"])

    def test_conflicts_require_independent_adjudication(self):
        for y, reason in (([.2, .2, 0], "mass"), ([.5, .5, .1], "mask"),
                          ([math.nan, 1, 0], "invalid_probability"), ([1, 0, 0], "formula")):
            result = check_reference([[0, 0, 9]], [y], [2], logarithmic=False, tolerance=1e-12)
            self.assertTrue(result["quarantined"])
            self.assertIn(reason, result["rows"][0]["reasons"])
        for n in (False, -1, 0, 3):
            with self.assertRaises(ValueError):
                check_reference([[0, 1]], [[1, 0]], [n], logarithmic=False, tolerance=0)


    def test_log_ratio_preserved_across_underflow(self):
        for gap in (40., 720., 744., 750., 1024., 2048.):
            for delta in (0., .01, -1., gap):
                with self.subTest(gap=gap, delta=delta):
                    result = check_reference([[0., -gap, gap]], [[0., delta-gap, -math.inf]],
                                             [2], logarithmic=True, tolerance=1e-12)
                    self.assertEqual(result["quarantined"], bool(delta))
                    if delta:
                        self.assertIn("formula", result["rows"][0]["reasons"])

    def test_unrepresentable_relative_error_is_quarantined(self):
        result = check_reference([[1e308, -1e308]], [[0., -1e308]], [2],
                                 logarithmic=True, tolerance=1e-12)
        self.assertTrue(result["quarantined"])
        self.assertIsNone(result["rows"][0]["max_relative"])
