"""Reject mismatched inputs and report sampled-logit limits."""

import unittest

from tools.compare_step_topk import compare


class CompareStepTopkTest(unittest.TestCase):
    def test_requires_same_ids_and_checks_each_step(self):
        cascade = {"checkpoint": "/tmp/model", "input_ids": [1, 2],
                   "generated_token_ids": [3, 5],
                   "diagnostic_step_topk": [
                       {"indices": [3, 4], "values": [2.0, 1.0]},
                       {"indices": [5, 6], "values": [3.0, 1.0]}]}
        reference = {"checkpoint": "/tmp/model", "input_ids": [1, 2],
                     "decode_ids": [3],
                     "diagnostic_step_topk": [
                         {"indices": [3, 4], "values": [2.01, 1.01]},
                         {"indices": [5, 7], "values": [3.0, 1.0]}]}
        report = compare(cascade, reference, 0.05)
        self.assertFalse(report["ok"])
        self.assertEqual(report["scope"], "sampled_topk_logits_only_not_full_vocabulary")
        self.assertTrue(report["steps"][0]["within_atol"])
        self.assertFalse(report["steps"][1]["ordered_topk_equal"])
        self.assertEqual(report["steps"][1]["shared_token_ids"], [5])
        with self.assertRaisesRegex(ValueError, "raw input"):
            compare(cascade, dict(reference, input_ids=[9]), 0.05)
        with self.assertRaisesRegex(ValueError, "decode token"):
            compare(cascade, dict(reference, decode_ids=[9]), 0.05)

    def test_swapped_ranks_compare_values_by_token_id(self):
        cascade = {"checkpoint": "/tmp/model", "input_ids": [1],
                   "generated_token_ids": [3], "diagnostic_step_topk": [
                       {"indices": [3, 4], "values": [2.0, 1.0]}]}
        reference = {"checkpoint": "/tmp/model", "input_ids": [1],
                     "decode_ids": [], "diagnostic_step_topk": [
                         {"indices": [4, 3], "values": [1.0, 2.0]}]}
        report = compare(cascade, reference, 0.05)
        self.assertEqual(report["steps"][0]["max_topk_abs_error"], 0)
        self.assertFalse(report["ok"])


if __name__ == "__main__":
    unittest.main()
