"""Comparator must reject shape drift and non-finite values before tolerance checks."""

import unittest

import torch

from tools.compare_reference import compare


class ReferenceComparisonDiagnosticsTest(unittest.TestCase):
    def test_alignment_dtype_and_failure_location(self):
        reference = {"prefill/hidden/0": torch.tensor([[[1., 2.]]], dtype=torch.bfloat16)}
        ok, results = compare(reference, {"prefill/hidden/0": torch.tensor([[[1.2, 2.]]])},
                              0.05, 0.05, 1)
        self.assertFalse(ok)
        item = results["prefill/hidden/0"]
        self.assertEqual(item["failed_elements"], 1)
        self.assertEqual(item["first_failure_index"], [0, 0, 0])
        self.assertEqual(item["reference_dtype"], "torch.bfloat16")
        self.assertEqual(item["candidate_dtype"], "torch.float32")
        ok, results = compare(reference, {"prefill/hidden/0": torch.ones(2, 1)},
                              0.05, 0.05, 1)
        self.assertFalse(ok)
        self.assertEqual(results["prefill/hidden/0"]["reason"], "shape mismatch")

    def test_non_finite_rejected(self):
        reference = {"prefill/hidden/0": torch.tensor([1.])}
        ok, results = compare(reference, {"prefill/hidden/0": torch.tensor([float("nan")])},
                              0.05, 0.05, 1)
        self.assertFalse(ok)
        self.assertFalse(results["prefill/hidden/0"]["finite"])

    def test_integer_ids_never_use_float_tolerance(self):
        ok, results = compare({"expert_ids": torch.tensor([[1, 2]])},
                              {"expert_ids": torch.tensor([[1, 3]])},
                              10, 10, 1)
        self.assertFalse(ok)
        self.assertEqual(results["expert_ids"]["failed_elements"], 1)


if __name__ == "__main__":
    unittest.main()
