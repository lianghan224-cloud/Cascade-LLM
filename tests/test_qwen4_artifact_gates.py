import unittest
from copy import deepcopy
import torch
from tools.compare_qwen4_artifacts import compare


class OracleArtifactTests(unittest.TestCase):
    def gold(self):
        y=torch.arange(20,dtype=torch.float32).reshape(1,1,20).repeat(1,2,1)
        return {"input_ids":[3],"forced_continuation":[7],"positions":[0,1],"logits":y,
                "chunks":[1,1],"trace":[{"layer.0.router_ids":torch.tensor([[1,2]])} for _ in range(2)]}

    def test_ordered_topk_and_missing_output_fail(self):
        r=self.gold();g=deepcopy(r)
        self.assertTrue(compare(r,g,require_trace=True)["ok"])
        g["logits"][0,0,18]=19.1
        self.assertFalse(compare(r,g)["ok"])
        g=deepcopy(r);g["logits"]=g["logits"][:,:1]
        with self.assertRaises(ValueError):compare(r,g)

    def test_corrupt_route_and_trace_identity_fail(self):
        r=self.gold();g=deepcopy(r);g["trace"][1]["layer.0.router_ids"]=torch.tensor([[2,1]])
        self.assertEqual(compare(r,g,require_trace=True)["first_difference"]["field"],"step.1.layer.0.router_ids")
        g["trace"][0].clear()
        with self.assertRaises(ValueError):compare(r,g,require_trace=True)

    def test_nan_and_wrong_inputs_fail(self):
        r=self.gold();g=deepcopy(r);g["logits"][0,0,0]=float("nan")
        self.assertFalse(compare(r,g)["ok"])
        g["positions"]=[1,0]
        with self.assertRaises(ValueError):compare(r,g)
