import unittest
from copy import deepcopy
import torch
from tools.compare_qwen4_artifacts import compare


class OracleArtifactTests(unittest.TestCase):
    def gold(self):
        y=torch.arange(20,dtype=torch.float32).reshape(1,1,20).repeat(1,2,1)
        return {"trace_scope":"routes","trace_layer_types":["linear_attention"],
                "identity":{"config.json":"1"*64,"model.safetensors":"2"*64},"input_ids":[3],"forced_continuation":[7],"positions":[0,1],"logits":y,
                "chunks":[1,1],"trace":[{"layer.0.router_ids":torch.tensor([[1,2]]),"layer.0.router_weights":torch.tensor([[.6,.4]])} for _ in range(2)]}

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

    def test_identity_prompt_partition_and_joint_omission_fail(self):
        r=self.gold();g=deepcopy(r);g["identity"]["config.json"]="a"*64
        with self.assertRaises(ValueError):compare(r,g)
        g=deepcopy(r);g["input_ids"]=[3,7];g["forced_continuation"]=[]
        with self.assertRaises(ValueError):compare(r,g)
        g=deepcopy(r)
        for v in (r,g):del v["trace"][0]["layer.0.router_weights"]
        with self.assertRaises(ValueError):compare(r,g,require_trace=True)

    def test_complete_full_capture_can_be_projected_to_declared_routes(self):
        r=self.gold();g=deepcopy(r);g["trace_scope"]="full"
        for row in g["trace"]:
            row.update({"layer.0."+k:torch.tensor([1.]) for k in ("attn_out","moe_out","out","recurrent")})
        self.assertTrue(compare(r,g,require_trace=True)["ok"])
        # Only HF Qwen4's documented raw-vs-runtime QSA spelling is equivalent.
        q=self.gold(); other=deepcopy(q)
        q["trace_layer_types"]=["indexed_attention"]; other["trace_layer_types"]=["full_attention"]
        self.assertTrue(compare(q,other,require_trace=True)["ok"])
        other["trace_layer_types"]=["linear_attention"]
        with self.assertRaises(ValueError):compare(q,other,require_trace=True)
        other.pop("trace_layer_types")
        with self.assertRaises(ValueError):compare(q,other,require_trace=True)
        del g["trace"][0]["layer.0.out"]
        with self.assertRaises(ValueError):compare(r,g,require_trace=True)
