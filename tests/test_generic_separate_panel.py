"""Independent numerical governance. CPU captures are not a substitute for Generic CUDA."""
import unittest
import copy
import torch
from tools.release_d2_evidence import score
from tools.generic_d2_panel import _combine,arm_identity
from tools.generic_qkv_holdout_cpu import run

class GenericPanel(unittest.TestCase):
    def test_pool_raw_phase_counts_not_average_of_owners(self):
        x=torch.arange(12).float();bad=x.clone();bad[-2:]=x[-2:].flip(0)
        a=score([(x,x)]*90);b=score([(bad,x)]*10)
        c=_combine([a,b]);self.assertEqual(c["rows"],100);self.assertEqual(c["top1_hits"],90)
        self.assertFalse(c["practical_pass"] or c["strict_pass"])
        self.assertRaises(ValueError,_combine,[])

    def test_reference_substitution_and_changed_prefix_refused(self):
        req={"prompt_ids":[1,2],"forced_ids":[3]}
        c={"arm":"generic","case":{"mode":"forced","prompt":[1,2],"forced":[3],"model":"fixture"},
           "raw_sha256":"x","weights":{},"source":{},"numeric_env":{},"requested":"generic_cuda",
           "requested_prefill":"reference","torch":"test","cuda_build":"test","transformers":"test",
           "sm":"test","executed_sources":{}}
        h={**c,"arm":"hf-cuda","hf_source_sha256":"test","raw_sha256":"y"};r=copy.deepcopy(c)
        cmp=dict(same_input_trajectory=True,reference_gpu_environment_match=True,b1_bitwise=True,
                 generic_raw_sha256="x",hf_raw_sha256="y",decode_source_sha256="code",decode_ptx_buffer_sha256="ptx")
        self.assertEqual(arm_identity(req,c,h,r,cmp)["requested"],"generic_cuda")
        for fields in ((req,{**c,"arm":"native"},h,r,cmp),(req,c,{**h,"arm":"hf-cpu"},r,cmp),
                       (req,c,h,{**r,"synthetic_fixture":True},cmp),
                       ({**req,"forced_ids":[4]},c,h,r,cmp),(req,c,h,r,{**cmp,"b1_bitwise":False})):
            with self.assertRaises(ValueError):arm_identity(*fields)

    def test_heldout_hf_same_qkv_gqa_mha_phases(self):
        for model,kv in (("llama",2),("olmoe",4)):
            x=run(model,kv,19071,17)
            self.assertEqual(x["status"],"CPU_ONLY_NOT_GENERIC_CUDA")
            self.assertTrue(all(v["full_causal_verified"] for v in x["events"]))
            self.assertEqual([p["qkv_geometry"] for p in x["phases"]],[[4,kv,8,17,17],[4,kv,8,1,18]])
            for p in x["phases"]:
                self.assertEqual(set(p["controls"]),{"fp64","fp32","fp32_reverse_kv","fp32_bf16_exp"})
                self.assertEqual(len(p["qkv_sha256"]),64)
