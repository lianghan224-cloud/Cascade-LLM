"""CPU-only negative controls for actual batch qualification evidence; never GPU proof."""
from copy import deepcopy
from pathlib import Path
import unittest

from tools import research_old_model_replay as r


class NativeResearchReplayTests(unittest.TestCase):
    def options(self,*extra,model="llama",mode="--plan-only"):
        return r.parser().parse_args(["--models-root","not-read","--model",model,"--output","not-written",mode,*extra])

    def test_legacy_matrix_unchanged_and_research_profiles_are_explicit(self):
        for model in r.PROFILES:
            self.assertEqual(r.select_profile(self.options(model=model)),r.PROFILES[model])
        for key,(model,route,cap,pages,widths) in r._RESEARCH_CASES.items():
            args=self.options("--research-target-sm","sm89","--research-profile",key,model=model)
            self.assertEqual(r.select_profile(args),(r.PROFILES[model][0],route,cap,pages,widths))
        for args in (self.options("--research-profile","llama-short-b2"),
                     self.options("--research-target-sm","sm89","--research-profile","llama-short-b2",model="qwen3")):
            with self.assertRaises(ValueError): r.select_profile(args)

    def test_research_requires_independent_gpu_flash_reference(self):
        with self.assertRaisesRegex(ValueError,"explicit GPU"):
            r.select_profile(self.options("--research-target-sm","sm89","--reference-attn","sdpa",mode="--reference-only"))
        for args in (self.options("--research-target-sm","sm89",mode="--cuda-execute"),
                     self.options("--research-target-sm","sm89","--reference","ref.pt",mode="--cuda-execute")):
            with self.assertRaisesRegex(ValueError,"matching independent"): r.select_profile(args)

    def test_validate_real_flash_counts_every_step(self):
        ident={"target":"sm89"}
        counts={"aten::_scaled_dot_product_flash_attention":32}
        good={"identity":ident,"hf_class":"LlamaForCausalLM","hf_source_sha256":"1"*64,
              "ops":[[counts,counts],[counts,counts]]}
        r.check_hf_run(good,ident,requests=2,steps=2,layers=32)
        for wrong in ([[],[counts,counts]],[[counts,counts],[{},counts]],
                      [[counts,counts],[counts,dict(counts,math=1)]],[[counts,counts],[counts,dict.fromkeys(counts,31)]]):
            with self.assertRaises(ValueError): r.check_hf_run(dict(good,ops=wrong),ident,requests=2,steps=2,layers=32)
        with self.assertRaises(ValueError): r.check_hf_run(good,{"target":"sm86"},requests=2,steps=2,layers=32)

    def fixture(self):
        prompts=[[1,2],[3,4,5]]
        groups=[("serial",[1,2]),("burst2",[3,4])]
        def call(phase,ids,positions):
            return {"phase":phase,"request_ids":ids,"positions":positions,"lengths":[len(p) for p in positions]}
        pf=[call("prefill",[i], [list(range(len(prompts[(i-1)%2])))]) for i in (1,2,3,4)]
        dec=[call("decode",[1],[[2]]),call("decode",[2],[[3]]),call("decode",[3,4],[[2],[3]])]
        calls=[pf[0],dec[0],pf[1],dec[1],pf[2],pf[3],dec[2]]
        return prompts,groups,calls

    def test_actual_width_and_request_positions_must_be_per_http_group(self):
        prompts,groups,calls=self.fixture()
        self.assertEqual(r.validate_burst_scope(groups,calls,(2,),prompts,2),{"serial":[1],"burst2":[2]})
        split=deepcopy(calls[:-1])
        split.extend(dict(phase="decode",request_ids=[i],positions=[[n]],lengths=[1]) for i,n in ((3,2),(4,3)))
        with self.assertRaisesRegex(ValueError,"burst width"): r.validate_burst_scope(groups,split,(2,),prompts,2)
        for key,value in (("phase","prefill"),("positions",[[1],[3]]),("request_ids",[3,3]),("request_ids",[1,4]),("lengths",[1,3])):
            wrong=deepcopy(calls);wrong[-1][key]=value
            with self.assertRaises(ValueError): r.validate_burst_scope(groups,wrong,(2,),prompts,2)

    def test_unrequested_or_missing_trajectory_never_passes(self):
        prompts,groups,calls=self.fixture()
        for bad in (calls[:-1],calls+[calls[-1]]):
            with self.assertRaises(ValueError): r.validate_burst_scope(groups,bad,(2,),prompts,2)
        with self.assertRaises(ValueError): r.validate_burst_scope(groups[:-1],calls,(2,),prompts,2)

    def test_short_b2_physical_receipt_is_not_b4_or_serial(self):
        from layer_streaming.attention.paged.native_flash_sdpa_b2 import VARLEN_OP
        route=r.B2_SHORT
        row=dict(work_item_width=2,returned_provider=route,returned_phase="decode",actual_attention_provider=route,
                 native_tick="native_packed_varlen_b2",native_op=VARLEN_OP,attention_batch_size=2,attention_operator_calls=1)
        r._check_returned_path(row,route,"decode",route)
        for key,v in (("work_item_width",4),("native_op","aten::_scaled_dot_product_flash_attention"),
                      ("attention_operator_calls",2),("actual_attention_provider","generic_cuda")):
            with self.assertRaises(ValueError): r._check_returned_path(dict(row,**{key:v}),route,"decode",route)
