"""CPU-only fail-closed tests of the standalone B1 capture and comparator contract."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
from tools import qualify_generic_decode as g


class TestGenericDecodeEntry(unittest.TestCase):
    def fixture(self, value):
        d=tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        p=Path(d.name)/"case.json"; p.write_text(json.dumps(value)); return p

    def test_frozen_original_inputs_distinct(self):
        self.assertEqual(g.case_for("llama","forced",3)["prompt"],[128000,9906])
        c=g.case_for("olmoe","forced",3)
        self.assertEqual((c["prompt"],c["forced"]),([12092],[13]))
        with self.assertRaisesRegex(ValueError,"Qwen3 original"): g.case_for("qwen3","forced",3)

    def test_qwen_new_witness_not_claimed_historical(self):
        p=self.fixture({"prompt":[1],"forced":[2],"eos_ids":[3]})
        c=g.case_for("qwen3","forced",4,p)
        self.assertEqual(c["source"],"new_supplied_ids"); self.assertEqual(c["case_sha256"],g.digest(p))

    def test_bad_ids_and_nonfinite_gates_are_rejected(self):
        for obj in ({"prompt":[True],"forced":[1]},{"prompt":[],"forced":[1]},
                    {"prompt":[1],"forced":[]},{"prompt":[1],"forced":[151936]},
                    {"prompt":[1],"forced":[2],"max_tv":float("nan")},{"prompt":[1],"forced":[2],"atol":99}):
            with self.subTest(obj=obj),self.assertRaises(ValueError):
                g.case_for("qwen3","forced",2,self.fixture(obj))

    def test_fresh_greedy_uses_own_tokens_and_honors_eos(self):
        seen=[]
        def step(i,x,total):
            seen.append(x)
            y=torch.full((1,len(x),20),-10.); y[...,5+i]=1; return y
        c=g.case_for("llama","greedy",6,self.fixture({"prompt":[3,4],"eos_ids":[6]}))
        rows,log,tokens=g.trajectory(c,20,step)
        self.assertEqual((tokens,seen),([5,6],[[3,4],[5]]))
        self.assertEqual(tuple(rows.shape),(3,20)); self.assertEqual(log[1]["start"],2)

    def test_forced_does_not_masquerade_as_generation(self):
        c=g.case_for("olmoe","forced",2)
        rows,steps,out=g.trajectory(c,20,lambda i,t,n:torch.ones(1,len(t),20))
        self.assertEqual(out,[]); self.assertEqual([s["input_ids"] for s in steps],[[12092],[13]])
        self.assertEqual([s["phase"] for s in steps],["prefill","decode"])

    def test_corrupt_output_rows_rejected(self):
        c=g.case_for("llama","forced",2)
        for fn in (lambda i,t,n:torch.ones(1,1,20),lambda i,t,n:torch.full((1,len(t),20),float("nan"))):
            with self.assertRaises(ValueError): g.trajectory(c,20,fn)

    def test_recorded_trajectory_positions_predictions_and_width(self):
        c=g.case_for("llama","forced",2)
        v=g.PROFILES["llama"][-1]
        rows,steps,generated=g.trajectory(c,v,lambda i,t,n:torch.zeros(1,len(t),v))
        a={"case":c,"steps":steps,"generated_ids":generated}; g.validate_trajectory(a,rows)
        for k,v in (("stop",99),("prediction",8),("phase","prefill"),("input_ids",[100])):
            bad={**a,"steps":[steps[0],{**steps[1],k:v}]}
            with self.subTest(k=k), self.assertRaises(ValueError):g.validate_trajectory(bad,rows)
        with self.assertRaises(ValueError):g.validate_trajectory(a,rows[:-1])

    def test_combined_tolerance_not_pure_absolute(self):
        y=torch.arange(20,dtype=torch.float32).reshape(1,-1)
        x=y.clone();x[0,19]+=.125
        self.assertTrue(g.row_gates(x,y,{})[0]["ok"])
        x[0,0]=.051
        r=g.row_gates(x,y,{})[0]; self.assertEqual(r["first_outside"],0);self.assertFalse(r["ok"])

    def test_ordered_top10_eos_auxiliary_not_bypassed(self):
        y=torch.linspace(0,.018,20).reshape(1,-1)
        x=y.clone();x[0,10],x[0,11]=y[0,11],y[0,10]
        r=g.row_gates(x,y,{})[0];self.assertEqual(r["outside"],0)
        self.assertTrue(r["greedy_equal"]);self.assertFalse(r["ordered_top10"]);self.assertFalse(r["ok"])
        x=y.clone(); x[0,0]+=.0001
        self.assertFalse(g.row_gates(x,y,{"max_tv":0})[0]["ok"])
        self.assertFalse(g.row_gates(x,y,{"max_logprob_error":0})[0]["ok"])

    def test_gpu_not_queried_without_single_assigned_index(self):
        with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"-1"}),self.assertRaisesRegex(ValueError,"allocated"):
            g.gpu(None)
        with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"0,1"}),self.assertRaisesRegex(ValueError,"allocated"):
            g.gpu(None)

    def test_reference_or_native_cannot_substitute_for_generic(self):
        p=self.fixture({"schema":1,"arm":"native","status":"CAPTURED_NOT_QUALIFIED"})
        d=p.parent;(d/"report.json").write_text(p.read_text())
        with self.assertRaisesRegex(ValueError,"producer"):g.artifact(d,{"generic"})
        (d/"report.json").write_text(json.dumps({"schema":1,"arm":"generic","status":"INCOMPLETE"}))
        with self.assertRaisesRegex(ValueError,"producer"):g.artifact(d,{"generic"})

    def test_raw_digest_rejected_before_deserialization(self):
        p=self.fixture({"schema":1,"arm":"generic","status":"CAPTURED_NOT_QUALIFIED","raw_sha256":"0"*64})
        d=p.parent;(d/"report.json").write_text(p.read_text());(d/"raw.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"raw bytes"):g.artifact(d,{"generic"})

    def test_real_tiny_hf_residual_and_attention_taps(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from tools.generic_decode_trace import hf_taps,required_stages
        cfg=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=4,
                        num_key_value_heads=2,vocab_size=32)
        cfg._attn_implementation="eager"
        model=LlamaForCausalLM(cfg).eval(); step=[0];buf={}
        with hf_taps(model,step,buf),torch.inference_mode():
            out=model(torch.tensor([[1,2]]),use_cache=True);step[0]=1
            model(torch.tensor([[3]]),past_key_values=out.past_key_values,use_cache=True)
        for i,count in ((0,2),(1,1)):
            for key in required_stages(i,2):
                self.assertEqual(buf[key].shape[:2],(1,count));self.assertEqual(buf[key].device.type,"cpu")
