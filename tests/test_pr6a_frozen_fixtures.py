"""Frozen HF and audit receipt gates, no GPU, network or real weights."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
from tools.pr6a_attention_reference import logits_gate
from tools.pr6a_qwen_rope_witness_cpu import witness
from tools.replay_pr6a_fixtures_cpu import checked_bytes,checked_tokens,replay,rope,equal


class FixtureTests(unittest.TestCase):
    def test_frozen_asymmetric_gate_top10_and_nonfinite(self):
        ref=torch.linspace(2,1,12).reshape(1,-1)
        close=ref.clone()
        close[0,9]=close[0,8]+.001
        self.assertTrue(logits_gate(ref,ref,vocab=12)["passed"])
        gate=logits_gate(close,ref,vocab=12)
        self.assertEqual(gate["outside_frozen_element_gate"],0)
        self.assertEqual(gate["native_top10_failed_rows"],1)
        self.assertFalse(gate["passed"])
        with self.assertRaises(ValueError):
            logits_gate(close[:,:10],ref[:,:10],vocab=12)
        with self.assertRaises(ValueError):
            logits_gate(close*float("nan"),ref,vocab=12)

    def test_profile_digest_and_missing_fixture_distinguish(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"value"
            p.write_bytes(b"abcd")
            m={"value":dict(bytes=4,sha256=hashlib.sha256(b"abcd").hexdigest())}
            self.assertEqual(checked_bytes(p.parent,p.name,m),b"abcd")
            p.write_bytes(b"1234")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                checked_bytes(p.parent,p.name,m)
            report=replay(Path(folder))
            self.assertTrue(all(v["status"]=="BLOCKED_FIXTURE" for v in report["models"].values()))
        with self.assertRaises(ValueError):
            checked_tokens(dict(prompt=[1],forced=[2]),dict(input_ids=[2],decode_ids=[1]))

    def test_rope_perturbation_is_not_evidence_of_historical_failure(self):
        c=json.dumps(dict(model_type="qwen3",head_dim=128,rope_theta=1000000)).encode()
        d=witness(c,hashlib.sha256(c).hexdigest())
        self.assertEqual(d["scope"],"REAL_CONFIG_SYNTHETIC_PROJECTIONS")
        self.assertEqual(d["historical_raw"],"BLOCKED_FIXTURE")
        self.assertGreater(d["activations"]["q"]["unequal"],0)
        self.assertGreater(d["activations"]["k"]["unequal"],0)
        with self.assertRaisesRegex(ValueError,"digest"):
            witness(c,"bad")

    def test_rope_and_shape_mismatch_fail_at_upstream_stage(self):
        x=torch.tensor([[[[1.,2.,3.,4.]]]])
        c=torch.ones(1,1,4);s=torch.zeros_like(c)
        equal(rope(x,c,s),x,"rope")
        with self.assertRaisesRegex(ValueError,"upstream mismatch"):
            equal(rope(x,s,c),x,"rope")
        with self.assertRaisesRegex(ValueError,"geometry"):
            rope(x,c[:,:,:2],s[:,:,:2])
