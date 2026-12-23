"""Official HF checkout, actual CPU-offload hooks; never reports GPU acceptance."""
import copy
import tempfile
import unittest
from tools.d2_reference_execution import (RESIDENT,OFFLOAD,prepare,observe,fingerprint,verify_reference,compare_reference_rows)
from tools.release_d2_capture import hf_capture
from tools.acceptance_matrix_v1 import case,requests,limits

class ReferencePlacement(unittest.TestCase):
    def test_real_hf_offload_cycle_cpu_all_rows(self):
        from tools.make_manifest_tiny_checkpoint import fixture
        with tempfile.TemporaryDirectory() as d:
            hf,manifest=fixture(d)
            import transformers
            extra=dict(config_utf8=(manifest.parent/"tiny"/"config.json").read_text(),transformers_version=transformers.__version__)
            panel=case("offload-test","boundary",requests(83,[4,5],[3,3],1),limits(2,2,8,16,16,32),{})
            def run(model,mode):
                prepare(model,mode,"cpu")
                with observe(model,mode,"cpu") as ref:
                    raw=hf_capture(model,panel,"cpu",offloaded=mode==OFFLOAD)
                self.assertGreater(len(ref["owners"]),2)
                self.assertEqual(set(ref["calls"].values()),{16})
                return raw
            a,b=run(copy.deepcopy(hf),RESIDENT),run(copy.deepcopy(hf),OFFLOAD)
            self.assertEqual(compare_reference_rows(panel,a,b,layers=2,vocab=83,require_cuda=False,**extra),{"teacher":15,"free":15})
            with self.assertRaisesRegex(ValueError,"CUDA"):
                compare_reference_rows(panel,a,b,layers=2,vocab=83,require_cuda=True,**extra)
            for key,bad in (("class","WrongReference"),("hf_source","NOT_A_HASH"),("hf_source","0"*64)):
                aa,bb=dict(a),dict(b);aa[key]=bb[key]=bad
                with self.assertRaisesRegex(ValueError,"HF class or source"):
                    compare_reference_rows(panel,aa,bb,layers=2,vocab=83,require_cuda=False,**extra)
            b["free"]["s1"]["logits"]=b["free"]["s1"]["logits"][:-1]
            with self.assertRaisesRegex(ValueError,"full-vocabulary"):
                compare_reference_rows(panel,a,b,layers=2,vocab=83,require_cuda=False,**extra)

    def test_calibration_rejects_reused_arms_before_scoring(self):
        from tools.qualify_release_d2 import reference_calibration
        from unittest.mock import patch
        with self.assertRaisesRegex(ValueError,"requires paired"):
            reference_calibration([],{},None)
        run=dict(identity={},arm="hf",run_id="same",pid=1,started_ns=1,ended_ns=3)
        with patch("tools.qualify_release_d2.load_arm",return_value=(run,{})):
            with self.assertRaisesRegex(ValueError,"non-independent"):
                reference_calibration(["one","two"],{},None)
        foreign={**run,"run_id":"different","pid":2,"started_ns":2,"ended_ns":4}
        with patch("tools.qualify_release_d2.load_arm",side_effect=[(run,{}),(foreign,{})]):
            with self.assertRaisesRegex(ValueError,"non-independent"):
                reference_calibration(["one","two"],{},None)

    def test_wrong_device_weights_environment_and_missing_calls(self):
        ident={"checkpoint":{"config.json":"a"*64},"transformers":"1.2","device":{"gpu_uuid":"1"*32,"torch":"2.4.1+cu121"}}
        base=dict(mode=OFFLOAD,execution_device="cuda:0",card=ident["device"].copy(),idle_parameter_device="meta",
            transformers="1.2",torch="2.4.1+cu121",accelerate="1.6.0",checkpoint_fingerprint=fingerprint(ident["checkpoint"]),
            owners={"a":7,"b":8},calls={"a":3,"b":3})
        verify_reference(base,expected_mode=OFFLOAD,ident=ident)
        for changed in (dict(mode=RESIDENT),dict(execution_device="cpu"),dict(card=dict(gpu_uuid="2"*32)),
                        dict(idle_parameter_device="cpu"),dict(transformers="1.3"),dict(torch="2.5.0"),dict(accelerate=""),
                        dict(checkpoint_fingerprint="b"*64),dict(calls={"b":3}),dict(calls={"a":False,"b":3})):
            with self.subTest(changed=changed),self.assertRaises(ValueError):
                verify_reference({**base,**changed},expected_mode=OFFLOAD,ident=ident)
