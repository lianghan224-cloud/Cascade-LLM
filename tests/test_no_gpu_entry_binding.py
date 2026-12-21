"""Entry matrix and replay qualification, no accelerator calls."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from dataclasses import replace

from layer_streaming.adapter import LlamaModelAdapter
from layer_streaming.entry_binding import decide_entry
from layer_streaming.model_registry import register_many, unregister
from layer_streaming.moe.research import REFERENCE, Qwen3MoeResearchStreamingEngine
from layer_streaming.moe.research_b1 import Limits, prepare
from tests.test_qwen3_moe_execution import fixture
from tests.qwen3_moe_oracle import validate_strict


class EntryMatrix(unittest.TestCase):
    def test_family_tasks_and_research_only_never_allocates(self):
        allowed = {"llama":"run chat benchmark serve", "qwen3":"run benchmark serve",
                   "olmoe":"run serve", "qwen3_moe":"", "qwen4_moe":""}
        with patch("torch.cuda.is_available", side_effect=AssertionError("GPU probe")):
            for family, entries in allowed.items():
                c = {"model_type":family, "text_config":{"model_type":"qwen4_moe_text"}}
                for task in ("identify","plan","run","chat","benchmark","serve"):
                    d=decide_entry(c,task)
                    if task in ("identify","plan") or task in entries.split():
                        self.assertIs(d.require(),d)
                    else:
                        with self.assertRaises(ValueError): d.require()
                if not entries:
                    self.assertEqual(decide_entry(c,"serve",plan_only=True).require().route,"metadata")
            self.assertEqual(decide_entry({"model_type":"llama"},"run",device="cpu").route,"cpu_reference")
            self.assertEqual(decide_entry({"model_type":"qwen3"},"serve",phased="native").route,"phased")
            with self.assertRaises(ValueError): decide_entry({"model_type":"missing"},"plan")

    def test_isomorphic_plugin_plans_but_cannot_borrow_dense_run(self):
        register_many(["fixture_dense_alias"],LlamaModelAdapter,"binding-test",architectures=("TestDense",))
        try:
            c={"model_type":"fixture_dense_alias","architectures":["TestDense"]}
            spec=decide_entry(c,"plan").require().spec
            self.assertIsInstance(spec.adapter(),LlamaModelAdapter)
            for t in ("run","chat","serve","benchmark"):
                with self.assertRaises(ValueError): decide_entry(c,t).require()
            with self.assertRaises(ValueError): register_many(["llama"],lambda:LlamaModelAdapter(),"conflict")
            with self.assertRaises(ValueError): decide_entry(dict(c,architectures=["LlamaForCausalLM"]),"plan")
        finally: unregister("fixture_dense_alias")

    def test_private_b1_preflight_and_workspace(self):
        lim=Limits(24<<30,64<<30,1<<30,1<<20,0,16,8)
        with TemporaryDirectory() as d, patch("torch.cuda.is_available",side_effect=AssertionError("probe")):
            d=Path(d); fixture(d)
            def build(z): return prepare(d,[1,3,5],[7],z,REFERENCE,REFERENCE)
            b,c,p,options,rep=build(lim)
            self.assertIs(b.factory(),Qwen3MoeResearchStreamingEngine)
            self.assertEqual(rep["gpu_acceptance"],"GPU_NOT_RUN")
            self.assertEqual(rep["max_requests"],1)
            self.assertGreater(rep["budget"]["gpu_attention_workspace_bytes"],
                               build(replace(lim,prefill=3))[-1]["budget"]["gpu_attention_workspace_bytes"])
            for ch in (dict(prefill=2),dict(context=3),dict(host_bytes=4),dict(pinned_bytes=1),dict(gpu_bytes=4)):
                with self.assertRaises(ValueError): build(replace(lim,**ch))
            with self.assertRaises(ValueError):
                decide_entry(c,"qwen3_moe_private_b1",device="cuda:0",width=2,prefill=REFERENCE,decode=REFERENCE).require()
            with self.assertRaises(ValueError):
                decide_entry(c,"qwen3_moe_private_b1",device="cuda:0",width=1,prefill=REFERENCE,decode="native_flash_sdpa_decode").require()

    def test_oracle_rejects_one_ulp_batch_drift_missing_row_rank_or_router(self):
        base={"rows":12,"different":0,"violations":0}
        keys=("b1.logits","b2.logits","b2_vs_b1","b2.layer0.ids")
        def blank(): return {k:dict(base) for k in keys}
        validate_strict(blank(),12)
        for name,fields in (("b2_vs_b1",{"different":1}),("b2_vs_b1",{"bit_mismatches":1}),
                            ("b1.logits",{"rows":11}),("b2.logits",{"top10_order_mismatches":1}),
                            ("b2.layer0.ids",{"different":1})):
            stats=blank(); stats[name].update(fields)
            with self.assertRaises(ValueError): validate_strict(stats,12)


    def test_uncertain_device_fence_quarantines_before_release(self):
        from unittest.mock import Mock
        e=object.__new__(Qwen3MoeResearchStreamingEngine)
        e.closed=False
        e.device="cuda:0"
        e.expert_transfer=None
        e.stack=Mock()
        with patch("torch.cuda.synchronize",side_effect=RuntimeError("unknown fence")):
            with self.assertRaisesRegex(RuntimeError,"unknown fence"): e.close()
        self.assertIn(e,e._quarantined)
        self.assertFalse(e.closed)
        e.stack.close.assert_not_called()
        with self.assertRaisesRegex(RuntimeError,"quarantined"): e.run(None,None)
        with patch("torch.cuda.synchronize") as fence:
            e.close(); e.close()
        e.stack.close.assert_called_once()
        self.assertTrue(e.closed)
        self.assertNotIn(e,e._quarantined)
        fence.assert_called_once()
