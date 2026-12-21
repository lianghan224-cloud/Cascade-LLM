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
            from layer_streaming.moe.research_b1 import verify_dispatch
            rec=dict(engine=REFERENCE,status="completed",fallback_reason=None,count=4)
            data=dict(provider_fallback_count=0,actual_attention_execution_summary=dict(
                total_calls=4,failed_calls=0,fallback_calls=0,pending_calls=0,unresolved_error_calls=0,
                executions=[rec]))
            self.assertEqual(verify_dispatch(data,4)["total_calls"],4)
            for changes in ({"engine":"different"},{"status":"submitted"},{"fallback_reason":"not configured"},{"count":3}):
                wrong=dict(data,actual_attention_execution_summary=dict(data["actual_attention_execution_summary"],
                           executions=[dict(rec,**changes)]))
                with self.assertRaises(ValueError): verify_dispatch(wrong,4)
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


    def test_bitwise_gate_rejects_actual_packed_ulp_under_hf_gate(self):
        # A self-generated reference here is deliberate: this is a targeted gate
        # negative test, NOT the independent HF qualification run.
        import contextlib, io, torch
        from safetensors.torch import save_file
        from layer_streaming.moe.research import TinyQwen3MoeReference
        from tests.qwen3_moe_oracle import PROMPTS, CONT, verify
        with TemporaryDirectory() as d:
            root=Path(d); fixture(root); reference={}
            for r,prompt in enumerate(PROMPTS):
                def obs(l,k,x):
                    reference[f"{r}.{t}.{l}.{k}"]=x.detach().reshape(-1,x.shape[-1]).contiguous().clone()
                with TinyQwen3MoeReference(root,observer=obs) as model:
                    for t,ids in enumerate([prompt]+[[v] for v in CONT[r]]):
                        reference[f"{r}.{t}.logits"]=model.step({r:ids})[r].float().clone()
            save_file(reference,str(root/"oracle.safetensors"))
            original=TinyQwen3MoeReference.step
            def changed(self,rows):
                out=original(self,rows)
                if len(rows)>1:
                    key=next(iter(rows)); row=out[key][0]; ix=int(row.argmin())
                    out[key]=out[key].clone()
                    new=torch.nextafter(row[ix],torch.full_like(row[ix], -float("inf")))
                    selftest.assertNotEqual(float(row[ix]),float(new))
                    out[key][0,ix]=new
                return out
            selftest=self; transcript=io.StringIO()
            with patch.object(TinyQwen3MoeReference,"step",changed), contextlib.redirect_stdout(transcript):
                with self.assertRaisesRegex(ValueError,"strict CPU reference"): verify(root,"tiny_cpu_eager_bf16_reference")
            import json
            stats=json.loads(transcript.getvalue())["results"]
            self.assertEqual(stats["b2.logits"]["violations"],0)
            self.assertEqual(stats["b2.logits"]["top10_order_mismatches"],0)
            self.assertGreater(stats["b2_vs_b1"]["bit_mismatches"],0)
