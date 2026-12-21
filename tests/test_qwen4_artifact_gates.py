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
class EvidenceBoundaryTests(unittest.TestCase):
    def test_weight_one_ulp_and_nonfinite_rejected(self):
        for kind in ("ulp","inf"):
            r=OracleArtifactTests().gold();g=deepcopy(r)
            x=g["trace"][0]["layer.0.router_weights"]
            if kind=="ulp":
                x[0,0]=torch.nextafter(x[0,0],torch.tensor(1.))
            else:
                x[0,0]=float("inf")
                r["trace"][0]["layer.0.router_weights"][0,0]=float("inf")
            self.assertFalse(compare(r,g,require_trace=True)["ok"])

    def test_free_trajectory_not_teacher_forced_or_truncated(self):
        r=OracleArtifactTests().gold()
        r.update(forced_continuation=[],sampling="independent_HF_greedy",max_new_tokens=2,eos_ids=[],generated_ids=[19,19])
        g=deepcopy(r);g["sampling"]="greedy_scheduler_B1"
        self.assertTrue(compare(r,g)["ok"])
        for k,v in (("sampling","teacher_forced_direct_same_binding"),("generated_ids",[19]),
                    ("generated_ids",[19,18]),("eos_ids",[19]),("max_new_tokens",4)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                compare(r,{**g,k:v})
        for d in (r,g):
            d.update(max_new_tokens=3,eos_ids=[17],generated_ids=[19,17])
            d["logits"][0,1,17]=100.
        self.assertTrue(compare(r,g)["ok"])

    def test_source_and_device_provenance_rejected(self):
        from tools.qwen4_artifact_identity import qwen4_run_provenance,validate_pair
        r=dict(provenance=dict(oracle="HF eager CPU",torch="2.8.0+cpu",dtype="bfloat16",transformers="5.27.0"))
        route="qwen4_hybrid_qsa_paged"
        gp=qwen4_run_provenance(torch,"cpu_simulation","sim","qwen4_sim_private_b1",route,route,
                                "tools/qwen4_streaming_research.py")
        g=dict(provenance=gp,sampling="teacher_forced_direct_same_binding",generated_ids=[])
        validate_pair(r,g,expect_device="sim",source_sha256=gp["source_sha256"])
        for k,v in (("device","cuda:0"),("mode","cuda_research"),("binding","qwen4_cuda_private_b1"),
                    ("source_sha256","broken"),("decode_route","generic_cuda")):
            with self.subTest(k=k),self.assertRaises(ValueError):
                validate_pair(r,{**g,"provenance":{**gp,k:v}})
        with self.assertRaises(ValueError):validate_pair(r,g,expect_device="cuda:0")
        with self.assertRaises(ValueError):validate_pair(r,g,source_sha256="f"*64)
        with self.assertRaises(ValueError):validate_pair(g,g)
# These tests use private temporary CPU artifacts; no device queries or network calls.
class EvidenceStorageTests(unittest.TestCase):
    def test_hash_or_report_substitution_is_rejected(self):
        from pathlib import Path
        import tempfile,json
        from tools.compare_qwen4_artifacts import load_got_trace
        from tools.qwen4_artifact_identity import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);name="trace_step_0000.pt";raw=root/"raw_logits.pt"
            torch.save([("x",torch.ones(1))],root/name)
            got=dict(trace_scope="full",identity={"i":"1"},sampling="test",provenance={"test":True},
                     generated_ids=[],trace_digests={name:sha256(root/name)})
            torch.save(got,raw)
            report={**got,"trace_step_files":[name],"trace_sha256":got["trace_digests"],"raw_sha256":sha256(raw)}
            def publish(d): (root/"report.json").write_text(json.dumps(d))
            publish(report)
            self.assertTrue(torch.equal(load_got_trace(root,raw,got,1)[0]["x"],torch.ones(1)))
            for k,v in (("raw_sha256","0"*64),("provenance",{}),("trace_sha256",{}),("trace_step_files",[])):
                publish({**report,k:v})
                with self.subTest(k=k), self.assertRaises(ValueError):load_got_trace(root,raw,got,1)
            publish(report)
            torch.save([("x",torch.zeros(1))],root/name)
            with self.assertRaisesRegex(ValueError,"digest mismatch"):load_got_trace(root,raw,got,1)

    def test_old_reference_identity_and_generated_token_are_bound(self):
        from pathlib import Path
        import tempfile
        from tools.research_old_model_replay import load_reference
        x=torch.arange(20,dtype=torch.float32).reshape(1,20)
        identity={"config.json":"a"*64}
        d=dict(producer="transformers.independent_greedy",model="qwen3",checkpoint_identity=identity,
               prompts=[[3,7]],recorded_steps=1,dtype="bfloat16",attn_implementation="eager",device="cpu",
               torch="2.4.1",transformers="4.51.3",reference=[{"logits":x,"token_ids":[19]}])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"hf.pt"
            opts=dict(model="qwen3",prompts=[[3,7]],count=1,identity=identity,attention="eager",vocab_size=20)
            torch.save(d,path);self.assertEqual(load_reference(path,**opts)[0]["model"],"qwen3")
            for k,v in (("checkpoint_identity",{}),("reference",[{"logits":x,"token_ids":[18]}]),
                        ("model","llama"),("prompts",[[7,3]]),("producer","Cascade"),("recorded_steps",2)):
                torch.save({**d,k:v},path)
                with self.subTest(k=k),self.assertRaises(ValueError):load_reference(path,**opts)

    def test_timing_refuses_diagnostic_work(self):
        from tools.qwen4_streaming_research import main
        for extra in (["--trace"],["--forced-continuation","3"],["--chunks","1"]):
            with self.subTest(extra=extra),self.assertRaisesRegex(ValueError,"untraced free-running"):
                main(["--checkpoint",".","--simulate","--timing",*extra])
class EvidenceCLITests(unittest.TestCase):
    def test_current_source_and_direct_replay_sampling(self):
        import contextlib,io,tempfile
        from pathlib import Path
        from tools.qwen4_artifact_identity import qwen4_run_provenance
        from tools.compare_qwen4_artifacts import main
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            ref=OracleArtifactTests().gold()
            ref.update(provenance=dict(oracle="HF eager CPU",torch="2.8.0+cpu",dtype="bfloat16",transformers="5.27.0"))
            gp=qwen4_run_provenance(torch,"cpu_simulation","sim","direct_cpu_replay","qwen4_hybrid_qsa_paged",
                                    "qwen4_hybrid_qsa_paged","tools/replay_qwen4_stream_cpu.py")
            got={**ref,"provenance":gp,"sampling":"teacher_forced_direct_cpu_replay","generated_ids":[]}
            r=Path(tmp)/"hf.pt";g=Path(tmp)/"obs.pt"
            args=["--ref",str(r),"--got",str(g),"--trace","--expect-device","sim"]
            torch.save(ref,r);torch.save(got,g);main(args)
            gp["source_sha256"]="a"*64
            torch.save(got,g)
            with self.assertRaisesRegex(ValueError,"source/runtime"):main(args)
            main(args+["--expect-source-sha256","a"*64])
            got["sampling"]="greedy_scheduler_B1"
            got["generated_ids"]=[19]
            torch.save(got,g)
            with self.assertRaisesRegex(ValueError,"cannot generate"):
                main(args+["--expect-source-sha256","a"*64])
