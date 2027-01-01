"""Controls for the additional Native D2 evidence checks. Never mint a GPU result."""
import unittest


from tools.release_d2_evidence import grade_numbers, independent_trajectory


class IndependentTrajectory(unittest.TestCase):
    def setUp(self):
        from tests.test_release_d2 import case, ReleaseD2
        from tools.release_d2_capture import run_scheduler, hf_capture
        fixture = ReleaseD2()
        self.addCleanup(fixture.doCleanups)
        self.case = case(n=1, p=3, f=2)
        hf, _, _ = fixture.model()
        ref = hf_capture(hf, self.case, "cpu")
        arms = []
        for mode in ("teacher","serial","serial","free"):
            _, _, sched = fixture.model()
            arms.append(run_scheduler(sched, self.case, mode))
            arms[-1]["raw"]["0"] = arms[-1]["raw"]["0"].clone()
        t, a, b, f = arms
        # Use an exactly equal synthetic control *after* collecting proper shapes,
        # lifecycle and positions. Do not assume the toy model qualified.
        for arm, values in (("teacher",t),("free",f)):
            ref[arm]["0"]["logits"] = values["raw"]["0"].clone()
            ref[arm]["0"]["tokens"] = values["terminal"]["0"]["tokens"].copy()
        ref["free"]["0"]["inputs"] = self.case["requests"][0]["prompt_ids"] + ref["free"]["0"]["tokens"][:-1]
        self.data = [t, ref, a, b, f]

    def assess(self):
        scores = grade_numbers(self.case,*self.data)
        self.assertTrue(scores["practical"])
        return independent_trajectory(self.case,*self.data,scores)

    def test_equal_control_and_identical_but_wrong_serial(self):
        self.assertTrue(self.assess()["passed"])
        for serial in self.data[2:4]:
            serial["raw"]["0"][0,0] -= 10
        result = self.assess()
        self.assertFalse(result["passed"])
        self.assertFalse(result["owners"]["0"]["checks"]["serial_hf_strict"])

    def test_free_damage_preserving_winner(self):
        self.data[-1]["raw"]["0"][0,0] -= 10
        result = self.assess()
        self.assertFalse(result["owners"]["0"]["checks"]["free_hf_strict"])

    def test_forged_hf_token_or_prompt(self):
        ref = self.data[1]
        ref["teacher"]["0"]["tokens"][0] += 1
        with self.assertRaisesRegex(ValueError,"teacher outputs"):
            self.assess()
        ref["teacher"]["0"]["tokens"][0] -= 1
        ref["free"]["0"]["logits"][0,0] -= 1
        with self.assertRaisesRegex(ValueError,"trajectory prompt"):
            self.assess()


class NativeProvenance(unittest.TestCase):
    def specimen(self):
        from layer_streaming.kv.cuda_writer import writer_identity
        from layer_streaming.llama31 import MATRIX_ORDER
        gemm = {}
        for op in MATRIX_ORDER:
            part = "self_attn" if op[0] in "qkvo" else "mlp"
            gemm[f"model.layers.0.{part}.{op}.weight"]=[[3,2],[1,1]]
        key=next(iter(gemm))
        writer=writer_identity("sm89")
        entry=dict(unit="q",slot=0,payload_bytes=64,commands=1,shards=[[key,"bf16",0,64,0]],
                   consumers={key:[((3,),2),((1,),1)]},
                   events=("copy_record","compute_wait","compute_record","coordinator_drained"))
        ledger=dict(entries=[entry],device="cuda:0",store_generation=1,
                    phase="prefill",actual_units=1,expected_units=1,request_ids=(3,1),
                    starts=(2,0),payload_bytes=64,commands=1,resident_units=("other",))
        row=dict(tick=0, appends=[dict(layer=0,writer=dict(writer),owners=[3,1],lengths=[2,1],
                 phase="prefill",positions=[[2,3],[0]],generations=[[8,2],[9,0]],completed=True,
                 cuda_event=True,fence="kv-append-1")], page_copies=0,commits=[[3,4,3],[1,1,1]],
                 gemm=gemm,transfers=ledger,head=[dict(storage="resident",
                     backend="deterministic_cuda_fp32_accum_native_output",row_start=0,row_end=3,
                     vocab_start=0,vocab_end=13)])
        call=dict(tick=0,phase="prefill",ids=[[8,9],[3]],positions=[[2,3],[0]],request_ids=[3,1],
                  gens=[[8,2],[9,0]])
        cap=dict(calls=[call],events=[dict(tick=0,layer=0,request_ids=[3,1])],
                 projection="diagnostic_all",physical_work=[row],kv_allocated_at_end=0,
                 placement={"streamed":{"q":[key]},"resident":{"other":sorted(set(gemm)-{key})}})
        return cap,writer

    def test_join_control_and_tampered_physical_records(self):
        from tools.native_d2_identity import validate_work
        # Parser-only data. No CUDA execution or producer qualification here.
        cap,writer=self.specimen()
        validate_work(cap,1,writer,13,"resident")
        for mutate in (
            lambda r:r["appends"][0]["owners"].reverse(),
            lambda r:r["appends"][0]["writer"].update(abi="wrong"),
            lambda r:r["appends"][0].update(cuda_event=False),
            lambda r:r["appends"][0].update(completed=False),
            lambda r:r["appends"][0].update(lengths=[1,2]),
            lambda r:r["commits"].pop(),
            lambda r:r["head"][0].update(storage="streamed"),
            lambda r:r["head"][0].update(row_end=2),
            lambda r:r["head"].append(r["head"][0]),
            lambda r:r["transfers"]["entries"][0].update(consumers={}),
            lambda r:r["transfers"].update(entries=[],payload_bytes=0,commands=0,actual_units=0,expected_units=0),
            lambda r:next(iter(r["gemm"].values())).reverse(),
        ):
            with self.subTest(mutate=mutate):
                cap,writer=self.specimen()
                mutate(cap["physical_work"][0])
                with self.assertRaises(ValueError):
                    validate_work(cap,1,writer,13,"resident")

    def test_actual_loader_and_contract_are_required(self):
        from tools.native_d2_identity import native_identity,check_loaded
        meta=native_identity("sm89")
        for path in ("tools/replay_validation_service.py","layer_streaming/service.py","layer_streaming/chat.py"):
            self.assertIn(path,meta["sources"])
        self.assertNotEqual(meta["writer"]["options_sha256"],native_identity("sm80")["writer"]["options_sha256"])
        run=dict(arm="hf",runtime_sources={"tools/release_d2_capture.py":meta["sources"]["tools/release_d2_capture.py"]})
        check_loaded(dict(native=meta),run)
        run["runtime_sources"]={}
        with self.assertRaisesRegex(ValueError,"missing actual"):
            check_loaded(dict(native=meta),run)


class PayloadProbe(unittest.TestCase):
    def test_cpu_readback_and_no_implicit_cuda(self):
        from contextlib import redirect_stderr
        import io
        import json
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from tools.native_writer_probe import main
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ",{"CASCADE_GPU_AUTHORIZED":"no"}):
            out=Path(tmp)/"results.jsonl"
            args=["--output",str(out)]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main([*args,"--compare-cuda-writers"])
            self.assertFalse(out.exists())
            main(args)
            rows=[json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(len(rows),8)
            self.assertTrue(all(r["device"]=="cpu" and r["writer"]=="torch_paged_kv" for r in rows))


class PackedLayerControl(unittest.TestCase):
    def test_swap_and_missing_hidden_row_rejected(self):
        import torch
        from tools.native_cpu_panels import align_layers, compare_layers, LAYER_KEYS
        calls=[dict(owners=["b","a"],positions=[[0,1],[0]]),
               dict(owners=["a","b"],positions=[[1],[2]])]
        # Equal total length is insufficient. Recover the absolute rows per owner.
        stages={k:[torch.tensor([[4],[5],[1]]),torch.tensor([[2],[6]])] for k in LAYER_KEYS}
        rows=align_layers(stages,calls)
        self.assertEqual(rows["b"]["1.hidden"].flatten().tolist(),[4,5,6])
        self.assertEqual(rows["a"]["0.mlp"].flatten().tolist(),[1,2])
        altered=align_layers(stages,calls)
        altered["b"]["1.hidden"][[0,1]]=altered["b"]["1.hidden"][[1,0]]
        with self.assertRaisesRegex(ValueError,"b.*1.hidden"):
            compare_layers(rows,altered)
        stages["0.mlp"][1]=stages["0.mlp"][1][:1]
        with self.assertRaises(ValueError):
            align_layers(stages,calls)
