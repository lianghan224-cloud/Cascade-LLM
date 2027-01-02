"""Offline control flow and evidence checks. No Slurm environment or accelerator."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.test_practical_score import fixture
from tools import practical_bench as bench
from tools import practical_resume as resume
from tools.practical_pair import compare_rows
from tools.practical_score import score_case


class PracticalResume(unittest.TestCase):
    def test_primary_numeric_miss_keeps_both_comparisons_no_timing(self):
        order = []
        def capture(args, state, model, scene, variant):
            order.append((model,scene,variant))
            return int((model,scene) == ("llama","p128"))
        with patch.object(resume,"capture",capture), patch.object(resume,"compare_primary",return_value=0) as compare:
            self.assertEqual(resume.proceed(SimpleNamespace(phase="all"),None,None),1)
        self.assertEqual(order,[(m,s,"new") for m in ("llama","qwen") for s in ("whole","p128","dynamic")])
        self.assertEqual(compare.call_count,2)

    def test_resource_failure_does_not_advance_to_next_case(self):
        with patch.object(resume,"capture",side_effect=ValueError("foreign process")) as capture:
            with self.assertRaisesRegex(ValueError,"foreign"):
                resume.proceed(SimpleNamespace(phase="all"),None,None)
            self.assertEqual(capture.call_count,1)

    def test_interleaving_and_holdout_required(self):
        self.assertEqual(bench.REQUIRED,set(resume.SUITE))
        self.assertTrue({"fresh","long512","long1024","long2048"} <= bench.REQUIRED)
        order = list(resume.commands("llama",Path(".")))
        self.assertEqual(len(order),30)
        for name in bench.TIMING:
            self.assertEqual([(side,n) for _,scene,side,n,_ in order if name == scene],
                [("c8","1"),("new","1"),("new","2"),("c8","2"),("c8","3"),("new","3")])

    def test_changed_or_incomplete_payload_cannot_be_reused(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"run"/"llama"/"new"/"whole"
            folder.mkdir(parents=True)
            def probe():
                return resume.find_pass(root,{}, "llama","whole","new",{},None,None,None)
            self.assertIsNone(probe())
            done = folder/"complete.json"
            bench.save(done,dict(status="NUMERICAL_OR_QUALITY_FAILURE"))
            self.assertIsNone(probe())
            done.write_text(json.dumps(dict(status="PASS",hf=str(folder))))
            env = root/"run"/"environment.json"
            bench.save(env,dict(version="other"))
            self.assertIsNone(probe())
            env.write_text("{}")
            with self.assertRaises(FileNotFoundError):
                probe()
            with self.assertRaises(ValueError):
                bench.check_suite(root,"0"*64)

    def test_service_delivery_requires_raw_position_evidence(self):
        case,hf,caps = fixture()
        stream = io.StringIO()
        report = score_case(case,hf,caps,12,stream)
        with TemporaryDirectory() as tmp:
            rows = Path(tmp)/"r.jsonl"
            rows.write_text(stream.getvalue())
            bench.check_service_rows(report,case,rows)
            lines = [json.loads(r) for r in stream.getvalue().splitlines()]
            lines = [r for r in lines if r["role"]=="free-ordinary"]
            rows.write_text("".join(json.dumps(r)+"\n" for r in lines[:-1]))
            with self.assertRaisesRegex(ValueError,"missing"):
                bench.check_service_rows(report,case,rows)
            lines[-1]["candidate"] += 1
            rows.write_text("".join(json.dumps(r)+"\n" for r in lines))
            with self.assertRaisesRegex(ValueError,"unbound"):
                bench.check_service_rows(report,case,rows)

    def test_whole_chunked_boundary_three_first_differences(self):
        rows = torch.arange(12,dtype=torch.float32).repeat(132,1)
        changed = rows.clone()
        changed[3,0] = -0.
        changed[128,1] = 3.
        changed[129,4] = 20.
        case = [dict(id="r",prompt_ids=[7]*127,forced_ids=[8]*5)]
        result,_ = compare_rows(case,{"r":rows},{"r":changed})
        self.assertEqual([x["visible_kv"] for x in result["boundary"]],list(range(127,133)))
        first = result["first_in_request_order"]
        self.assertEqual(first["bitwise"]["position"],3)
        self.assertEqual(first["element"]["position"],128)
        self.assertEqual(first["delivered_top1"]["position"],129)
        with self.assertRaisesRegex(ValueError,"unpaired"):
            compare_rows(case,{"r":rows},{"r":changed[:-1]})

    def test_reuse_requires_identical_runtime_and_regrades_raw_payloads(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior = root/("b"*32)
            folder = prior/"llama"/"new"/"whole"
            (folder/"score").mkdir(parents=True)
            hf = folder/"hf"
            hf.mkdir()
            device = dict(torch="pinned",cuda_build="pinned",flash_sdp=True)
            identity = dict(uuid="physical",minor="2",pci="card",visible="0",sm="sm86",mode="slurm",
                            node="synthetic",policy_sha256="p",limits={"min_free_mib":2048},
                            models=dict(llama=dict(checkpoint="weights",tokenizer="tokens")),device_name="gpu",
                            guard="launcher",card=device,python="pinned",torch="pinned",cuda="pinned",
                            packages=dict(transformers="pinned"),controls={"math":"pinned"})
            binding = {k:identity[k] for k in ("uuid","minor","pci","visible","sm","mode","node",
                                               "policy_sha256","limits")}
            binding.update(session_id=prior.name,name=identity["device_name"])
            bench.save(prior/"allocation.json",binding)
            bench.save(prior/"environment.json",identity)
            bench.save(prior/"probe.json",dict(card=device,session_id=prior.name,bf16=True))
            bench.save(folder/"run.json",dict(allocation=binding,guard_sha256="launcher",
                                               c8_external_uuid_admission=False))
            bench.save(folder/"complete.json",dict(status="PASS",hf=str(hf)))
            bench.save(folder/"score"/"report.json",{})
            receipt = dict(identity=dict(identity["models"]["llama"],device=dict(device),python="pinned",transformers="pinned"))
            bench.save(hf/"receipt.json",receipt)
            def find(**updates):
                return resume.find_pass(root,dict(identity,**updates),"llama","whole","new",
                                        dict(suite=str(root)),root,None,root/"rescored")
            with patch.object(bench,"validate_reports") as validate,patch.object(bench,"checkout"), \
                    patch.object(resume,"score_again") as rescore:
                for change in (dict(uuid="different"),dict(controls={}),dict(guard="changed"),
                               dict(card=dict(device,flash_sdp=False)),dict(models={}),dict(packages={})):
                    self.assertIsNone(find(**change))
                validate.assert_not_called()
                rescore.assert_not_called()
                self.assertEqual(find(),folder)
                validate.assert_called_once()
                rescore.assert_called_once()
                rescore.side_effect=ValueError("raw rescoring failed")
                with self.assertRaisesRegex(ValueError,"rescoring"):
                    find()
                receipt["identity"]["device"]["flash_sdp"]=False
                (hf/"receipt.json").write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError,"execution identity"):
                    find()

    def test_scoring_and_timing_have_separate_versioned_directories(self):
        parent = Path("evidence")
        stage = parent/"02_gpu_correctness"/"version"/"uuid"/"session"
        for name in ("03_numerical_diagnosis","05_performance"):
            self.assertEqual(resume.category(stage,name),parent/name/"version"/"uuid"/"session")

    def test_startup_probe_rejects_wrong_session_or_failed_bf16(self):
        binding=dict(session_id="current")
        record=dict(session_id="current",card=dict(torch="test"),bf16=True)
        with TemporaryDirectory() as tmp, patch.object(bench,"check_card") as check:
            for i,change in enumerate((dict(session_id="other"),dict(bf16=False),{})):
                folder=Path(tmp)/str(i)
                folder.mkdir()
                with patch.object(resume.subprocess,"check_output",return_value=json.dumps(dict(record,**change))):
                    if change:
                        with self.assertRaisesRegex(ValueError,"startup"):
                            resume.probe(binding,folder)
                    else:
                        self.assertEqual(resume.probe(binding,folder),record["card"])
            check.assert_called_once_with(binding,record["card"])
