"""CPU-only rehearsal through the real diagnostic worker and campaign control flow."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

from tests import test_practical_diagnostic as fixtures
from tools import practical_bench as bench
from tools import practical_campaign as campaign
from tools import practical_diagnostic as worker
from tools import practical_diagnostic_plan as plan
from tools import practical_launch as launch
from tools import practical_launch_diagnostic as site
from tools import practical_resume as resume
from tools.practical_bench import save, sha, read

UUID, VERSION, SESSION = fixtures.UUID, fixtures.VERSION, fixtures.SESSION
SELECT = launch.select


class WorkerPaths(fixtures.HostOnly):
    def setUp(self):
        super().setUp()
        self.panel = panel = fixtures.PlanAndReplay.panel(self)
        entry = read(panel/"entry.json")
        entry["native"]["workspace_mib"] = 128
        entry["limits"]["gpu_weight_budget_mib"] = 4096
        (panel/"entry.json").write_text(json.dumps(entry))
        contract = dict(read(panel/"contract.json"), entry_sha256=sha(panel/"entry.json"))
        (panel/"contract.json").write_text(json.dumps(contract))
        source = panel.parents[1]
        for name in ("weights.sha256","tokenizer.sha256","long-inputs.json"):
            (source/name).write_text("fixture")
        for model in resume.MODELS:
            dynamic = source/model/"dynamic"
            dynamic.mkdir(parents=True)
            save(dynamic/"entry.json",entry)
        files = {p.relative_to(source).as_posix():sha(p) for p in source.rglob("*") if p.is_file()}
        save(source/"inputs.json",files)
        wheel = self.root/"wheel"
        wheel.write_bytes(b"local wheel")
        self.plan = frozen = fixtures.PlanAndReplay.frozen(self)
        for key in frozen["panels"]:
            frozen["panels"][key].update(minimum_free_disk_bytes=1,checkpoint="checkpoint",
                service=dict(native_phased_decode=dict(planned_writer={"name":"native_cuda_kv"})),
                files={k[len(key)+1:]:v for k, v in files.items() if k.startswith(key+"/")})
        frozen.update(models={"qwen":"Q","llama":"L"},groups=campaign.GROUPS,d1=list(resume.MODELS),
                      paths=dict(inputs=str(source),wheel=str(wheel),c8=str(self.root/"c8")),
                      suite_sha256=sha(source/"inputs.json"),wheel={"sha256":sha(wheel)})
        self.path = path = self.root/"plan.json"
        self.out = out = self.root/"out"
        save(path,frozen)
        window = plan.Window.start(5400,600,dict(authorization={},mode="direct"),{})
        grant = dict(plan=str(path),plan_sha256=sha(path),out=str(out),window=vars(window),
                     order=[list(r) for r in worker.schedule(frozen["cases"])],replay_uuid=None)
        self.binding = dict(session_id=SESSION,uuid=UUID,sm="sm86",minor="2",limits={},diagnostic=grant)
        self.stage = out/VERSION[0]/UUID/SESSION
        self.folder = self.stage/"qwen"/"new"/"long1024"
        self.card = {"gpu_uuid":UUID[4:].replace("-","")}
        self.identity = dict(models=frozen["models"],suite=frozen["suite_sha256"],wheel=sha(wheel),
                             torch="2.4.1+cu121",cuda="12.1",packages={"transformers":"4.51.3"},card=self.card)
        self.calls, self.reviews = [], []
        self.failure = self.bad_stage = self.lost_stage = None
        self.rc = 0
        self.checks = []
        stack = ExitStack()
        self.addCleanup(stack.close)
        def stub(obj, attr, **kw):
            return stack.enter_context(patch.object(obj,attr,**kw))
        stub(worker,"active",return_value=self.binding)
        stub(campaign,"active",return_value=self.binding)
        stub(Path,"cwd",return_value=campaign.ROOT)
        stub(bench,"checkout",return_value=VERSION)
        stub(bench,"check_suite")
        stub(bench,"timing_input",return_value=dict(requests=[dict(input_ids=[1]),dict(input_ids=[1,2])]))
        stub(bench,"check_service_rows")
        stub(launch.time,"sleep")
        stub(signal,"signal")
        stub(signal,"SIGHUP",create=True,new=1)
        stub(campaign,"inspect_card",side_effect=self.inspect)
        stub(campaign,"score_status",side_effect=lambda *a: self.rc)
        stub(resume,"guard_space")
        self.probe = stub(resume,"probe",return_value=self.card)
        stub(resume,"environment",return_value=self.identity)
        self.software = stub(worker,"check_software",return_value={"fixture":True})
        stub(subprocess,"run",side_effect=self.d1)
        stub(subprocess,"Popen",side_effect=self.actor)
        stub(subprocess,"check_output",side_effect=self.git)
        stub(worker,"check_d1_log",side_effect=self.d1_check)
        stub(worker,"rank_receipt",return_value=frozen["panels"]["qwen/long1024"]["service"])
        self.verdict = stub(worker,"validate_case",side_effect=self.verify)
        stack.enter_context(patch.dict(os.environ, {"CASCADE_DIAGNOSTIC_EVIDENCE":"1",
            "CUDA_VISIBLE_DEVICES":UUID,"ALLOCATED_GPU_UUID":UUID,"CASCADE_GPU_AUTHORIZED":"yes"},clear=True))
        stack.enter_context(patch.dict(sys.modules,{"tools.practical_device_evidence":SimpleNamespace(
            validate_device_stage=self.stage_check,validate_device_evidence=self.verify)}))

    def git(self,cmd,**kw):
        self.assertEqual(cmd[0],"git")
        return b"" if cmd[1]=="status" else VERSION[0]

    def inspect(self, *args, **kwargs):
        if self.calls and self.calls[-1] == self.lost_stage:
            raise ValueError("monitor rejected actor")

    def d1(self,cmd,**kw):
        self.assertEqual(cmd[:4],[sys.executable,"-B","-m","tools.soak_dense_release"])
        self.assertIn("--short-diagnostic",cmd)
        self.assertTrue(kw["check"])
        self.assertGreater(kw["timeout"],0)
        log = cmd[cmd.index("--output")+1]
        self.calls.append("d1-"+log.parents[1].name)
        log.write_bytes(b"raw D1 log")
        if self.calls[-1] == self.failure:
            raise subprocess.CalledProcessError(2,cmd)

    def d1_check(self,path,**kwargs):
        return dict(passed=True,sha256=sha(path),session_id=SESSION,uuid=UUID,drains=2,
                    status="D1_SHORT_DIAGNOSTIC_ONLY")

    def actor(self,cmd,**kw):
        name = Path(kw["stdout"].name).stem
        self.calls.append(name)
        self.assertTrue(kw["start_new_session"])
        self.assertEqual(kw["cwd"],campaign.ROOT)
        env = kw["env"]
        if name == "score":
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"-1")
            self.assertFalse(set(env) & {"CASCADE_GPU_AUTHORIZED","ALLOCATED_GPU_UUID",
                                        "CASCADE_DEVICE_BINDING","CASCADE_DIAGNOSTIC_EVIDENCE"})
            rows = self.folder/"score"/"rows.jsonl"
            rows.parent.mkdir()
            rows.write_bytes(b"rows")
            save(rows.parent/"report.json",dict(rows_sha256=sha(rows)))
        else:
            self.assertEqual(env["CASCADE_DIAGNOSTIC_EVIDENCE"],"1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],UUID)
            if name != "smoke":
                (self.folder/name).mkdir()
            if name == "hf":
                save(self.folder/name/"receipt.json",{"fake":True})
                save(self.folder/name/"plan.json",{"fake":True})
            if name in campaign.GROUPS:
                service = dict(writer={"name":"native_cuda_kv"})
                save(self.folder/name/"observed.json",dict(roles={k:dict(entry=service) for k in campaign.GROUPS[name]}))
        code = 2 if name == self.failure else self.rc if name == "score" else 0
        return SimpleNamespace(pid=100+len(self.calls),returncode=code,poll=lambda:code)

    def stage_check(self,folder,*,case,entry):
        self.assertEqual(case,read(self.panel/"case.json"))
        self.assertEqual(entry,read(self.panel/"entry.json"))
        self.reviews.append(folder.name)
        return dict(passed=folder.name!=self.bad_stage,pid=100+len(self.calls),session_id=SESSION,stage=folder.name,
                    card=self.card,commit=VERSION,case_sha256=sha(self.panel/"case.json"),
                    entry_sha256=sha(self.panel/"entry.json"))

    def verify(self,folder,**kw):
        save(folder/"device-review.json",dict(passed=True,status=read(folder/"complete.json")["status"],
             gpu_uuid=UUID, session_id=SESSION, case_id="long1024"))
        return dict(passed=True,status="DIAGNOSTIC_ONLY",session_id=SESSION,report_sha256=sha(folder/"score"/"report.json"),
                    complete_sha256=sha(folder/"complete.json"), rows_sha256=sha(folder/"score"/"rows.jsonl"),
                    device_sha256=sha(folder/"device-review.json"))

    def execute(self):
        return worker.run_bound(self.path, self.out)

    def test_authorized_rehearsal_replays_one_long_case_after_both_drains(self):
        self.assertEqual(self.execute(),0)
        self.assertEqual(self.calls,["d1-llama","d1-qwen","smoke","hf","teacher","s1","s2","free","score"])
        self.assertEqual(self.reviews,["hf","teacher","s1","s2","free"])
        self.assertEqual(read(self.stage/"summary.json")["status"],"COMPLETED")
        self.assertEqual(read(self.stage/"inputs"/"qwen"/"long1024"/"case.json"),read(self.panel/"case.json"))
        plan.require_replay(worker.check_replay_start(self.folder/"replay.json"),self.plan)
        self.verdict.assert_called_once()
        summary = read(self.stage/"summary.json")
        site.verify_closed(self.stage,summary,self.binding)
        events = self.stage/"progress.jsonl"
        original = events.read_bytes()
        with events.open("a") as stream:
            stream.write(json.dumps(dict(event="FAILED"))+"\n")
        with self.assertRaisesRegex(ValueError,"progress"):
            site.verify_closed(self.stage,summary,self.binding)
        events.write_bytes(original)
        (self.folder/"teacher.log").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"actor exit"):
            site.verify_closed(self.stage,summary,self.binding)

    def test_first_missing_stage_prevents_next_group(self):
        self.bad_stage = "teacher"
        with self.assertRaisesRegex(ValueError,"device proof"):
            self.execute()
        self.assertEqual(self.calls[-1],"teacher")
        self.assertEqual(self.reviews,["hf","teacher"])
        self.assertEqual(read(self.stage/"failure.json")["failed"],["qwen","long1024"])
        self.assertTrue((self.folder/"hf-device-review.json").is_file())
        self.assertFalse((self.folder/"complete.json").exists())
        self.verdict.assert_not_called()

    def test_d1_failure_never_creates_a_replay_or_starts_the_reference(self):
        self.failure = "d1-qwen"
        with self.assertRaises(subprocess.CalledProcessError):
            self.execute()
        self.assertEqual(self.calls,["d1-llama","d1-qwen"])
        self.assertEqual(list(self.stage.rglob("replay.json")),[])
        self.assertTrue((self.stage/"qwen"/"d1"/"diagnostic.jsonl").exists())

    def test_failed_reference_keeps_exact_started_command_and_no_success(self):
        self.failure = "hf"
        with self.assertRaisesRegex(ValueError,"hf failed"):
            self.execute()
        plan.require_replay(worker.check_replay_start(self.folder/"replay.json"),self.plan)
        self.assertEqual(self.reviews,[])
        last = json.loads((self.folder/"commands.jsonl").read_text().splitlines()[-1])
        self.assertEqual((last["event"],last["rc"],last["accepted"]),("EXIT",2,False))
        self.assertFalse((self.stage/"summary.json").exists())

    def test_negative_score_keeps_review_and_fails_the_case(self):
        self.rc = 1
        with self.assertRaisesRegex(ValueError,"exited 1"):
            self.execute()
        self.assertEqual(read(self.folder/"device-review.json")["status"],"NUMERICAL_OR_QUALITY_FAILURE")
        self.assertEqual(read(self.stage/"failure.json")["failed"],["qwen","long1024"])

    def test_monitor_failure_after_zero_exit_does_not_accept_stage(self):
        self.lost_stage = "s1"
        with self.assertRaisesRegex(ValueError,"monitor rejected"):
            self.execute()
        self.assertEqual(self.reviews,["hf","teacher"])
        self.assertEqual(self.calls[-1],"s1")
        self.assertFalse((self.folder/"s1-device-review.json").exists())

    def test_invalid_software_and_changed_grant_stop_before_probe(self):
        self.binding["diagnostic"]["order"].pop()
        with self.assertRaisesRegex(ValueError,"order"):
            self.execute()
        self.software.assert_not_called()
        self.binding["diagnostic"]["order"].append(["qwen","long1024"])
        self.software.side_effect = ValueError("wrong package")
        with self.assertRaisesRegex(ValueError,"wrong package"):
            self.execute()
        self.probe.assert_not_called()
        self.assertEqual(self.calls,[])


class Admission(fixtures.HostOnly):
    def test_replay_can_narrow_but_never_expand_authorization(self):
        other = UUID[:-1]+"d"
        devices = {m:dict(name="A",uuid=uid,minor=m) for m,uid in (("1",UUID),("2",other))}
        readings = {m:dict(total=24576,free=24400+int(m),util=0,sm="sm86",compute_mode="Default",pids=[])
                    for m in devices}
        source = dict(mode="direct",sm="sm86",scheduler={"kind":"none"})
        path = self.root/"selection.jsonl"
        with patch.object(launch,"policy",return_value=dict(uuids=[UUID,other])) as policy, \
             patch.object(launch,"sample",return_value=(devices,readings)), patch.object(launch.time,"sleep"):
            self.assertEqual(SELECT(source,self.root,{},path)["uuid"],other)
            self.assertEqual(SELECT(source,self.root,{},path,required_uuid=UUID)["uuid"],UUID)
            policy.return_value = dict(uuids=[other])
            with self.assertRaisesRegex(ValueError,"authorized"):
                SELECT(source,self.root,{},path,required_uuid=UUID)
            policy.return_value = dict(uuids=[UUID,other])
            readings["1"]["pids"] = [1]
            with self.assertRaisesRegex(ValueError,"authorized"):
                SELECT(source,self.root,{},path,required_uuid=UUID)

    def test_version_and_cuda_library_gates_use_metadata_before_any_probe(self):
        from importlib import metadata
        modules = {"torch":SimpleNamespace(__version__="2.4.1+cu121",version=SimpleNamespace(cuda="12.1"))}
        versions = {"torch":"2.4.1","transformers":"4.51.3","nvidia-cuda-cupti-cu12":"12.1.105",
                    "nvidia-cuda-nvrtc-cu12":"12.1.105"}
        def distribution(name):
            if name not in versions:
                raise metadata.PackageNotFoundError(name)
            return SimpleNamespace(version=versions[name],files=list(self.root.glob("lib*.so.12"))
                if name.startswith("nvidia-") else [],locate_file=lambda path:path)
        with patch.object(metadata,"distribution",side_effect=distribution), patch.dict(sys.modules,modules), \
             patch.dict(os.environ,{"CUDA_HOME":str(self.root)},clear=True):
            for name in ("nvrtc","cupti"):
                (self.root/("lib"+name+".so.12")).write_bytes(b"dummy library")
            self.assertEqual(worker.check_software()["cuda"],"12.1")
            for name,value in list(versions.items()):
                versions[name] = "99"
                with self.subTest(name=name), self.assertRaises(ValueError):
                    worker.check_software()
                versions[name] = value
            modules["torch"].version.cuda = "12.4"
            with self.assertRaisesRegex(ValueError,"CUDA build"):
                worker.check_software()
            modules["torch"].version.cuda = "12.1"
            del versions["nvidia-cuda-cupti-cu12"]
            with self.assertRaisesRegex(ValueError,"metadata"):
                worker.check_software()
            save(self.root/"version.json",dict(cuda_cupti=dict(version="12.1.105")))
            (self.root/"lib64").mkdir()
            (self.root/"lib64"/"libcupti.so.12").write_bytes(b"dummy")
            self.assertEqual(worker.check_software()["libraries"]["cupti"]["version"],"12.1.105")

    def test_rank_receipt_rejects_wrong_workspace_writer_and_topology(self):
        provider = dict(layers=32,execution=dict(total_reserved_bytes=100),attention_workspace_bytes=100)
        route = dict(decode=plan.PROFILE,prefill="gather_sdpa_prefill",fallback=False,phase_separated=True,
                     planned_writer=dict(name="native_cuda_kv"),execution=provider["execution"],lm_head="resident")
        budget = dict(gpu_total_bytes=1100,gpu_kv_bytes=200,gpu_weight_bytes=800,
                      host_total_bytes=2500,host_pinned_bytes=400)
        doc = dict(device="cuda",mode="single",checkpoint="weights",weight_mode="pinned_staging",
                   host_arena="pageable",lm_head="resident",slots=2,prefetch_depth=2,safety_margin_mib=1024,
                   scheduler={},kv={},topology=dict(dp=1, pp=1, ep=1, tp=1),native_phased_decode=route,
                   ranks=[dict(rank=0,layers=[0,32],streaming_budget=budget,kv_capacity_bytes=200)])
        def check():
            return plan.rank_receipt(doc,checkpoint="weights",provider=provider)
        self.assertEqual(check()["ranks"][0]["streaming_budget"],budget)
        for obj,key,bad in ((route,"fallback",True),(route,"planned_writer",dict(name="other")),
                            (budget,"gpu_total_bytes",1099),(doc["topology"],"tp",2)):
            with patch.dict(obj,{key:bad}), self.assertRaises(ValueError):
                check()
