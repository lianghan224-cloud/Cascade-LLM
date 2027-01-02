"""Host-only failure injection, no hardware or scheduler commands."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import practical_diagnostic as diagnostic
from tools import practical_diagnostic_plan as plan
from tools import practical_launch as launch
from tools import practical_launch_diagnostic as site
from tools import practical_campaign as campaign
from tools.practical_bench import sha, save, read

UUID = "GPU-12345678-1234-1234-1234-123456789abc"
SESSION = "a"*32
VERSION = ["a"*40, "b"*40]


class HostOnly(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # A missing mock is a test failure, never permission to sample or start a real process.
        for obj, key in ((subprocess, "Popen"), (subprocess, "run"), (subprocess, "check_output"),
                         (launch, "sample"), (launch, "select"), (launch, "policy"),
                         (campaign, "inspect_card")):
            guard = patch.object(obj, key, side_effect=AssertionError("unexpected "+key))
            guard.start()
            self.addCleanup(guard.stop)


class OrderAndTime(HostOnly):
    def exercise(self, *, cases=None, fail=None, kind=False, remaining=lambda: 100000):
        self.calls = []
        def call(model, scene):
            self.calls.append((model, scene))
            if (model, scene) == fail:
                if kind == "throw":
                    raise RuntimeError("stage interrupted")
                return {"passed": kind}
            return {"passed": True}
        return diagnostic.run_suite(self.root, cases or diagnostic.plan_cases(),
            run_d1=lambda m: call(m, "d1"), run_case=call, pair=lambda m: call(m, "pair"),
            remaining=remaining, guard=lambda: None)

    def test_d1_is_mandatory_before_direct_long_or_single_case(self):
        for model in ("llama", "qwen"):
            for scene in ("long512", "long1024", "long2048", "p128", "dynamic", "whole"):
                result = self.exercise(cases=diagnostic.plan_cases(model, scene))
                self.assertEqual(self.calls, [("llama","d1"), ("qwen","d1"), (model,scene)])
                self.assertEqual(result["status"], "COMPLETED")
                self.assertFalse(result["qualification"])
        for model, scene in [("llama",None), (None,"whole"), ("other","dynamic"), ("qwen","../long")]:
            with self.assertRaises(ValueError):
                diagnostic.plan_cases(model, scene)
        for cases in ((), [("llama","whole")]*2, list(reversed(plan.CORE)), [("qwen","d1")]):
            with self.assertRaises(ValueError):
                diagnostic.schedule(cases)

    def test_order_and_paired_hf_before_long(self):
        result = self.exercise()
        self.assertEqual(self.calls, [("llama","d1"), ("qwen","d1"),
            ("llama","whole"), ("llama","p128"), ("llama","pair"),
            ("qwen","whole"), ("qwen","p128"), ("qwen","pair"),
            ("qwen","long1024"), ("llama","long1024"), ("llama","dynamic"), ("qwen","dynamic"),
            ("qwen","long512"), ("qwen","long2048"), ("llama","long2048")])
        self.assertFalse(result["not_run"])

    def test_immediate_stop_and_preserved_error_at_each_stage(self):
        base = self.root
        for i, failure in enumerate((*diagnostic.schedule(diagnostic.plan_cases()), ("llama","pair"))):
            self.root = base/str(i)
            self.root.mkdir()
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                self.exercise(fail=failure)
            self.assertEqual(self.calls[-1], failure)
            record = read(self.root/"failure.json")
            self.assertEqual(record["status"], "FAILED")
            self.assertNotIn(record["failed"], record["not_run"])
            self.assertNotIn(record["failed"], [[r["model"], r["scene"]] for r in record["completed"]])
            logs = [json.loads(line) for line in (self.root/"progress.jsonl").read_text().splitlines()]
            self.assertEqual(logs[-1]["event"], "FAILED")
            self.assertFalse(record["qualification"])

    def test_exception_is_preserved_without_running_next_case(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.exercise(fail=("qwen","long1024"), kind="throw")
        self.assertEqual(self.calls[-1], ("qwen", "long1024"))
        self.assertIn("stage interrupted", read(self.root/"failure.json")["reason"])

    def test_missing_evidence_truthy_numbers_and_empty_budget_fail_closed(self):
        base = self.root
        for i, value in enumerate((None, 1, "ok", [], {})):
            self.root = base/str(i)
            self.root.mkdir()
            with self.assertRaises(ValueError):
                self.exercise(fail=("llama", "d1"), kind=value)
            self.assertEqual(self.calls, [("llama","d1")])
        self.root = base
        result = self.exercise(remaining=lambda: 0)
        self.assertEqual(result["status"], "STOPPED_BUDGET")
        self.assertFalse(self.calls)
        self.assertEqual(result["not_run"][0], ("llama", "d1"))
        with self.assertRaises(ValueError):
            self.exercise(remaining=lambda: float("nan"))

    def test_no_conditional_extension_without_room(self):
        readings = iter([5000]*20+[1])
        result = self.exercise(remaining=lambda:next(readings))
        self.assertEqual(self.calls[-1], ("qwen", "dynamic"))
        self.assertEqual(result["not_run"], list(plan.EXTENSIONS))
        self.assertEqual(result["status"], "STOPPED_BUDGET")
        self.assertFalse((self.root/"failure.json").exists())

    def test_window_uses_shorter_rental_or_scheduler_and_monotonic_clock(self):
        with patch.object(plan.time, "time", return_value=10000) as wall, \
             patch.object(plan.time, "monotonic", return_value=500) as monotonic:
            site_config = dict(mode="slurm", authorization={"expires_at":14100})
            window = plan.Window.start(5400, 600, site_config, {"SLURM_JOB_END_TIME":"12600"})
            self.assertEqual(window.check(), 2000)
            wall.return_value = 9000
            monotonic.return_value = 1800
            self.assertEqual(window.check(), 700)
            wall.return_value = 12000
            with self.assertRaises(TimeoutError):
                window.check()
            with self.assertRaises(TimeoutError):
                plan.Window.start(3600, 600, dict(mode="rental",authorization={"expires_at":12599}), {})
        for seconds, reserve in ((3600,599), (600,600), (900,900), (None,600), (True,600), (3600,False)):
            with self.assertRaises(ValueError):
                plan.check_budget(seconds, reserve)

    def test_deadline_interrupts_a_hung_stage_and_restores_handler(self):
        timer = Mock()
        with patch.object(signal,"ITIMER_REAL",0,create=True), patch.object(signal,"SIGALRM",14,create=True), \
             patch.object(signal,"signal",return_value="old") as handler, \
             patch.object(signal,"getitimer",return_value=(0.,0.),create=True), \
             patch.object(signal,"setitimer",timer,create=True):
            with self.assertRaisesRegex(TimeoutError,"exit reserve"):
                with site.work_time(SimpleNamespace(check=lambda:25)):
                    handler.call_args.args[1]()
            self.assertEqual([c.args for c in timer.call_args_list], [(0,25), (0,0)])
            self.assertEqual(handler.call_args.args, (14,"old"))


class PlanAndReplay(HostOnly):
    def panel(self, length=1024):
        source = self.root/"suite"
        panel = source/"qwen"/("long"+str(length))
        panel.mkdir(parents=True)
        model = self.root/"qwen3"
        model.mkdir()
        save(model/"config.json", dict(model_type="qwen3",vocab_size=10))
        controls = dict(max_active=1,max_batch_size=1,page_count=length//16+1,
                        page_size=16,prefill_chunk_tokens=256)
        save(panel/"entry.json", dict(profile=plan.PROFILE,limits=controls,checkpoint=str(model),
                native=dict(sm="sm86",max_context=length+8,prefill_batch_tokens=256)))
        case = dict(schema="cascade.d2.case.v1",case_id=panel.name,panel="boundary",
            limits=dict(max_active=1,max_batch_requests=1,max_batch_tokens=256,max_context_tokens=length+8,
                        page_count=length//16+1,page_size=16,prefill_chunk_tokens=256),
            requests=[dict(id="r",prompt_ids=[3]*length,forced_ids=[4]*7)])
        save(panel/"case.json", case)
        save(panel/"workload.json", dict(schema="cascade.d3.workload.v1",
            requests=[dict(id="r",input_ids=[3]*length,max_new_tokens=8)]))
        save(panel/"contract.json", dict(schema="cascade.d2.capacity.v1",case_sha256=sha(panel/"case.json"),
            entry_sha256=sha(panel/"entry.json"),mode="fixed_chunks",prefill_peak=1,decode_peak=1))
        return panel

    def test_full_long_prompt_cannot_be_replaced_by_first_chunk(self):
        panel = self.panel()
        ok = plan.check_panel(panel, "qwen", "long1024", "sm86")
        self.assertEqual(len(ok[0]["requests"][0]["prompt_ids"]), 1024)
        case = read(panel/"case.json")
        case["requests"][0]["prompt_ids"] = [3]*256
        (panel/"case.json").write_text(json.dumps(case))
        with self.assertRaisesRegex(ValueError, "unbound"):
            plan.check_panel(panel, "qwen", "long1024", "sm86")
        contract = dict(read(panel/"contract.json"), case_sha256=sha(panel/"case.json"))
        (panel/"contract.json").write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, "entire"):
            plan.check_panel(panel, "qwen", "long1024", "sm86")

    def frozen(self):
        return dict(schema=plan.SCHEMA, profile=plan.PROFILE, qualification=False, version=VERSION,
                    wheel=dict(sha256="wheel"), suite_sha256="suite", sm="sm86",
                    paths=dict(wheel="w", inputs="i", c8="c"), cases=[["qwen","long1024"]],
                    panels={k:dict(files={"case.json":"digest"}, provider="frozen")
                            for k in ("qwen/long1024", "llama/dynamic", "qwen/dynamic")})

    def test_replay_must_have_started_with_matching_model_and_artifacts(self):
        frozen = self.frozen()
        spec = plan.replay_spec(frozen, "qwen", "long1024", dict(uuid=UUID))
        run = self.root/"run.json"
        started = self.root/"hf-start.json"
        replay = self.root/"replay.json"
        save(run, dict(uuid=UUID,session_id=SESSION,allocation=dict(session_id=SESSION,uuid=UUID),
                       action="run",head=VERSION[0],created_ns=100, inputs="suite"))
        command = dict(event="START",stage="hf",at_ns=100,pid=1,
            argv=["python","-B","-m","tools.qualify_release_d2","hf","--case",str(Path("i/qwen/long1024/case.json"))])
        (self.root/"commands.jsonl").write_text(json.dumps(command)+"\n")
        save(started, dict(stage="hf",started_ns=101,pid=1,model="qwen",scene="long1024",
             command_sha256=plan.digest_value(command),
             session_id=SESSION,frozen_sha256=spec["frozen_sha256"]))
        save(replay, dict(spec, started_sha256=sha(started), run_sha256=sha(run)))
        plan.require_replay(diagnostic.check_replay_start(replay), frozen)
        for key in ("suite_sha256","wheel","version","paths","panels"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "replay"):
                plan.require_replay(spec, dict(frozen, **{key:"different"}))
        commands = self.root/"commands.jsonl"
        with commands.open("a") as stream:
            stream.write(json.dumps(dict(command,pid=2))+"\n")
        with self.assertRaisesRegex(ValueError,"exactly one"):
            diagnostic.check_replay_start(replay)
        commands.write_text(json.dumps(command)+"\n")
        for changed in (0, -1, True, 101, 100.0):
            run.write_text(json.dumps(dict(read(run),created_ns=changed)))
            replay.write_text(json.dumps(dict(read(replay),run_sha256=sha(run))))
            with self.subTest(created=changed), self.assertRaisesRegex(ValueError,"HF command"):
                diagnostic.check_replay_start(replay)
        started.write_text("{}")
        with self.assertRaisesRegex(ValueError, "replay"):
            diagnostic.check_replay_start(replay)
        started.unlink()
        with self.assertRaises((ValueError,FileNotFoundError)):
            diagnostic.check_replay_start(replay)

    def test_plan_masks_all_live_bindings_and_never_selects(self):
        frozen = self.frozen()
        source = self.root/"site.json"
        config = dict(mode="direct", wheel_sha256="wheel",suite_sha256="suite", sm="sm86")
        save(source, config)
        parent = dict(CASCADE_GPU_AUTHORIZED="yes",ALLOCATED_GPU_UUID=UUID, CASCADE_DEVICE_BINDING="stale",
                      CASCADE_DEVICE_SHA256="x",CASCADE_DIAGNOSTIC_EVIDENCE="1",CUDA_VISIBLE_DEVICES=UUID)
        def preflight(cmd, **kw):
            env = kw["env"]
            self.assertEqual((env["CUDA_VISIBLE_DEVICES"],env["NVIDIA_VISIBLE_DEVICES"]),("-1","void"))
            self.assertFalse(any(k in env for k in parent if k != "CUDA_VISIBLE_DEVICES"))
            self.assertIn("plan",cmd)
            save(cmd[cmd.index("--plan")+1], frozen)
        with patch.object(subprocess, "run", side_effect=preflight):
            setup, window = site.prepare(phase="diagnostic-plan",config=config,source=source,
                paths=dict(frozen["paths"],out=self.root),version=VERSION,parent=parent,folder=self.root,
                model="qwen",scene="long1024",seconds=3600,reserve=600,replay=None)
        self.assertIsNone(window)
        self.assertEqual(setup["order"], [["llama","d1"], ["qwen","d1"], ["qwen","long1024"]])
        launch.select.assert_not_called()
        self.assertFalse((self.root/"binding.json").exists())

    def test_evidence_switch_is_not_authorization(self):
        env = dict(CASCADE_DIAGNOSTIC_EVIDENCE="1", CASCADE_GPU_AUTHORIZED="yes",
                   ALLOCATED_GPU_UUID=UUID, CUDA_VISIBLE_DEVICES=UUID)
        with patch.dict(os.environ,env,clear=True):
            with self.assertRaisesRegex(ValueError, "authorization"):
                diagnostic.run_bound(self.root/"plan", self.root)
            with self.assertRaisesRegex(ValueError, "authorization"):
                campaign.run_case(SimpleNamespace(action="run"), diagnostic=Mock())
        launch.sample.assert_not_called()
        self.assertFalse(any(self.root.iterdir()))

    def test_missing_or_false_device_reports_stop_an_actor_group(self):
        src=self.panel()
        for passed in (None, False, 1, "ok"):
            module = SimpleNamespace(validate_device_stage=Mock(return_value=dict(passed=passed)))
            with patch.dict(sys.modules, {"tools.practical_device_evidence": module}), \
                    self.assertRaisesRegex(ValueError, "device proof"):
                diagnostic.device_stage(self.root/"teacher",panel=src)
        with patch.dict(sys.modules,{"tools.practical_device_evidence":None}), self.assertRaises(ImportError):
            diagnostic.device_stage(self.root/"s1",panel=src)

    def test_original_site_supervision_and_preservation_on_failure(self):
        window = plan.Window.start(3600, 600, {"authorization":{},"mode":"direct"}, {})
        path = self.root/"plan.json"
        save(path,self.frozen())
        grant = dict(out=str(self.root/"out"),plan=str(path),plan_sha256=sha(path),
                     window=vars(window),replay_uuid=UUID,order=[["llama","d1"]])
        binding = dict(uuid=UUID,session_id=SESSION,diagnostic=grant)
        stage = self.root/"out"/VERSION[0]/UUID/SESSION
        stage.mkdir(parents=True)
        marker = stage/"partial.pt"
        marker.write_bytes(b"raw partial evidence")
        prior = sha(marker)
        failed, folder = self.root/"failed", self.root/"env"
        failed.mkdir()
        folder.mkdir()
        supervise = Mock(side_effect=RuntimeError("interrupted"))
        with patch.object(site,"work_time") as watch, self.assertRaisesRegex(RuntimeError,"interrupted"):
            site.run(supervise, {}, path, {}, {}, binding, folder, VERSION)
        watch.assert_called_once()
        self.assertEqual(supervise.call_args.args[-1], "diagnostic")
        self.assertEqual(supervise.call_args.args[4]["CASCADE_DIAGNOSTIC_EVIDENCE"], "1")
        site.preserve(folder,failed,VERSION,binding)
        record = read(failed/"preserved.json")
        self.assertEqual(record["files"][str(marker)]["sha256"], prior)
        self.assertEqual(sha(marker), prior)
        self.assertFalse((folder/"diagnostic-completed.json").exists())
        binding["diagnostic"]["replay_uuid"] = "foreign-card"
        with self.assertRaisesRegex(ValueError, "replay device"):
            site.run(supervise, {}, path, {}, {}, binding, folder, VERSION)
        supervise.assert_called_once()

class EvidenceChecks(HostOnly):
    def test_d1_joins_two_drains_and_rejects_error_events_or_changed_hardware(self):
        workload = dict(requests=[dict(id="r1",max_new_tokens=3),dict(id="r2",max_new_tokens=3)])
        cfg = dict(native=dict(sm="sm86"), checkpoint_sha256="checkpoint",
                   paths=dict(writer="native_cuda_kv",executor="executor"), controls={},
                   service=dict(native_phased_decode=dict(planned_writer=dict(name="native_cuda_kv"))),
                   provider=dict(geometry=[32,8,128],layers=32,execution={"compact_output":True}))
        entry = dict(device="cuda:0", profile=plan.PROFILE, checkpoint_sha256="checkpoint", native=cfg["native"],
            phase_providers=dict(prefill="gather_sdpa_prefill",decode=plan.PROFILE),
            writer=dict(name="native_cuda_kv"), configured_limits={}, executor="executor", production_admitted=False)
        entry["plan_sha256"] = plan.digest_value(entry)
        runtime = dict(device_type="cuda",card=dict(uuid=UUID))
        source = dict(git=VERSION,dirty=[],source_sha256="zip",driver_sha256="source")
        def drain(owners):
            receipt = dict(owners=owners, completed_layer_events=320,
                setup=dict(**cfg["provider"],session_id=SESSION,runtime_digest=plan.digest_value(runtime)),
                dispatch=dict(fallback_calls=0,reference_fallback_calls=0))
            return dict(event="drain",snapshot=dict(route_evidence=receipt,
                        run_identity=dict(source=source,entry=entry,hardware=runtime["card"])))
        def wave(cut):
            reqs=[["r1",1,"finished",[2,3,4]],["r2",2,"finished",[4,5,6]]]
            if cut:
                reqs.append(reqs[0])
                reqs[0]=["r1",3,"cancelled",[2]]
            return dict(event="wave",cut=cut,requests=reqs)
        a,b = drain(7),drain(12)
        data = [dict(event="identity",workload=workload,entry=entry,runtime=runtime,**source),
            dict(event="aten_sample",phase="prefill"),dict(event="aten_sample",phase="decode"),
            dict(event="isolated_serial_reference",tokens={"r1":[2,3,4],"r2":[4,5,6]}),
            wave(True),wave(False),dict(event="warmup_complete"),a,wave(True),wave(False),b,
            dict(event="finished",status="D1_SHORT_DIAGNOSTIC_ONLY",drains=[a["snapshot"],b["snapshot"]],
                counters=dict(submitted=5,finished=4,cancelled=1,failed=0,replacements=1,cross_page=1,mixed_lengths=1))]
        path = self.root/"d1.jsonl"
        def check(rows):
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            return diagnostic.check_d1_log(path,binding=dict(session_id=SESSION,uuid=UUID,sm="sm86"),
                                           version=VERSION,panel=cfg,spec=workload)
        validate, physical = Mock(), Mock()
        with patch.dict(sys.modules,{"layer_streaming.resource_accounting": SimpleNamespace(_check_drain_samples=validate),
                                     "tools.soak_route_proof":SimpleNamespace(verify_work=physical)}):
            self.assertTrue(check(data)["passed"])
            validate.assert_called_once()
            self.assertEqual(physical.call_count,2)
            for change in (data[:-1],data[1:],data+[dict(event="error")],data[:-1]+[dict(event="error"),data[-1]],
                           data[:7]+data[8:],data[:1]+data[2:]):
                with self.assertRaises(ValueError):
                    check(change)
            for key,value in (("owners",13),("completed_layer_events",0)):
                rows = copy.deepcopy(data)
                rows[-2]["snapshot"]["route_evidence"][key] = value
                with self.assertRaises(ValueError):
                    check(rows)
            fake = copy.deepcopy(data)
            fake[0]["runtime"]["card"]["uuid"] = "foreign"
            with self.assertRaises(ValueError):
                check(fake)
            validate.side_effect = ValueError("retained slot")
            with self.assertRaisesRegex(ValueError,"retained slot"):
                check(data)

    def test_same_device_roles_version_stage_pids_and_execution_path_are_all_bound(self):
        folder = self.root/"captures"
        panel = self.root/"suite"/"qwen"/"long1024"
        panel.mkdir(parents=True)
        save(panel/"case.json",dict(case_id="long1024"))
        save(panel/"entry.json",dict(native={"sm":"sm86"},checkpoint_sha256="checkpoint"))
        binding = dict(session_id=SESSION,uuid=UUID,policy_sha256="site")
        identity = dict(card=dict(uuid=UUID),version=VERSION,guard="guard",policy_sha256="site",python="py",
                        packages=dict(transformers="4.51.3"),uuid=UUID,models=dict(qwen=dict(checkpoint="weights")),
                        suite="suite", wheel="wheel")
        files = {}
        service = dict(runtime="layer_streaming.mixed_runtime.MixedDtypeRuntime",
            executor="layer_streaming.qwen3.Qwen3DecodeExecutor",writer=dict(name="native_cuda_kv"), device="cuda:0",
            dtype="torch.bfloat16",native=dict(sm="sm86"), production_admitted=False,
            phase_providers=dict(prefill="gather_sdpa_prefill",decode=plan.PROFILE))
        actors = dict(smoke=10,hf=11,score=16)
        captures = {}
        for i,(group,roles) in enumerate(campaign.GROUPS.items(),12):
            actors[group] = i
            files[group+"/observed.json"] = dict(roles={r:dict(entry=service) for r in roles},pid=i,
                session_id=SESSION,policy_sha256="site",started_ns=i*10,ended_ns=i*10+3)
            for role in roles:
                captures[role] = dict(path=str(folder/group/(role+".pt")))
        files.update({"run.json":dict(allocation=binding,guard_sha256="guard",c8_external_uuid_admission=False),
                      "complete.json":dict(hf=str(folder/"hf"),actors=actors,status="PASS"),
                      "score/report.json":dict(card=identity["card"],captures=captures,checkpoint="checkpoint",rows_sha256="rows"),
                      "hf/receipt.json":dict(pid=11,started_ns=100,ended_ns=110,identity=dict(checkpoint="weights",
                          python="py",transformers="4.51.3",source=dict(tree=VERSION[1])))})
        for name, doc in files.items():
            dst=folder/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            save(dst,doc)
        def check():
            return diagnostic.validate_case(folder,panel=panel,identity=identity,binding=binding,
                                            model="qwen",scene="long1024")
        validator = Mock(return_value={"passed":True})
        with patch.dict(sys.modules,{"tools.practical_device_evidence":SimpleNamespace(validate_device_evidence=validator)}), \
             patch.object(diagnostic.bench,"validate_reports",return_value=identity["card"]) as scores:
            for name,k,v in (("run.json","allocation",{}),("hf/receipt.json","pid",13),
                             ("teacher/observed.json","session_id","elsewhere"), ("s1/observed.json","started_ns",101),
                             ("s2/observed.json","pid",13),("complete.json","hf","borrowed"),
                             ("score/report.json","card",{}),
                             ("free/observed.json","roles",{r:{"entry":dict(service,device="cpu")}
                                                          for r in campaign.GROUPS["free"]})):
                path=folder/name
                path.write_text(json.dumps(dict(files[name], **{k:v})))
                with self.subTest(name=name),self.assertRaises(ValueError):
                    check()
                path.write_text(json.dumps(files[name]))
            scores.assert_not_called()
            validator.return_value = {"passed":1}
            with self.assertRaisesRegex(ValueError,"device evidence"):
                check()
            validator.return_value = {"passed":True, "status":"PASS"}
            self.assertTrue(check()["passed"])
            self.assertEqual(scores.call_args.kwargs, {"single":"long1024"})

    def test_unavailable_preflight_proof_and_disallowed_mode_never_start_a_campaign(self):
        with patch.object(diagnostic, "active", return_value={}), self.assertRaisesRegex(ValueError,"site-supervised"):
            diagnostic.run_bound(self.root/"plan", self.root)
        with patch.object(campaign,"active",return_value={"diagnostic":True}), \
             patch.dict(os.environ, {"CASCADE_DIAGNOSTIC_EVIDENCE":"1"}), self.assertRaisesRegex(ValueError,"unbound"):
            campaign.run_case(SimpleNamespace(action="baseline"), diagnostic=Mock())
        campaign.inspect_card.assert_not_called()
