"""CPU-only site, time, resume, full denominator and replay guards."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
import json
import os
import shutil

from deployment.l40s import kit
from tools import t07_campaign as campaign
from tools import t07_campaign_plan as planning
from tools import t07_campaign_review as replay
from tools.practical_campaign import save, load, digest
from tools.practical_diagnostic_plan import Window, G2, plan_cases
from tools.t07_scenes import CASES, ROLES
from tools.t07_selection import FUSIONS, digest as fingerprint


def arguments(**change):
    opts=dict(matrix="g5",action="run",arm="D",large=False,large_plus=False,
              replay=None,model=None,scene=None,seconds=7200,fusion="qkv+gate_up")
    return SimpleNamespace(**dict(opts,**change))


def config():
    spec=kit.g5_request(arguments())
    return dict(matrix="g5",mode="rental",sm="sm89",gpu_name="NVIDIA L40S",compute_compare=True,
                run_large=False,g5=spec,fusion="qkv+gate_up",authorization=dict(target="l40s",g5=deepcopy(spec)))


def plan():
    panels={}
    for m,s in CASES:
        panels[m+"/"+s]=dict(requests=2,model=m,scene=s,evidence_bytes=planning.GIB,
                               gpu_extra_bytes=planning.GIB,estimate_seconds=planning._estimate(s),
                               gemm=dict.fromkeys(ROLES,"proof"),service=dict(ranks=[dict(
                                   streaming_budget=dict(gpu_total_bytes=1))]))
        if s=="p128":
            p=panels[m+"/"+s]
            p["prefetch_zero"]=dict(service=p["service"])
    software=dict(torch="2.4.1+cu121",cuda="12.1",python="test",
                  packages=dict(torch="2.4.1",transformers="4.51.3"),
                  libraries={k:dict(version="12.1",source="fixture",sha256="f"*64,path=str(Path.cwd()/k))
                             for k in ("cupti","nvrtc")})
    return dict(schema=planning.SCHEMA,qualification=False,selected=config()["g5"],panels=panels,
                software=software,
                denominator=dict(cases=30,requests=60,formal_roles=180,hf=30,
                                 service_panels=2,performance_panels=2),
                order=[list(k) for k in CASES],roles=list(ROLES))


def receipt(m,s,session,sha):
    row=dict(model=m,scene=s,session_id=session,plan_sha256=sha,requests=2,
             physical=dict.fromkeys(ROLES,"physical"),
             by_role={k:dict(prefill=3,decode=4) for k in ROLES},
             ordinary=dict.fromkeys(replay.actions(s)[1:],"verified"))
    if s in replay.PAIR:
        row["paired"]={"rows":1}
    return row


class Selection(TestCase):
    def test_no_g5_sweep_and_no_oversize_or_partial_activation(self):
        self.assertEqual(kit.g5_request(arguments(fusion="all"))["fusions"],list(FUSIONS))
        self.assertEqual(kit.g5_request(arguments(fusion="gate_up+qkv"))["fusions"],["qkv","gate_up"])
        for changes in (dict(arm=None),dict(arm="A"),dict(fusion="sweep"),dict(fusion="qkv+qkv"),
                        dict(large=True),dict(large_plus=True),dict(seconds=600),dict(model="qwen"),
                        dict(scene="whole"),dict(replay="a previous diagnostic"),dict(matrix="full")):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                kit.g5_request(arguments(**changes))
        for arm in "ABCD":
            self.assertEqual(kit.g5_request(arguments(arm=arm,fusion=None))["arm"],arm)

    def test_permit_exactly_binds_arm_depth_fusions_and_time(self):
        cfg=config()
        self.assertEqual(planning.request(cfg,live=True),cfg["g5"])
        for key,other in (("fusions",["gate_up"]),("prefetch_depth",0),("resident_prefix_layers",False),
                          ("seconds",7201),("arm","C")):
            bad=deepcopy(cfg)
            bad["authorization"]["g5"][key]=other
            with self.subTest(key=key),self.assertRaises(ValueError):
                planning.request(bad,live=True)
        for k,v in (("run_large",True),("run_large_plus",True),("mode","direct"),("sm","sm80"),
                    ("compute_compare",False),("fusion","sweep")):
            with self.subTest(key=k),self.assertRaises(ValueError):
                planning.request(dict(cfg,**{k:v}),live=False)

    def test_g5_preflight_never_admits_a_subset(self):
        self.assertEqual(plan_cases(matrix="g5"),G2)
        with self.assertRaises(ValueError):
            plan_cases("llama","dynamic","g5")
        with self.assertRaises(ValueError):
            campaign.authorized(panel=Path("x"),formal=Path("y"),out=Path("z"),action="formal")

    def test_masked_preflight_strips_privileges(self):
        old={k:"stale" for k in ("CASCADE_GPU_AUTHORIZED","ALLOCATED_GPU_UUID","CASCADE_DEVICE_BINDING",
                                   "CASCADE_DEVICE_SHA256","CASCADE_G5_AUTHORIZED","CASCADE_DIAGNOSTIC_EVIDENCE")}
        cpu=planning.masked(old)
        self.assertFalse(cpu.keys()&old.keys())
        self.assertEqual((cpu["CUDA_VISIBLE_DEVICES"],cpu["NVIDIA_VISIBLE_DEVICES"]),("-1","void"))
        with mock.patch.dict("sys.modules",torch=SimpleNamespace(__version__="2.4.1+cpu",
                             version=SimpleNamespace(cuda=None))), \
                mock.patch("importlib.metadata.version",side_effect=["2.4.1+cpu","4.51.3"]):
            record=planning.software(live=False)
            self.assertTrue(record["cpu_plan_only"])
            with self.assertRaisesRegex(ValueError,"CUDA 12.1"):
                planning.cuda_software(record)
        with mock.patch("tools.practical_diagnostic.check_software",return_value=record):
            with self.assertRaisesRegex(ValueError,"CUDA 12.1"):
                planning.software(live=True)
        original=plan()["software"]
        self.assertEqual(planning.cuda_software(original),original)
        original["libraries"]["nvrtc"]["version"]="12.4"
        with self.assertRaisesRegex(ValueError,"CUDA 12.1"):
            planning.cuda_software(original)

    def test_budget_includes_all_panels_and_both_extra_prefetch_plans(self):
        from tools import l40s_rental as rental
        cfg,doc=config(),plan()
        ranks,disk=planning.allowances(cfg,doc)
        self.assertEqual(len(ranks),32)
        self.assertEqual(disk,30*planning.GIB)
        self.assertTrue(all(rank["gpu_total_bytes"]==1+planning.GIB for rank in ranks))
        for panel in doc["panels"].values():
            panel["service"]["ranks"][0]["streaming_budget"].update(
                host_pinned_bytes=planning.GIB,host_total_bytes=20*planning.GIB)
        cfg.update(limits={"min_free_mib":2048,"min_start_free_mib":43008})
        cfg["authorization"]["host_memory_mib"]=None
        controls=dict(sm="sm89",panels={"p":dict(doc["panels"]["llama/p128"],minimum_free_disk_bytes=1)})
        needs=rental.requirements(cfg,controls,g5=doc)
        self.assertEqual(needs["min_disk_free"],94*planning.GIB)
        self.assertEqual(needs["min_available"],36*planning.GIB)
        with self.assertRaisesRegex(ValueError,"rental host memory grant"):
            rental.ready(cfg,Path("."),controls)
        cfg["authorization"]["host_memory_mib"]=1024
        with self.assertRaisesRegex(ValueError,"G5 host grant"):
            rental.requirements(cfg,controls,g5=doc)
        for k in ("prefetch_zero","gemm","gpu_extra_bytes"):
            changed=deepcopy(doc)
            if k=="prefetch_zero":
                del changed["panels"]["qwen/p128"][k]
            else:
                changed["panels"]["qwen/p128"][k]=0 if k=="gpu_extra_bytes" else {}
            with self.subTest(k=k),self.assertRaises(ValueError):
                planning.allowances(cfg,changed)


class Session(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.stage=self.root/"04_g5"/("a"*32)
        self.stage.mkdir(parents=True)
        self.folder=replay.directory(self.stage)
        self.folder.mkdir(parents=True)
        self.site=self.folder/"g5-site.json"
        self.plan=plan()
        self.cfg=config()
        self.window=Window.start(7200,600,self.cfg,{})
        self.binding=dict(uuid="fixture",session_id=self.stage.name,mode="rental",sm="sm89",name="NVIDIA L40S",
                          authorization=dict(self.cfg["authorization"],uuids=["fixture"]),
                          diagnostic=dict(window=asdict(self.window)))
        save(self.site,self.cfg)
        self.binding["policy_sha256"]=digest(self.site)
        self.plan.update(version=["head","tree"],wheel=str(self.site),wheel_sha256=digest(self.site),
                         suite_sha256="test")
        self.plan["panels"]["llama/dynamic"]["files"]={}
        save(self.folder/"g5-plan.json",self.plan)
        self.sha=digest(self.folder/"g5-plan.json")
        self.binding["g5"]=dict(self.cfg["g5"],plan=str(self.folder/"g5-plan.json"),plan_sha256=self.sha,
                                out=str(self.stage),resume_sha256=None)
        save(self.folder/"binding.json",self.binding)
        self.identity={"model":"frozen"}
        self.header=dict(identity=self.identity,plan_sha256=self.sha,binding_sha256=digest(self.folder/"binding.json"))

    def test_action_lease_pins_location_manifest_and_step(self):
        args=replay.args_for(self.stage,"llama","dynamic","formal")
        save(self.stage/"prerequisites.json",self.header)
        step=self.folder/"g5-live.json"
        save(step,campaign._step(self.binding,"llama","dynamic","formal"))
        env=dict(CASCADE_DEVICE_BINDING=str(self.folder/"binding.json"),
                 CASCADE_G5_AUTHORIZED=digest(step),CASCADE_DIAGNOSTIC_EVIDENCE="1")
        with mock.patch.dict(os.environ,env,clear=True),mock.patch.object(campaign,"active",return_value=self.binding), \
                mock.patch.object(campaign,"ROOT",Path.cwd()), \
                mock.patch.object(campaign,"checkout",return_value=self.plan["version"]), \
                mock.patch.object(campaign,"check_suite"):
            self.assertEqual(campaign.authorized(**args,action="formal"),(self.binding,self.plan))
            for bad in (dict(args,out=self.stage),dict(args,panel=self.root),dict(args,formal=self.root)):
                with self.assertRaises(ValueError):
                    campaign.authorized(**bad,action="formal")
            with self.assertRaises(ValueError):
                campaign.authorized(**args,action="perf")
            step.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                campaign.authorized(**args,action="formal")

    def test_no_diagnostic_or_partial_counts_as_formal(self):
        rows=[receipt(m,s,self.stage.name,self.sha) for m,s in CASES]
        def decision(r,status="PASS"):
            return replay.summary(self.stage,self.plan,self.binding,self.identity,r,status)
        got=decision(rows)
        self.assertEqual(got["actual"],got["expected"])
        self.assertEqual(got["counts"]["serial2"],{"prefill":90,"decode":120})
        self.assertTrue(got["qualification"])
        self.assertFalse(got["production_admitted"])
        self.assertFalse(decision(rows[:-1],"STOPPED_BUDGET")["qualification"])
        for wrong in (rows[:-1],rows+[rows[0]],rows[::-1]):
            with self.assertRaises(ValueError):
                decision(wrong)
        for attr,value in (("by_role",{}),("physical",{}),("requests",1),("plan_sha256","old")):
            bad=deepcopy(rows)
            bad[0][attr]=value
            with self.subTest(attr=attr),self.assertRaises(ValueError):
                decision(bad)
        for s in ("p128","whole","reorder7"):
            bad=deepcopy(rows)
            item=bad[CASES.index(("llama",s))]
            item.pop("paired",None)
            item["ordinary"]={}
            with self.subTest(scene=s),self.assertRaises(ValueError):
                decision(bad)

    def test_partial_resume_needs_exact_raw_files_and_identity(self):
        prior=self.stage.parent/("b"*32)
        root=prior/"llama"/"dynamic"
        root.mkdir(parents=True)
        replay.directory(prior).mkdir()
        (prior/"verified").mkdir()
        (self.stage/"verified").mkdir()
        save(root/"payload.json",{"x":1})
        row=receipt("llama","dynamic",prior.name,self.sha)
        row["sha256"]=fingerprint(replay.files(root))
        campaign._seal(prior,0,row)
        prior_summary=replay.summary(prior,self.plan,self.binding,self.identity,[row],"STOPPED_BUDGET")
        save(self.folder/"resume.json",prior_summary)
        g=dict(self.binding["g5"],resume_sha256=digest(self.folder/"resume.json"))
        with self.assertRaises(ValueError):
            campaign._reuse(self.stage,g,{"model":"changed"},self.plan)
        self.assertEqual(campaign._reuse(self.stage,g,self.identity,self.plan),[row])
        (root/"payload.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            campaign._reuse(self.stage,g,self.identity,self.plan)

    def _prefix(self,letter,prior=None):
        """One real journal/receipt pair after a possible declared prefix."""
        stage=self.stage.parent/(letter*32)
        (stage/"verified").mkdir(parents=True)
        folder=replay.directory(stage)
        folder.mkdir(exist_ok=True)
        binding=deepcopy(self.binding)
        binding["session_id"]=stage.name
        rows=[] if prior is None else list(prior["completed"])
        if prior:
            save(folder/"resume.json",prior)
            binding["g5"]["resume_sha256"]=digest(folder/"resume.json")
        for i,row in enumerate(rows):
            campaign._seal(stage,i,row)
        i=len(rows)
        model,scene=CASES[i]
        rows.append(receipt(model,scene,stage.name,self.sha))
        path=replay.certificate(stage,i)
        campaign._seal(stage,i,rows[-1])
        name=replay.label(model,scene,"formal")
        save(folder/(name+"-launch.json"),dict(start=2))
        save(folder/(name+"-drain.json"),dict(at=3))
        event=dict(model=model,scene=scene,index=i)
        (stage/"progress.jsonl").write_text(
            json.dumps(dict(event,event="START",at_ns=10**9))+"\n"+
            json.dumps(dict(event,event="VERIFIED",at_ns=4*10**9,receipt_sha256=digest(path)))+"\n")
        summary=replay.summary(stage,self.plan,binding,self.identity,rows,"STOPPED_BUDGET")
        save(stage/"summary.json",summary)
        self.headers[stage]=(binding,self.plan,self.identity)
        return stage,summary

    def _chain(self):
        self.headers={}
        header=mock.patch.object(replay,"_header",side_effect=self.headers.__getitem__)
        actor=mock.patch.object(replay,"original",side_effect=lambda stage,m,s,*a,**kw:
                                receipt(m,s,stage.name,self.sha))
        header.start()
        self.addCleanup(header.stop)
        self.observations=actor.start()
        self.addCleanup(actor.stop)
        a,self.first=self._prefix("a")
        b,self.middle=self._prefix("b",self.first)
        c,self.last=self._prefix("c",self.middle)
        return a,b,c

    def test_chain_replays_original_actors_once_and_checks_each_source_progress(self):
        a,b,c=self._chain()
        self.assertEqual(replay.review(c,allow_partial=True),self.last)
        self.assertEqual([x.args[0] for x in self.observations.call_args_list],[a,b,c])
        for stage in (a,b,c):
            progress=stage/"progress.jsonl"
            raw=progress.read_bytes()
            progress.write_bytes(raw.replace(b"VERIFIED",b"FAILED"))
            with self.subTest(stage=stage.name),self.assertRaisesRegex(ValueError,"progress"):
                replay.review(c,allow_partial=True)
            progress.write_bytes(raw)

    def test_resume_rejects_undeclared_or_modified_sources_and_cycles(self):
        a,b,c=self._chain()
        grant=self.headers[c][0]["g5"]
        path=replay.directory(c)/"resume.json"
        raw=path.read_bytes()
        path.write_bytes(raw+b" ")
        with self.assertRaisesRegex(ValueError,"altered"):
            replay.review(c,allow_partial=True)
        path.unlink()
        grant["resume_sha256"]=None
        with self.assertRaisesRegex(ValueError,"undeclared"):
            replay.review(c,allow_partial=True)
        save(path,self.first)
        grant["resume_sha256"]=digest(path)
        with self.assertRaisesRegex(ValueError,"undeclared"):
            replay.review(c,allow_partial=True)
        path.write_bytes(raw)
        grant["resume_sha256"]=digest(path)
        first=replay.directory(a)/"resume.json"
        save(first,self.last)
        self.headers[a][0]["g5"]["resume_sha256"]=digest(first)
        with self.assertRaisesRegex(ValueError,"cyclic"):
            replay.review(c,allow_partial=True)

    def test_resume_requires_exact_source_summary_and_all_declared_receipts(self):
        a,b,c=self._chain()
        grant=self.headers[c][0]["g5"]
        path=replay.directory(c)/"resume.json"
        raw=path.read_bytes()
        full=[receipt(m,s,b.name,self.sha) for m,s in CASES]
        for change in (dict(status="PASS"),dict(completed=full),dict(completed=[]),
                       dict(actual={}),dict(identity_sha256="a"*64)):
            path.write_text(json.dumps(dict(self.middle,**change)))
            grant["resume_sha256"]=digest(path)
            with self.subTest(changed=list(change)),self.assertRaises(ValueError):
                replay.review(c,allow_partial=True)
        path.write_bytes(raw)
        grant["resume_sha256"]=digest(path)
        replay.certificate(c,1).unlink()
        with self.assertRaisesRegex(ValueError,"declared G5 prefix"):
            replay.review(c,allow_partial=True)

    def test_command_arguments_and_actor_times_must_match_real_launch(self):
        paths=replay.args_for(self.stage,"llama","dynamic","formal")
        panel,formal=paths["panel"],paths["formal"]
        panel.mkdir(parents=True)
        formal.mkdir(parents=True)
        save(panel/"entry.json",dict(checkpoint="fixed",native=dict(sm="sm89",workspace_mib=12),
                                    limits=dict(gpu_weight_budget_mib=20)))
        save(panel/"case.json",{})
        py=str(self.root/"installed-python")
        args=replay._expected_commands(formal,panel,self.plan,py)
        acts={k:i+17 for i,k in enumerate(args)}
        save(formal/"run.json",dict(created_ns=10))
        save(formal/"complete.json",dict(actors=acts,finished_ns=100))
        records=[]
        for i,(name,cmd) in enumerate(args.items()):
            start=20+i*10
            log=formal/(name+".log")
            log.write_text(name)
            meta=dict(pid=acts[name],stage=name)
            records.extend([dict(meta,event="START",argv=cmd,at_ns=start),
                            dict(meta,event="EXIT",rc=0,accepted=True,at_ns=start+9,log_sha256=digest(log))])
            if name in ("hf",*replay.GROUPS):
                dest=formal/name
                dest.mkdir()
                save(dest/("receipt.json" if name=="hf" else "observed.json"),
                     dict(pid=acts[name],started_ns=start+2,ended_ns=start+6))
                save(formal/(name+"-device-review.json"),dict(meta,passed=True,session_id=self.stage.name,
                     commit=self.plan["version"],entry_sha256=digest(panel/"entry.json"),
                     case_sha256=digest(panel/"case.json")))
        save(formal/"hf"/"plan.json",{})
        expected=self.plan["panels"]["llama/dynamic"]
        expected.update(checkpoint="fixed",provider={})
        def check(rows):
            (formal/"commands.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            with mock.patch.object(replay,"rank_receipt",return_value=expected["service"]):
                replay._commands(formal,panel,self.plan,self.binding,py)
        check(records)
        for i in range(0,len(records),2):
            bad=deepcopy(records)
            bad[i]["argv"]=[]
            with self.subTest(actor=bad[i]["stage"]),self.assertRaisesRegex(ValueError,"G5 actor"):
                check(bad)
        for i,t in ((0,9),(-1,101),(2,33),(5,45)):
            bad=deepcopy(records)
            bad[i]["at_ns"]=t
            with self.subTest(i=i),self.assertRaises(ValueError):
                check(bad)

    def test_empty_actor_cannot_be_rebranded_as_g5(self):
        (self.stage/"verified").mkdir()
        row=receipt("llama","dynamic",self.stage.name,self.sha)
        campaign._seal(self.stage,0,row)
        with mock.patch.object(replay,"_header",return_value=(self.binding,self.plan,self.identity)), \
                mock.patch.object(replay,"original",return_value=dict(row,requests=99)):
            with self.assertRaises(ValueError):
                replay.review(self.stage,allow_partial=True)

    def test_out_of_order_or_omitted_receipt_cannot_resume(self):
        (self.stage/"verified").mkdir()
        campaign._seal(self.stage,1,receipt("qwen","dynamic",self.stage.name,self.sha))
        with mock.patch.object(replay,"_header",return_value=(self.binding,self.plan,self.identity)):
            with self.assertRaises(ValueError):
                replay.review(self.stage,allow_partial=True)

    def test_formal_failure_prevents_next_panel_and_preserves_failure(self):
        # Mock all external work. The controller itself must stop after the negative decision.
        with mock.patch.object(campaign,"prerequisites",return_value=self.header), \
                mock.patch.object(campaign,"work_time",return_value=mock.MagicMock()), \
                mock.patch.object(shutil,"disk_usage",return_value=SimpleNamespace(free=100*planning.GIB)), \
                mock.patch.object(campaign,"_workers",side_effect=ValueError("negative score")) as workers:
            with self.assertRaisesRegex(ValueError,"negative score"):
                campaign.run(None,self.cfg,self.site,{}, {},self.binding,self.folder,self.window)
        workers.assert_called_once()
        self.assertEqual(load(self.stage/"failure.json")["current"],list(CASES[0]))
        result=load(self.stage/"summary.json")
        self.assertEqual(result["status"],"FAILED")
        self.assertFalse(result["qualification"])
        self.assertEqual(result["actual"]["cases"],0)
        self.assertEqual(result["not_run"],self.plan["order"])

    def test_complete_ordered_controller_and_altered_progress(self):
        # Exercise the real controller, ledger and closure. Replace device and tensor actors only.
        ticks=iter(range(1,4*len(CASES)+1))
        clock=SimpleNamespace(time_ns=lambda: next(ticks)*10**9)
        def actors(*args):
            m,s=args[-2:]
            root=self.stage/m/s
            root.mkdir(parents=True)
            save(root/"record.json",[m,s])
            start=clock.time_ns()/1e9
            save(self.folder/(replay.label(m,s,"formal")+"-launch.json"),dict(start=start))
            save(self.folder/(replay.label(m,s,replay.actions(s)[-1])+"-drain.json"),dict(at=clock.time_ns()/1e9))
        def record(stage,m,s,*args,**kwargs):
            row=receipt(m,s,stage.name,self.sha)
            row["sha256"]=fingerprint(replay.files(stage/m/s))
            return row
        with mock.patch.object(campaign,"prerequisites",return_value=self.header), \
                mock.patch.object(campaign,"work_time",return_value=mock.MagicMock()), \
                mock.patch.object(shutil,"disk_usage",return_value=SimpleNamespace(free=100*planning.GIB)), \
                mock.patch("tools.practical_diagnostic.time",clock), mock.patch.object(campaign,"_workers",side_effect=actors) as workers, \
                mock.patch.object(campaign,"checkout",return_value=self.plan["version"]), \
                mock.patch.object(campaign,"check_suite"),mock.patch.object(campaign,"pair"), \
                mock.patch.object(campaign,"original",side_effect=record):
            campaign.run(None,self.cfg,self.site,{}, {},self.binding,self.folder,self.window)
        self.assertEqual([c.args[-2:] for c in workers.call_args_list],list(CASES))
        result=load(self.stage/"summary.json")
        self.assertTrue(result["qualification"])
        self.assertEqual(result["actual"],self.plan["denominator"])
        with mock.patch.object(replay,"_header",return_value=(self.binding,self.plan,self.identity)), \
                mock.patch.object(replay,"original",side_effect=record),mock.patch.object(replay,"pair"):
            self.assertEqual(replay.review(self.stage),result)
            journal=self.stage/"progress.jsonl"
            journal.write_bytes(journal.read_bytes().replace(b"VERIFIED",b"FAILED",1))
            with self.assertRaisesRegex(ValueError,"progress"):
                replay.review(self.stage)

    def test_budget_stop_keeps_cleanup_reserve(self):
        with mock.patch.object(campaign,"prerequisites",return_value=self.header), \
                mock.patch.object(campaign,"work_time",return_value=mock.MagicMock()), \
                mock.patch.object(Window,"check",return_value=1), \
                mock.patch.object(campaign,"_workers") as workers:
            with self.assertRaises(TimeoutError):
                campaign.run(None,self.cfg,self.site,{}, {},self.binding,self.folder,self.window)
        workers.assert_not_called()
        self.assertEqual(load(self.stage/"summary.json")["status"],"STOPPED_BUDGET")

    def test_export_hashes_each_archived_file_and_the_container(self):
        root=self.root/"export"
        data=root/"evidence"/"failed"
        data.mkdir(parents=True)
        save(data/"reason.json",dict(status="failure"))
        with mock.patch.object(shutil,"disk_usage",return_value=SimpleNamespace(free=2*planning.GIB)):
            kit.export(root)
        index,=root.glob("evidence-*.json")
        doc=load(index)
        self.assertEqual(doc["files"]["evidence/failed/reason.json"]["sha256"],digest(data/"reason.json"))
        self.assertEqual(doc["sha256"],digest(root/doc["file"]))
