"""CPU-only counterexamples for shortlist admission, scoring and replay boundaries."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.test_t08_score import panel
from tools import t08_campaign as campaign, t08_select as select
from tools.t07_scenes import MODELS
from tools.t07_selection import ARMS, FUSIONS, digest
from tools.t08_replay import bound_case, grant_digest
from tools.t08_review import conclusive, score_subset, shortlist_report
from tools.t08_study import timing_scene, validate
from tools.t08_worker import _rank_options


class Gates(unittest.TestCase):
    def test_a_timed_dependency_must_still_pass_its_own_pair(self):
        case=panel()
        x=(torch.arange(16,dtype=torch.float32)-7.5)/10
        def shifted(offset):
            return {role:{r["id"]:{i:x+offset for i in range(len(r["prompt_ids"])-1,
                       len(r["prompt_ids"])+3)} for r in case["requests"]}
                    for role in ("teacher-ordinary","free-ordinary")}
        center=shifted(0.)
        a,b=shifted(.035),shifted(-.035)
        for data in (a,b):
            self.assertTrue(all(select.paired(case,data,center).values()))
        self.assertFalse(any(select.paired(case,b,a).values()))
        valid={key:(key,center) for key in "ABCD"}
        self.assertEqual(list(select.checked_baselines(case,valid,"D",["gate_up"])),["D"])
        invalid=dict(valid,A=("A",a),B=("B",b))
        for names in ([],["gate_up"]):
            with self.assertRaisesRegex(ValueError,"inconsistent timed"):
                select.checked_baselines(case,invalid,"D",names)
        self.assertEqual(select.checked_baselines(case,{"A":valid["A"]},"B",[]),{"A":valid["A"]})

    def test_replay_checks_actual_device_memory_and_logical_ownership(self):
        from tools.t08_replay import rank_memory
        row=dict(free=13,total=14,reserve=3,planned=10,logical_stages=[0,1],rank=0)
        peak=dict(rank=0,allocated=8,reserved=10)
        def check(before,after):
            rank_memory(before,after,0,[0,1],10,3)
        check(row,peak)
        for changes in (dict(free=12),dict(total=12),dict(rank=False),dict(reserve=2),
                        dict(logical_stages=[1]),dict(planned=9)):
            with self.assertRaises(ValueError):
                check(dict(row,**changes),peak)
        for changes in (dict(rank=1),dict(allocated=True),dict(reserved=11)):
            with self.assertRaises(ValueError):
                check(row,dict(peak,**changes))

    def test_standalone_reference_binds_both_suite_and_case(self):
        from tools.practical_launch import save, digest as file_digest
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"suite"/"family"/"scene"/"case.json"
            path.parent.mkdir(parents=True)
            index=root/"suite"/"inputs.json"
            save(index,dict(scope="fixture"))
            save(path,panel())
            job=dict(suite=file_digest(index),model="family",scene="scene",
                     inputs={"case.json":file_digest(path)},reference_case=panel())
            self.assertEqual(bound_case(root,job),job["reference_case"])
            for item in (path,index):
                data=item.read_bytes()
                item.write_bytes(data+b" ")
                with self.assertRaisesRegex(ValueError,"changed workload"):
                    bound_case(root,job)
                item.write_bytes(data)

    def test_unbound_actor_cannot_reuse_timing_or_numerical_permission(self):
        for actor in ("single","service","hf","cut","pp"):
            with self.assertRaisesRegex(ValueError,"original grant"):
                grant_digest(dict(actor=actor),None,None)
            with self.assertRaisesRegex(ValueError,"original grant"):
                grant_digest(dict(actor=actor),None,"unverified")

    def test_timed_name(self):
        p=dict(performance=True,cases=[dict(case_id="one")])
        self.assertEqual(timing_scene(p),"one")
        self.assertEqual(timing_scene(dict(p,timing_case="one")),"one")
        for name in (None,0,False,[],"","typo"):
            with self.assertRaises(ValueError):
                timing_scene(dict(p,timing_case=name))
        p["cases"].append(dict(case_id="two"))
        with self.assertRaises(ValueError):
            timing_scene(p)
        self.assertEqual(timing_scene(dict(p,timing_case="two")),"two")
        with self.assertRaises(ValueError):
            timing_scene(dict(p,performance=False,timing_case="two"))

    def test_diagnostics_never_come_from_rank_budgets(self):
        from tools.t08_profiles import long_case
        from tools.t08_plan import controls
        case=long_case([list(range(128))])
        p=dict(schema="cascade.t08.study.v1",device="cpu",model="calibration",layer_counts=[2],
               arm="D",fusions=[],depth=2,max_inflight=1,joint=False,scope="diagnostic",cases=[case])
        cfg=dict(vocab_size=512,num_hidden_layers=2)
        validate(p,cfg)
        from tools.t08_plan import DIAGNOSTIC_FLAGS
        for key in DIAGNOSTIC_FLAGS:
            for arm in ARMS:
                self.assertIs(controls(arm,[],2,0,512)[key],False)
            for flag in (True,False):
                with self.assertRaises(ValueError):
                    validate(dict(p,**{key:flag}),cfg)
                with self.assertRaises(ValueError):
                    validate(dict(p,rank_options=[{key:flag}]),cfg)
                with self.assertRaises(ValueError):
                    _rank_options(dict(layer_counts=[1],rank_options=[{key:flag}]),0)
            with self.assertRaises(ValueError):
                _rank_options(dict(device="cpu",options={key:True}),0)
            with self.assertRaises(ValueError):
                _rank_options(dict(device="cuda",options={key:1}),0)

    def test_diagnostics_are_not_timing_or_lease_controls(self):
        from tools.t08_client import validate as service
        from tools.t08_lease import bind_topology
        from tools.t08_plan import DIAGNOSTIC_FLAGS, controls, check_policies
        for arm in ARMS:
            options = controls(arm, [], 2, 0, 512)
            check_policies(options, options, legacy=False)
            for key in DIAGNOSTIC_FLAGS:
                changed = dict(options, **{key:True})
                spec = dict(device="cuda", timing=True, options=changed)
                with self.subTest(key=key, arm=arm):
                    with self.assertRaises(ValueError):
                        _rank_options(spec, 0)
                    for bad in (True, None, 0, 1, "false"):
                        with self.assertRaisesRegex(ValueError, "diagnostic only"):
                            service(None, dict(spec, options=dict(options, **{key:bad})))
                    with self.assertRaisesRegex(ValueError, "diagnostic only"):
                        bind_topology({}, dict(work=dict(spec, timing=False)))
                    with self.assertRaises(ValueError):
                        check_policies(changed, options, legacy=True)
            opt = dict(options, requestwise_suffix_flash=True)
            spec = dict(device="cuda", options=opt)
            if arm == "B":
                self.assertIs(_rank_options(spec, 0)["requestwise_suffix_flash"], True)
                for more in (dict(sm="sm80"), dict(lower_right_prefill=True), dict(nested_decode=True),
                             dict(fusions=["qkv"]), dict(requestwise_suffix_flash=1)):
                    with self.assertRaises(ValueError):
                        _rank_options(dict(spec, options=dict(opt, **more)), 0)
            else:
                with self.assertRaises(ValueError):
                    _rank_options(spec, 0)

    def test_enrolled_policy_history_and_rank_reports(self):
        from tools.t08_plan import controls, check_policies, enrolled_flags, DIAGNOSTIC_FLAGS
        now = controls("D", [], 2, 0, 512)
        old = {k: v for k, v in now.items() if k not in DIAGNOSTIC_FLAGS}
        self.assertFalse(enrolled_flags(old))
        self.assertEqual(enrolled_flags(now), set(DIAGNOSTIC_FLAGS))
        check_policies(dict(old, nested_decode=False, gate_row_tiles=False), old, legacy=True)
        for key in DIAGNOSTIC_FLAGS:
            broken = dict(now)
            del broken[key]
            with self.assertRaisesRegex(ValueError, "incomplete archived policy"):
                enrolled_flags(broken)

    def test_decode_head_requires_packed_unfused_head(self):
        from tools.t08_plan import controls, check_policies
        for arm in ARMS:
            opt = controls(arm, [], 2, 0, 512)
            old = dict(opt)
            self.assertIs(old.pop("decode_down_warp"), False)
            with self.assertRaisesRegex(ValueError, "decode_down_warp"):
                check_policies(old, opt, legacy=False)
            self.assertIs(old.pop("decode_o_lt"), False)
            check_policies(old, old, legacy=False)
            with self.assertRaisesRegex(ValueError, "decode_o_lt"):
                check_policies(old, opt, legacy=False)
            self.assertIs(old.pop("decode_head_bmm"), False)
            check_policies(old, old, legacy=False)
            with self.assertRaisesRegex(ValueError, "decode_head_bmm"):
                check_policies(old, opt, legacy=False)
            enabled = dict(opt, decode_head_bmm=True)
            if arm in ("B", "D"):
                self.assertIs(_rank_options(dict(device="cuda", options=enabled), 0)["decode_head_bmm"], True)
            else:
                with self.assertRaises(ValueError):
                    _rank_options(dict(device="cuda", options=enabled), 0)
            for override in (dict(sm="sm80"), dict(fusions=["final_head"]), dict(decode_head_bmm=1)):
                with self.assertRaises(ValueError):
                    _rank_options(dict(device="cuda", options=dict(enabled, **override)), 0)
            with self.assertRaises(ValueError):
                _rank_options(dict(device="cpu", options=enabled), 0)

    def test_explicit_packed_output_policies(self):
        from tools.t08_plan import controls
        for arm in ARMS:
            for active in ({"decode_o_lt": True}, {"decode_down_warp": True},
                           {"decode_o_lt": True, "decode_down_warp": True}):
                opts = dict(controls(arm, [], 2, 0, 512), decode_output_bmm=True, **active)
                job = dict(device="cuda", options=opts)
                if arm in ("B", "D"):
                    actual = _rank_options(job, 0)
                    for key in active:
                        self.assertIs(actual[key], True)
                else:
                    with self.assertRaises(ValueError):
                        _rank_options(job, 0)
                for bad in (dict(sm="sm80"), dict(decode_output_bmm=False), *({k: 1} for k in active)):
                    with self.assertRaises(ValueError):
                        _rank_options(dict(job, options=dict(opts, **bad)), 0)
                for override in (dict(device="cpu"), dict(timing=True), dict(timing=0)):
                    with self.assertRaises(ValueError):
                        _rank_options(dict(job, **override), 0)

    def test_input_bmm_is_not_a_timing_policy(self):
        from tools.t08_plan import controls
        for arm in ARMS:
            options=controls(arm,[],2,0,512)
            disabled=dict(device="cuda",options=options,timing=True)
            self.assertIs(_rank_options(disabled,0)["decode_input_bmm"],False)
            enabled=dict(disabled,options=dict(options,decode_input_bmm=True))
            with self.assertRaises(ValueError):
                _rank_options(enabled,0)
            enabled["timing"]=False
            if options["requestwise_linear"]:
                with self.assertRaises(ValueError):
                    _rank_options(enabled,0)
            else:
                self.assertIs(_rank_options(enabled,0)["decode_input_bmm"],True)
        with self.assertRaises(ValueError):
            _rank_options(dict(device="cuda",options=dict(decode_input_bmm=True)),0)

    def test_missing_phase_review_and_complete_losses(self):
        case=panel()
        hf=dict(free={},teacher={})
        caps={"teacher-ordinary":{},"free-ordinary":{}}
        for row in case["requests"]:
            n=len(row["prompt_ids"])
            x=torch.arange(16,dtype=torch.float32).repeat(n+3,1)
            x[:,14]=14.999
            for arm in hf.values():
                arm[row["id"]]=dict(logits=x)
            for role in caps:
                caps[role][row["id"]]={j:x[j].clone() for j in range(n-1,n+3)}
        passed=score_subset(case,hf,caps)
        jobs=[dict(case=case,actor="hf")]+[dict(role=r,actor="single") for r in caps]
        def report(pair):
            from tools.t08_policy import panel
            pairs={role:dict(hf_single=v) for role,v in pair.items()}
            controls={"single":{"comparisons":{}}}
            return dict(pairs=pairs,controls=controls,r7=panel(case,pairs,controls,full=False),
                        passed=all(v["passed"] for v in pair.values()))
        shortlist_report(report(passed),jobs)
        bad=deepcopy(caps)
        bad["teacher-ordinary"]["client-1"][126].neg_()
        result=report(score_subset(case,hf,bad))
        self.assertFalse(result["passed"])
        shortlist_report(result,jobs)
        for mode,expected in (("all","INSUFFICIENT"),("tie","REVIEW"),("large","INVESTIGATE")):
            bad=deepcopy(caps)
            for v in bad["free-ordinary"].values():
                first=v[min(v)]
                if mode=="tie":
                    first[14]=15.001
                else:
                    first.neg_()
                if mode!="all":
                    break
            pair=score_subset(case,hf,bad)
            service=pair["free-ordinary"]["service"]
            self.assertEqual(service["status"],expected)
            if mode=="all":
                self.assertEqual(len(service["investigate"]),3)
                self.assertIsNone(service["phases"]["decode"])
            if mode=="large":
                shortlist_report(report(pair),jobs)
            else:
                with self.assertRaises(ValueError):
                    shortlist_report(report(pair),jobs)
        row=deepcopy(passed["teacher-ordinary"])
        row["rows"].pop()
        with self.assertRaisesRegex(ValueError,"same-prefix"):
            conclusive(case,"teacher-ordinary",row)

    def test_registry_before_attempt_and_real_cpu_refusal(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            trials=[]
            for arm,names in [(a,[]) for a in ARMS]+[("D",list(FUSIONS))]:
                for depth in (0,2):
                    runs={}
                    for m in MODELS:
                        path=root/f"{m}-{arm}-{depth}-{len(names)}"
                        runs[m]=dict(out=str(path),checkpoint=str(root/m),pin=digest(path.name),
                                     permit=str(path/"unissued"))
                    trials.append(dict(arm=arm,depth=depth,fusions=names,runs=runs))
            reg=dict(models=list(MODELS),trials=trials)
            first=trials[0]["runs"][MODELS[0]]
            a=SimpleNamespace(registry=root/"registered",out=Path(first["out"]),pin=first["pin"],
                              checkpoint=Path(first["checkpoint"]),permit=Path(first["permit"]),action="run")
            p=dict(model=MODELS[0],arm="A",depth=0,fusions=[],archive="shortlist",scope="diagnostic",device="cpu")
            a.out.mkdir()
            (a.out/"profile.json").write_text(json.dumps(p))
            def declare(data):
                a.registry.write_text(json.dumps(data))
                a.approval=digest(data)
            declare(reg)
            self.assertEqual(len(select.registered(a,p)),len(trials))
            for operation in (lambda:select.raw(a,first,p["model"]),lambda:select.freeze(a),
                              lambda:select.approve(a,{})):
                with self.assertRaisesRegex(ValueError,"ineligible panel"):
                    operation()
            def deny():
                with patch.object(campaign,"launch") as launch,self.assertRaises(ValueError):
                    campaign.resume(a,p,{},None,dict(input_order=[]),[])
                launch.assert_not_called()
                self.assertEqual([f.name for f in a.out.iterdir()],["profile.json"])
            a.approval="other"
            deny()
            for changes in (trials[:-3],trials+[trials[0]]):
                declare(dict(reg,trials=changes))
                deny()
            for key in first:
                altered=deepcopy(reg)
                altered["trials"][0]["runs"][MODELS[0]][key]=digest("other")
                declare(altered)
                deny()
            alias=deepcopy(reg)
            alias["trials"][-1]["runs"][MODELS[-1]]["out"]=first["out"]
            declare(alias)
            deny()
