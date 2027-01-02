"""Preflight and rejection tests only. Never assemble a grant or launch an actor."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from tests.test_t08_timing_events import fixture, replay
from tools import t08_clock as clock
from tools.t07_selection import ARMS, FUSIONS, POLICY, digest
from tools.t08_actors import claim_session, service_template
from tools.t08_archive import _enrolled
from tools.t08_controls import DIAGNOSTIC_FLAGS
from tools.t08_deployment import verify_files
from tools.t08_plan import ordinary_controls
from tools.t08_policy import VERSION
from tools.t08_profiles import long_case
from tools.t08_protocol import IDENTITY, choose, direct, prefix, timing
from tools.t08_replay import grant_digest
from tools.t08_select import decide, direct_score
from tools.t08_study import work_plan


def control():
    case = dict(requests=[dict(id=f"o{k}", prompt_ids=[2]*(126+k), forced_ids=[1,2,3])
                          for k in range(1,4)])
    rows = [dict(owner=r["id"], position=len(r["prompt_ids"])-1+j,
                 phase="decode" if j else "prefill", policy=VERSION, vocab=16,
                 bitwise=True, ordered_top10=True, stable_top10=True,
                 hf=1, candidate=1, top5_hits=5, kl=0., cosine=1., max_abs=0.,
                 outside=0, outside64=0, reference_sha256=digest([r,j]), candidate_sha256=digest([r,j]))
            for r in case["requests"] for j in range(4)]
    return direct_score(case, rows)


def trial(arm, rates):
    identity = dict(devices="test", mode="single", layer_counts=[3], version="test", precision=POLICY,
                    wheel="test", case_suite="test", environment="test", policy="test")
    models = {k:dict(paired=True, against=dict(arm=arm,fusions=[]), observed=[], drain=True,
                     peak_bytes=3,budget_bytes=4,hf_score=control(), rates=list(rates)) for k in ("llama","qwen")}
    return identity, dict(identity, arm=arm, fusions=[], models=models)


class Shortlist(TestCase):
    def test_unpaired_empty_and_tie(self):
        ident, a = trial("A",[1.,1.,1.])
        _, d = trial("D",[1.,1.,1.])
        self.assertEqual(choose([d,a],ident)["arm"],"A")
        _, d = trial("D",[1.1,1.2,1.3])
        self.assertEqual(choose([a,d],ident)["arm"],"D")
        d["models"]["qwen"]["rates"][0] = 0.9
        self.assertEqual(choose([a,d],ident)["arm"],"A")
        d["models"]["qwen"]["paired"] = "true"
        a["models"]["llama"]["drain"] = False
        with self.assertRaisesRegex(ValueError,"no eligible"):
            choose([a,d],ident)
        with self.assertRaisesRegex(ValueError,"incomplete comparison"):
            decide({},dict(llama={},qwen={}),ident,None)

    def test_service_ownership_and_loss(self):
        base = control()
        direct(base)
        for key, value in [("outside64",1),("position",0),("policy","other"),("top5_hits",True)]:
            changed = deepcopy(base)
            changed["rows"][0][key] = value
            with self.assertRaises(ValueError):
                direct(changed)
        panel = {(arm,(),depth): {k: (dict(loss="0"*64,seals={},costs={},against=dict(arm=arm,fusions=[])),
                                       None,None) for k in ("llama","qwen")}
                 for arm in ARMS for depth in (0,2)}
        with self.assertRaisesRegex(ValueError,"failed comparison baseline"):
            decide(panel,dict(llama={},qwen={}),{},None)
        for name in FUSIONS:
            ident, d = trial("D",[2.,3.,4.])
            d["fusions"]=[name]
            for row in d["models"].values():
                row["against"]["fusions"]=[name]
            with self.assertRaises(ValueError):
                choose([d],ident)


class RoleAndSeal(TestCase):
    def test_enrollment_and_protected_role_swap(self):
        data = long_case([list(range(i,i+128)) for i in range(4)])
        manifest = dict(config=dict(num_hidden_layers=5,vocab_size=257))
        profile = dict(device="cuda",model="test",layer_counts=[1,4],arm="D",fusions=[],depth=2,
                       joint=False,max_inflight=1)
        jobs = []
        for actor in ("hf", "single", "cut", "pp"):
            work, schedule, _, joint = work_plan("test",manifest,profile,data,actor,"free-ordinary")
            job = dict(schema="t08.job.v1", arm="D", actor=actor, model="test", role="free-ordinary",
                       case=data, joint=joint, work=work, expected=schedule, mode="pipeline", seconds=900,
                       precision=POLICY)
            if actor == "hf":
                job.update(reference_case=data,reference_manifest=manifest,reference_sha256=digest(manifest))
            self.assertEqual(_enrolled(job,profile,manifest,data), set(DIAGNOSTIC_FLAGS))
            jobs.append(job)
        source, service = service_template(jobs)
        self.assertEqual(source,"pp")
        self.assertTrue(service["work"]["timing"])
        self.assertFalse(service["work"]["capture_logits"])
        for i,j in [(1,2),(1,3),(2,3)]:
            with self.assertRaises(ValueError):
                _enrolled(dict(jobs[i],work=jobs[j]["work"]),profile,manifest,data)
        jobs.append(service)
        with TemporaryDirectory() as d:
            seen = set()
            for job in jobs:
                root = Path(d)/job["actor"]
                s = root/"session"
                s.mkdir(parents=True)
                (s/"job.json").write_text(json.dumps(dict(session="fixture-"+job["actor"])))
                claim_session(root,job,seen)
                with self.assertRaises(ValueError):
                    claim_session(root,job,seen)
                with self.assertRaises(ValueError):
                    grant_digest(job,None,None)
                for name in DIAGNOSTIC_FLAGS:
                    bad = deepcopy(job["work"])
                    bad["options"][name] = True
                    with self.assertRaises(ValueError):
                        ordinary_controls(bad)
            self.assertEqual(len(seen),5)

    def test_prefix_rechecks_original_bytes(self):
        from tools.practical_launch import digest as file_hash
        from tools.t07_scenes import ROLES
        ident = dict.fromkeys(IDENTITY, "test")
        ident.update(input_order=["one","two"],layer_counts=[2,3])
        replayed=[]
        def check(root, identity, cert):
            replayed.append(cert["case"])
            return True
        with TemporaryDirectory() as d:
            root=Path(d)
            raw=root/"payload"
            raw.write_bytes(b"original")
            files={raw.name:dict(bytes=raw.stat().st_size,sha256=file_hash(raw))}
            verify_files(root,files)
            cert=dict(case="one",scope="T08_FORMAL",roles=list(ROLES),previous=digest(ident),
                      identity=digest(ident),drained=True,completed_ranks=[0,1],files={raw.name:file_hash(raw)})
            first=root/"000000.certificate.json"
            first.write_text(json.dumps(cert))
            (root/"attempt-inflight").mkdir()
            self.assertEqual(prefix(root,ident,ident["input_order"],check),1)
            for mutation in [dict(drained=1),dict(completed_ranks=[0,True]),dict(case="two"),
                             dict(identity=digest(dict(ident,version="foreign")))]:
                first.write_text(json.dumps(dict(cert,**mutation)))
                with self.assertRaises(ValueError):
                    prefix(root,ident,ident["input_order"],check)
            first.write_text(json.dumps(cert))
            raw.write_bytes(b"altered!")
            with self.assertRaises(ValueError):
                verify_files(root,files)
            with self.assertRaises(ValueError):
                prefix(root,ident,ident["input_order"],check)
            self.assertEqual(replayed,["one"])


class TimingEpoch(TestCase):
    def test_domain_role_session_and_truncation(self):
        server=dict(schema=clock.SCHEMA,session="s",domain=digest("boot"),pid=3,role="service",
                    start_ns=2,source=clock.CLOCK)
        client=dict(server,pid=4,role="client",start_ns=4)
        events=[dict(event="rank_open",session="s",pid=3,time_ns=1),
                dict(event="listening",time_ns=3),dict(event="drained",time_ns=40)]
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"client").mkdir()
            (root/"clock.json").write_text(json.dumps(server))
            dst=root/"client"/"clock.json"
            dst.write_text(json.dumps(client))
            self.assertEqual(clock.verify(root,events,6,39)["server_pid"],3)
            for begin,end in [(3,12),(8,8),(5,41)]:
                with self.assertRaises(ValueError):
                    clock.verify(root,events,begin,end)
            for patch in [dict(domain=digest("other")),dict(role="service"),dict(pid=3),
                          dict(session="stale"),dict(source="utc"),dict(start_ns=True),dict(start_ns=1)]:
                dst.write_text(json.dumps(dict(client,**patch)))
                with self.assertRaises(ValueError):
                    clock.verify(root,events,6,39)

    def test_latency_and_delivery_cutoff(self):
        data = replay(fixture())
        row = data["requests"][0]
        latency = data["latency"][0]
        self.assertEqual(latency["queue_ns"],1)
        self.assertEqual(latency["end_to_end_ns"], row["done_ns"]-row["submit_ns"])
        self.assertEqual(sum(latency["inter_token_ns"]),row["received_ns"][-1]-row["received_ns"][0])
        self.assertEqual(data["effective_tokens"],len(row["received_ns"]))
        row.pop("ttft_ns")
        row.pop("tpot_ns")
        data.update(drained=True, readback=False, profile=False)
        timing(data)
        for change in (dict(clock="other"),dict(done_ns=row["received_ns"][-1]-1),
                       dict(done_ns=data["end_ns"]+1),dict(done_ns=True)):
            with self.assertRaises(ValueError):
                timing(dict(data,requests=[dict(row,**change)]))
