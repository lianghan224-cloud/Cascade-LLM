"""Failure-only preservation. No model, permit, torch or device."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import t08_incident as m
from tools.t08_policy import panel


def rejected():
    # A missing denominator is itself a rejection, never a success certificate.
    case = dict(case_id="inert")
    role = "teacher-ordinary"
    gate=m.decision([],role=role,reference="Hf",exact=False,case_sha256=m.pin(case))
    pairs={role:{"hf_single":dict(passed=False,rows=[],different_prefix=[],r7=gate)}}
    controls={"single":dict(comparisons={})}
    return dict(qualification=False,passed=False,strict=False,case="inert",scope="NUMERICAL_SUBSET",
                controls=controls,pairs=pairs,r7=panel(case,pairs,controls,full=False))


class Incident(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.root=self.base/"attempts"
        self.attempt=self.root/("attempt-"+"e"*32)
        self.attempt.mkdir(parents=True)
        self.obs=self.base/"state.json"
        self.row=dict(schema=m.OBSERVATION,attempt=self.attempt.name,phase="actor",
                      elapsed_ns=2000,exit_code=86,cleanup="confirmed")
        self.obs.write_text(json.dumps(self.row))
        self.out=self.base/"failure.zip"
        self.score=self.attempt/"numerical.json"

    def take(self,pin=None):
        return m.capture(self.root,self.obs,m.digest(self.obs),self.out,public_numerical_sha256=pin)

    def test_interruption_partial_without_source(self):
        for key in ("permit.json","secret.key","weights.safetensors","rank.binding","attempt.log","hf.pt"):
            (self.attempt/key).write_text("not public")
        report=self.take()
        self.root.rename(self.base/"retained")
        self.assertEqual(m.review(self.out,report["sha256"]),report)
        self.assertIn(self.attempt.name+"/report.json",report["missing"])
        self.assertFalse(report["success_certificate"])
        with ZipFile(self.out) as z:
            self.assertEqual(z.namelist(),["observation.json","index.json"])
            self.assertNotIn(b"not public",b"".join(z.read(n) for n in z.namelist()))
        with self.out.open("ab") as fp:
            fp.write(b"changed")
        with self.assertRaisesRegex(ValueError,"untrusted"):
            m.review(self.out,report["sha256"])

    def test_copy_failure_and_no_replacement(self):
        self.score.write_text(json.dumps(rejected()))
        pin=m.digest(self.score)
        with patch.object(m.os,"link",side_effect=OSError("transport unavailable")),self.assertRaises(OSError):
            self.take(pin)
        self.assertFalse(self.out.exists())
        self.assertEqual(m.digest(self.score),pin)
        self.assertFalse(list(self.base.glob(".incident-*")))
        self.out.write_bytes(b"protected")
        with self.assertRaises(ValueError):
            self.take(pin)
        self.assertEqual(self.out.read_bytes(),b"protected")

    def test_public_numerical_original_and_gate(self):
        self.obs.write_text(json.dumps(dict(self.row,phase="numerical",exit_code=1)))
        report=rejected()
        self.score.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError,"missing or changed"):
            self.take("0"*64)
        report["r7"]["failed"]=[]
        self.score.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError,"wrong recorded"):
            self.take(m.digest(self.score))
        self.score.write_text(json.dumps(rejected()))
        result=self.take(m.digest(self.score))
        with ZipFile(self.out) as z:
            self.assertEqual(z.read("numerical.json"),self.score.read_bytes())
        self.assertEqual(result["recorded_scores"]["failed"],["teacher-ordinary/hf_single"])

    def test_cleanup_unknown_failed_and_success_boundary(self):
        for change in (dict(exit_code=0),dict(exit_code=None),dict(elapsed_ns=True),
                       dict(attempt="../elsewhere"),dict(authorization="not public")):
            self.obs.write_text(json.dumps(dict(self.row,**change)))
            with self.assertRaises(ValueError):
                self.take()
        for status,code in (("unknown",None),("failed",1)):
            self.out=self.base/(status+".zip")
            self.obs.write_text(json.dumps(dict(self.row,cleanup=status,exit_code=code)))
            self.assertEqual(self.take()["observation"]["cleanup"],status)

    def test_missing_or_sensitive_public_source(self):
        with self.assertRaises(ValueError):
            self.take("0"*64)
        self.score.write_text(json.dumps(dict(rejected(),physical=dict(authorization="not public"))))
        with self.assertRaises(ValueError):
            self.take(m.digest(self.score))
        self.assertIsNone(self.take()["recorded_scores"])
        with ZipFile(self.out) as z:
            self.assertNotIn("numerical.json",z.namelist())

    def session(self, *, actor="single", complete=False, started=True):
        role = "free-ordinary"
        folder = self.attempt/"timing" if actor=="service" else self.attempt/actor/role
        root = folder/"session"
        root.mkdir(parents=True)
        work = dict(device="cuda")
        job = dict(schema="t08.job.v1", mode="pipeline", qualification=False,
                   actor=actor, role=role, work=work, topology=dict(ranks=["inert"]))
        (folder/"actor.json").write_text(json.dumps(job))
        (root/"plan.json").write_text(json.dumps(job))
        uid = "5"*32
        (root/"job.json").write_text(json.dumps(dict(work,session=uid,output=str(root/"run"),
                                         init_method=(root/"rendezvous").as_uri())))
        owners = {"inert":42} if started else {}
        if started:
            (root/"started.json").write_text(json.dumps(owners))
        if complete:
            record = dict(session=uid,mode="pipeline",ranks=["inert"],devices={"inert":{}},
                          qualification=False,plan_sha256=m.pin(job))
            (root/"completed.json").write_text(json.dumps(record))
        else:
            (root/"failure.json").write_text(json.dumps(dict(session=uid,error="operator-only",started=owners)))
        (root/"drain.json").write_text(json.dumps(dict(session=uid,faults=[])))
        return root

    def test_supervisor_fault_overrules_operator_after_move(self):
        base=self.session(actor="service")
        (base/"drain.json").write_text(json.dumps(dict(session="5"*32,faults=["operator-only"])))
        result=self.take()
        self.root.rename(self.base/"offline")
        self.assertEqual(result,m.review(self.out,result["sha256"]))
        status=result["exit_state"]
        self.assertEqual(status["device_drain"],"failed")
        self.assertTrue(status["cleanup_conflict"])
        self.assertFalse(status["automatic_retry"])
        self.assertEqual(status["provider_billing"],"unknown")
        self.assertFalse(result["success_certificate"])
        with ZipFile(self.out) as z:
            self.assertNotIn(b"operator-only",b"".join(z.read(n) for n in z.namelist()))
            index=json.loads(z.read("index.json"))
        for key in ("failure.json","drain.json"):
            name=self.attempt.name+"/timing/session/"+key
            self.assertEqual(index["source"][name]["sha256"],m.digest(self.base/"offline"/name))

    def test_missing_truncated_foreign_and_mixed_sessions(self):
        base=self.session(actor="pp")
        for key,payload in (("drain",None),("failure",b"{"),("started",b"{}"),("plan",b"{}"),
                            ("drain",json.dumps(dict(session="6"*32,faults=[])).encode()),
                            ("failure",None),("job",None)):
            with self.subTest(key=key,payload=payload):
                path=base/(key+".json")
                data=path.read_bytes()
                if payload is None:
                    path.unlink()
                else:
                    path.write_bytes(payload)
                self.out=self.base/(m.uuid4().hex+".zip")
                self.assertEqual(self.take()["exit_state"]["device_drain"],"unknown")
                path.write_bytes(data)
        (self.attempt/"timing"/"session").mkdir(parents=True)
        self.out=self.base/"empty.zip"
        self.assertEqual(self.take()["exit_state"]["device_drain"],"unknown")
        (self.attempt/"timing").rename(self.base/"timing")
        self.session(actor="cut")
        self.out=self.base/"reused.zip"
        self.assertEqual(self.take()["exit_state"]["device_drain"],"unknown")

    def test_normal_and_failed_drains_and_observer_uncertainty(self):
        for i,(complete,started,expected) in enumerate(((True,True,"completed_drained"),
                (False,True,"failed_drained"),(False,False,"not_started"))):
            root=self.session(complete=complete,started=started)
            self.out=self.base/(str(i)+".zip")
            answer=self.take()
            self.assertEqual(next(iter(answer["sessions"].values()))["state"],expected)
            self.assertEqual(answer["exit_state"]["device_drain"],"confirmed" if started else expected)
            if started:
                self.out=self.base/("obs"+str(i)+".zip")
                self.obs.write_text(json.dumps(dict(self.row,cleanup="unknown",exit_code=None)))
                self.assertEqual(self.take()["exit_state"]["device_drain"],"unknown")
                self.obs.write_text(json.dumps(self.row))
            root.parent.rename(self.base/("saved"+str(i)))

    def test_reindexed_session_state_and_attempt_substitution(self):
        path=self.session()/"job.json"
        result=self.take()
        with ZipFile(self.out) as z:
            meta=json.loads(z.read("index.json"))
        substituted=self.base/"wrong.zip"
        meta["exit_state"]["provider_billing"]="confirmed"
        with ZipFile(substituted,"x") as z:
            z.writestr("observation.json",self.obs.read_bytes())
            z.writestr("index.json",json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"catalog"):
            m.review(substituted,m.digest(substituted))
        path.write_text(path.read_text().replace(self.attempt.name,"attempt-"+"f"*32))
        self.out=self.base/"other.zip"
        self.assertEqual(self.take()["exit_state"]["device_drain"],"unknown")

    def test_cpu_and_historical_observation_are_not_device_proof(self):
        job=self.attempt/"hf"/"teacher"
        job.mkdir(parents=True)
        (job/"actor.json").write_text(json.dumps(dict(schema="t08.job.v1",actor="hf",role="teacher",
                                     mode="cpu",work=dict(device="cpu"),qualification=False)))
        result=self.take()
        self.assertEqual(result["exit_state"]["device_drain"],"not_applicable")
        old=self.base/"legacy.zip"
        with ZipFile(self.out) as z,ZipFile(old,"x") as target:
            index=json.loads(z.read("index.json"))
            index["schema"]=m.LEGACY
            for key in ("exit_state","evidence","sessions"):
                del index[key]
            target.writestr("observation.json",z.read("observation.json"))
            target.writestr("index.json",json.dumps(index))
        status=m.review(old,m.digest(old))["exit_state"]
        self.assertTrue(status["legacy_observation_only"])
        self.assertEqual(status["device_drain"],"unknown")
