"""Deterministic, device-free refusal and paired-decision examples."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from tools.t08_protocol import choose, eligible
from tools.t08_select import direct_score
from tools.t08_plan import cohorts, partition
from tools.t08_profiles import long_case
from tools.t08_campaign import atomic, members
from tools.t08_study import validate


def study():
    return dict(schema="cascade.t08.study.v1",device="cpu",model="renamed",arm="D",fusions=[],
                layer_counts=[1,3,2],depth=2,max_inflight=2,joint=True,scope="diagnostic",
                roles=["free-ordinary"],cases=[long_case([list(range(i,i+128)) for i in range(4)])])


def fixture():
    seq=[dict(id=str(i),prompt_ids=[1]*(127+i),forced_ids=[2]*3) for i in range(3)]
    from tools.t08_policy import VERSION
    row=dict(kl=0.,cosine=1.,candidate=2,hf=2,top5_hits=5,policy=VERSION,vocab=16,
             outside=0,outside64=0,first_outside=None,first_outside64=None,max_abs=0.,
             ordered_top10=True,stable_top10=True,bitwise=True,
             reference_sha256="a"*64,candidate_sha256="a"*64)
    rows=[dict(row,owner=r["id"],position=len(r["prompt_ids"])-1+j,
               phase="decode" if j else "prefill") for r in seq for j in range(4)]
    return dict(requests=seq),rows


class StudyTests(unittest.TestCase):
    def test_decision(self):
        case,rows=fixture()
        score=direct_score(case,rows)
        for bad in (rows[:-1],rows+[rows[-1]],rows[:-1]+[dict(rows[-1],kl=float("nan"))],
                    [dict(rows[0],position=0)]+rows[1:]):
            with self.assertRaises(ValueError):
                direct_score(case,bad)
        identity=dict(devices="simulation",mode="pipeline",layer_counts=[2,1,4],
                      version="fixture",precision="bf16",wheel="fixture",case_suite="fixture",
                      environment="isolated",policy="simulation")
        def make(arm,rate):
            model=dict(against=dict(arm=arm,fusions=[]),paired=True,observed=[],drain=True,peak_bytes=1,
                       budget_bytes=2,hf_score=score,transport_bitwise=True,single_pp=True,
                       edge_checks=[[0,1,True],[1,2,True]],completed_ranks=[0,1,2],rates=[rate]*3)
            return dict(identity,models=dict(llama=deepcopy(model),qwen=deepcopy(model)),arm=arm,fusions=[])
        a,d=make("A",3),make("D",4)
        self.assertEqual(choose([a,d],identity)["arm"],"D")
        self.assertEqual(choose([d,make("A",4)],identity)["arm"],"A")
        for k,v in (("rates",[5,5]),("completed_ranks",[0,2]),("edge_checks",[[0,1,True]]),
                    ("peak_bytes",3),("transport_bitwise",False),("hf_score",dict(score,passed=False))):
            broken=deepcopy(d)
            broken["models"]["qwen"][k]=v
            with self.assertRaises(ValueError):
                choose([broken],identity)
            self.assertEqual(choose([a,broken],identity)["arm"],"A")

    def test_independent_dimensions(self):
        for cuts in ([11,11,10],[8]*4,[4]*8):
            self.assertEqual(partition(32,len(cuts),cuts),cuts)
        s=study()
        cfg=dict(num_hidden_layers=6,vocab_size=180)
        s["cases"][0]["limits"]["max_batch_requests"]=2
        validate(s,cfg)
        self.assertEqual(len(cohorts(s["cases"][0],3)["requests"]),12)
        for changes in (dict(layer_counts=[2,0,4]),dict(layer_counts=[5]),dict(roles=["free","free"]),
                        dict(scope="formal"),dict(max_inflight=1),dict(timing_case="foreign")):
            with self.assertRaises(ValueError):
                validate(dict(s,**changes),cfg)

    def test_non_delegated_controller_still_accounts_parent(self):
        from tools.l40s_rental import host_resources
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            leaf=root/"slice"/"worker"
            leaf.mkdir(parents=True)
            (root/"self").mkdir()
            (root/"self/cgroup").write_text("0::/slice/worker")
            (root/"meminfo").write_text("MemTotal: 10000 kB\nMemAvailable: 5000 kB\n")
            (root/"cgroup.controllers").write_text("cpu memory")
            for p in (leaf,leaf.parent):
                (p/"memory.max").write_text("max")
            (leaf.parent/"cpu.max").write_text("20000 100000")
            (leaf.parent/"cgroup.subtree_control").write_text("memory")
            (leaf/"cgroup.controllers").write_text("memory")
            self.assertEqual(host_resources(root,root)["cpu"],.2)
            (leaf.parent/"cgroup.subtree_control").write_text("cpu memory")
            with self.assertRaises(ValueError):
                host_resources(root,root)

    def test_timing_tail_only_waits_for_live_streams(self):
        from tools.t08_worker import PairedArrivalService
        from types import SimpleNamespace
        ready=PairedArrivalService._paired_ready
        for width in (3,4,7):
            owners=set(range(width))
            state=SimpleNamespace(_order=tuple(owners),_index=width-1,streams=dict.fromkeys(owners),
                                  completed=set(),_consumer_demand=set(owners))
            self.assertFalse(ready(state))
            state._index+=1
            self.assertTrue(ready(state))
            state._consumer_demand.remove(0)
            self.assertFalse(ready(state))
            state.completed.add(0)
            self.assertTrue(ready(state))
            del state.streams[0]
            state.completed.clear()
            self.assertTrue(ready(state))
            state.completed.update(owners)
            self.assertFalse(ready(state))

    def test_no_replace_or_unbound_member(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            target=root/"attempt-first"
            target.mkdir()
            atomic(target/"input.json",dict(a=1))
            self.assertEqual(len(members(root,target)),1)
            with self.assertRaises(FileExistsError):
                atomic(target/"input.json",dict(a=2))
            (target/"secret.pem").touch()
            with self.assertRaises(ValueError):
                members(root,target)
