"""Synthetic lease, host and process-lifetime tests. No accelerator discovery."""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools import t08_lease as m
from tools.t07_selection import digest
from tools.t08_topology import normalize, ownership, physical_bytes


def topology(n=8):
    devices=[dict(uuid=f"GPU-{i+10:08x}-0001-4389-9abc-000000000001",pci=f"00000000:{i:02X}:00.0")
             for i in range(n+1)]
    counts=[1+(i%3) for i in range(n)]
    return dict(devices=devices,ranks=[d["uuid"] for d in reversed(devices[1:])],
                layer_counts=counts,local=False)


class Lease(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        top=self.top=topology()
        self.ranks=top["ranks"]
        self.ids=[d["uuid"] for d in top["devices"]]
        (self.path/"config.json").write_text(json.dumps(dict(num_hidden_layers=sum(top["layer_counts"]))))
        proof=b"TEST ONLY - cannot authorize device use"
        (self.path/"example").write_bytes(proof)
        auth=dict(basis="TEST ONLY",target="l40s",uuids=self.ids,host_memory_mib=230000,
                  starts_at=1,expires_at=5000,allow_direct=True,unmanaged_host=True,
                  evidence="example",evidence_sha256=hashlib.sha256(proof).hexdigest())
        stages=[]
        for i,n in enumerate(top["layer_counts"]):
            begin=sum(top["layer_counts"][:i])
            stages.append(dict(rank=i,begin=begin,end=begin+n,budget=dict(gpu_total_bytes=100*(i+1))))
        self.caps=[s["budget"]["gpu_total_bytes"] for s in stages]
        self.plan=dict(mode="pipeline",seconds=1200,topology=top,ranks=stages,
            work=dict(layer_counts=top["layer_counts"],checkpoint=str(self.path)),
            resources=dict(device_bytes=self.caps))
        self.lease=dict(mode="pipeline",node=m.node_name(),schema="cascade.t08.rental.v1",
            devices=top["devices"],ranks=self.ranks,seconds=1200,limits=dict(min_start_free_mib=43008),
            authorization=auth,plan_sha256=digest(self.plan))
        self.dev={str(i):dict(p,minor=str(i),name=m.TARGET) for i,p in enumerate(top["devices"])}
        self.obs={i:dict(total=46080,free=45900,util=0,sm=m.SM,pids=[],compute_mode="Default")
                  for i in self.dev}

    def test_whole_rental_and_ordered_subset(self):
        for n in (1,2,3,4,8):
            t=topology(n)
            self.assertEqual(normalize(t,sum(t["layer_counts"])),t)
        with patch.object(m.launch.shutil,"which",return_value=None):
            def check(lease,now=100):
                return m.authorize(lease,self.path,{},now,digest(self.plan))
            self.assertEqual(list(check(self.lease)),self.ids)
            self.assertEqual(m.bind_topology(self.lease,self.plan),self.top)
            for change in (dict(mode="single"),dict(mode="dual-pp"),dict(mode="dual-single"),
                           dict(ranks=[self.ids[0]]*2),dict(ranks=[]),dict(plan_sha256="0"*64)):
                with self.assertRaises(ValueError):
                    check(dict(self.lease,**change))
            for uuids in (self.ids[:3],self.ids[::-1],self.ids+self.ids[:1]):
                with self.assertRaises(ValueError):
                    check(dict(self.lease,authorization=dict(self.lease["authorization"],uuids=uuids)))
            for instant in (0,5000):
                with self.assertRaises(ValueError):
                    check(self.lease,instant)
            for ranks in (self.ranks[::-1],self.ranks[1:],self.ranks+self.ids[:1]):
                with self.assertRaises(ValueError):
                    m.bind_topology(dict(self.lease,ranks=ranks),self.plan)
            with self.assertRaises(ValueError):
                m.validate_scope(self.lease,dict(CUDA_VISIBLE_DEVICES=",".join(self.ranks)))

    def test_reject_missing_duplicated_corrupt_or_ambiguous_stages(self):
        t=topology(4)
        d=t["devices"]
        for bad in (dict(devices=d+[dict(d[0],uuid=d[0]["uuid"].upper(),pci="0000:AB:00.0")]),
                    dict(devices=d[1:]+[dict(d[0],pci=d[2]["pci"])]),
                    dict(devices=d[1:]+[dict(d[0],pci="0000:AB:20.0")]),
                    dict(ranks=[self.ranks[0]]+t["ranks"][1:]),dict(local=1),
                    dict(layer_counts=[0,1,2,4]),dict(layer_counts=[True,2,3,1]),
                    dict(layer_counts=[1,2,3,2]),dict(extra=1)):
            with self.assertRaises(ValueError):
                normalize(dict(t,**bad),sum(t["layer_counts"]))
        for edits in (dict(begin=1),dict(end=99),dict(rank=False)):
            plan=deepcopy(self.plan)
            plan["ranks"][0].update(edits)
            with self.assertRaises(ValueError):
                m.bind_topology(self.lease,plan)

    def test_asymmetric_caps_and_single_worker_multiple_stages(self):
        caps=self.caps
        for i,cap in enumerate(caps):
            self.assertEqual(m.rank_options(self.plan,self.top,i,cap)[i]["gpu_free_bytes"],cap)
            with self.assertRaises(ValueError):
                m.rank_options(self.plan,self.top,i,cap-1)
        local=dict(self.top,local=True,ranks=self.ranks[3:4])
        plan=dict(self.plan,topology=local,work=dict(self.plan["work"],local=True),
                  resources=dict(device_bytes=[sum(caps)]))
        lease=dict(self.lease,ranks=local["ranks"])
        self.assertEqual(m.bind_topology(lease,plan),local)
        self.assertEqual(ownership(local),[list(range(len(caps)))])
        self.assertEqual(physical_bytes(local,caps),[sum(caps)])
        self.assertEqual(sum(o["gpu_free_bytes"] for o in m.rank_options(plan,local,0,sum(caps)+3)),sum(caps)+3)
        with self.assertRaises(ValueError):
            m.bind_topology(lease,dict(plan,resources=dict(device_bytes=[sum(caps)-1])))
        for bad in ([{}], [{}]*(len(caps)-1)+[dict(gpu_free_bytes=caps[-1]-1)]):
            with self.assertRaises(ValueError):
                m.rank_options(dict(plan,work=dict(plan["work"],rank_options=bad)),local,0,sum(caps))

    def test_runtime_swap_cross_rank_pid_and_extra_inventory(self):
        before=m.check_sample(self.lease,self.dev,self.obs)
        roots={u:100+i for i,u in enumerate(self.ranks)}
        occupied=deepcopy(self.obs)
        for u,pid in roots.items():
            occupied[before[u]["minor"]]["pids"]=[pid]
        def check(physical=self.dev,readings=occupied,processes=roots):
            return m.check_sample(self.lease,physical,readings,initial=before,processes=processes,
                                  owns=lambda p,r:p==r)
        self.assertEqual(check(),before)
        for p in (dict(list(self.dev.items())[1:]),dict(self.dev,extra=self.dev["0"]),
                  dict(self.dev,**{"3":dict(self.dev["3"],pci="00000000:AA:00.0")})):
            with self.assertRaises(ValueError):
                check(physical=p)
        for dev,pids in (("0",[999]),("2",[111]),("4",occupied["3"]["pids"]),("2",[True])):
            with self.assertRaises(ValueError):
                check(readings=dict(occupied,**{dev:dict(occupied[dev],pids=pids)}))
        swapped=deepcopy(occupied)
        swapped["2"],swapped["3"]=swapped["3"],swapped["2"]
        with self.assertRaises(ValueError):
            m.check_sample(self.lease,self.dev,swapped,initial=before,processes=roots,owns=lambda *_:True)
        with self.assertRaises(ValueError):
            check(processes={u:100 for u in roots})

    def test_mid_launch_failure_or_monitor_change_closes_every_started_group(self):
        target=self.path/"fixture"
        original=self.path/"campaign"
        grant=dict(self.lease,plan_sha256=digest([[self.plan]]))
        for scenario in ("spawn","interrupt","changed","worker","expired","revoked"):
            output=self.path/scenario
            target.write_text(json.dumps(self.lease))
            original.write_text(json.dumps(grant))
            children=[]
            def create(cmd,**kw):
                idx=len(children)
                self.assertEqual(kw["env"]["CUDA_VISIBLE_DEVICES"],self.ranks[idx])
                self.assertEqual(kw["env"]["NVIDIA_VISIBLE_DEVICES"],self.ranks[idx])
                if idx==3 and scenario=="spawn":
                    raise OSError("synthetic spawn")
                p=Mock(pid=101+idx)
                children.append(p)
                p.poll.return_value=9 if scenario=="worker" and idx==2 else None
                if idx+1==len(self.ranks):
                    if scenario=="interrupt":
                        p.poll.side_effect=InterruptedError()
                    if scenario=="changed":
                        target.write_text("{}")
                    if scenario=="revoked":
                        original.write_text("{}")
                    if scenario=="expired":
                        clock.return_value=5001
                return p
            with patch.dict(m.os.environ,{},clear=True),patch.object(m.launch.shutil,"which",return_value=None), \
                 patch.object(m.launch,"exclusive_launch",return_value=nullcontext()) as lock, \
                 patch.object(m,"termination",return_value=nullcontext()),patch.object(m.time,"time",return_value=100) as clock, \
                 patch.object(m.time,"sleep"),patch.object(m.os,"getuid",return_value=5,create=True), \
                 patch.object(m.launch,"sample",return_value=(self.dev,self.obs)), \
                 patch.object(m.subprocess,"Popen",side_effect=create), \
                 patch.object(m.launch,"close_group",return_value=False) as close:
                with self.assertRaises((OSError,ValueError)):
                    m.supervise(target,self.plan,output,lambda lease:None,
                                campaign=(original,grant) if scenario=="revoked" else None)
                self.assertEqual(lock.call_count,len(self.ids))
                self.assertEqual(len(children),3 if scenario=="spawn" else len(self.ranks))
                self.assertEqual([a.args[0] for a in close.call_args_list],children)
            self.assertFalse((output/"completed.json").exists())
            self.assertTrue((output/"failure.json").exists())
            self.assertEqual(json.loads((output/"drain.json").read_text())["faults"],[])
            self.assertFalse(list(output.glob("*.live")))

    @unittest.skipUnless(sys.platform.startswith("linux"),"Linux parent-death guard")
    def test_real_parent_exit_kills_waiting_child(self):
        # Run a private subreaper to account for both test processes. It owns
        # no work outside the two children that it creates and reaps here.
        script="""
import ctypes, os, signal, sys
sys.path.insert(0,sys.argv[1])
from tools.t08_lease import watch_parent
if ctypes.CDLL(None).prctl(36,1,0,0,0)!=0:
    raise RuntimeError("cannot own orphan")
read,write=os.pipe()
supervisor=os.fork()
if not supervisor:
    parent=os.getpid()
    worker=os.fork()
    if not worker:
        os.close(read)
        signal.alarm(4)
        watch_parent(parent)
        os.write(write,b"ok")
        signal.pause()
        os._exit(13)
    os.close(write)
    os._exit(0 if os.read(read,2)==b"ok" else 2)
os.close(read)
os.close(write)
_,first=os.waitpid(supervisor,0)
pid,second=os.waitpid(-1,0)
if first!=0 or os.waitstatus_to_exitcode(second)!=-signal.SIGKILL:
    raise RuntimeError((first,second))
"""
        subprocess.run([sys.executable,"-IB","-c",script,str(Path(m.__file__).resolve().parents[1])],
                       timeout=10,check=True)
