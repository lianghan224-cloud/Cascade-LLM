"""Synthetic host/lease stress only. No discovery or real authorization."""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch,Mock

from tools import t08_lease as m
from tools.t08_plan import envelope,admit,GIB,partition,controls
from tools.t07_selection import digest
from tools.t08_protocol import prefix,IDENTITY,ROLES,timing,choose


class Admission(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)
        self.ids=["GPU-"+f"{i:08x}"+"-0001-4389-9abc-000000000001" for i in (15,19)]
        self.pins=[dict(uuid=u,pci=f"00000000:0{j}:00.0") for j,u in enumerate(self.ids)]
        self.job=dict(mode="dual-pp",seconds=1200,work=dict(layer_counts=[3,4]))
        proof=b"TEST FIXTURE ONLY"
        (self.path/"proof").write_bytes(proof)
        auth=dict(basis="fixture",target="l40s",uuids=self.ids,host_memory_mib=230000,
                  starts_at=1,expires_at=5000,allow_direct=True,unmanaged_host=True,
                  evidence="proof",evidence_sha256=hashlib.sha256(proof).hexdigest())
        self.lease=dict(mode="dual-pp",node=m.node_name(),schema="cascade.t08.rental.v1",
            devices=self.pins,ranks=self.ids,seconds=1200,limits=dict(min_start_free_mib=43008),
            authorization=auth,plan_sha256=digest(self.job))
        self.dev={str(i):dict(p,minor=str(i),name=m.TARGET) for i,p in zip((8,3),self.pins)}
        self.obs={i:dict(total=46080,free=45900,util=0,sm=m.SM,pids=[],compute_mode="Default") for i in self.dev}

    def test_fail_closed(self):
        with patch.object(m.launch.shutil,"which",return_value=None):
            def authorize(**kwargs):
                m.authorize(kwargs.get("lease",self.lease),self.path,kwargs.get("env",{}),
                            kwargs.get("now",100),digest(self.job))
            authorize()
            authorize(lease=dict(self.lease,mode="dual-single",ranks=self.ids[1:]))
            for ids in (self.ids[:1],self.ids[::-1],self.ids*2):
                with self.assertRaises(ValueError):
                    authorize(lease=dict(self.lease,authorization=dict(self.lease["authorization"],uuids=ids)))
            for bad in (dict(now=5000),dict(env=dict(CUDA_VISIBLE_DEVICES="0,1")),
                        dict(env=dict(NVIDIA_VISIBLE_DEVICES=",".join(self.ids[::-1]))),
                        dict(lease=dict(self.lease,ranks=self.ids[::-1])),
                        dict(lease=dict(self.lease,plan_sha256="0"*64))):
                with self.assertRaises(ValueError):
                    authorize(**bad)
        for d in (self.dev,):
            before=m.check_sample(self.lease,d,self.obs)
            occupied=deepcopy(self.obs)
            occupied["3"]["pids"]=[5]
            with self.assertRaises(ValueError):
                m.check_sample(self.lease,d,occupied,initial=before,processes=dict(zip(self.ids,[5,8])),
                               owns=lambda p,r:p==r)
            with self.assertRaises(ValueError):
                m.check_sample(self.lease,dict(d,extra=d["3"]),self.obs)
            with self.assertRaises(ValueError):
                m.check_sample(self.lease,dict(d,**{"3":dict(d["3"],pci="00000000:AB:00.0")}),self.obs)

    def test_spawn_failure_or_parent_interrupt_reaps_whole_group(self):
        path=self.path/"lease"
        path.write_text(json.dumps(self.lease))
        for i,error in enumerate([OSError("second child"),KeyboardInterrupt()]):
            dest=self.path/str(i)
            proc=Mock(pid=100)
            with patch.dict(m.os.environ,{},clear=True),patch.object(m.launch.shutil,"which",return_value=None), \
                 patch.object(m.launch,"exclusive_launch",return_value=nullcontext()), \
                 patch.object(m,"termination",return_value=nullcontext()),patch.object(m.time,"time",return_value=100), \
                 patch.object(m.time,"sleep"),patch.object(m.os,"getuid",return_value=5,create=True), \
                 patch.object(m.launch,"sample",return_value=(self.dev,self.obs)), \
                 patch.object(m.subprocess,"Popen",side_effect=[proc,error]), \
                 patch.object(m.launch,"close_group",return_value=False) as close:
                with self.assertRaises(type(error)):
                    m.supervise(path,self.job,dest,lambda lease:None)
                close.assert_called_once_with(proc)
                self.assertFalse((dest/"completed.json").exists())
                self.assertTrue((dest/"drain.json").exists())
                self.assertFalse(list(dest.glob("*.live")))

    def test_host_and_local_limits(self):
        b=dict(host_pageable_bytes=30*GIB,host_pinned_bytes=GIB,host_load_temp_bytes=GIB,host_total_bytes=32*GIB,
               gpu_total_bytes=7*GIB,**{k:GIB for k in ("gpu_weight_bytes","gpu_kv_bytes","gpu_activation_bytes",
               "gpu_attention_workspace_bytes","gpu_inflight_bytes","gpu_safety_margin_bytes","gpu_communication_bytes")})
        need=envelope([b,b],shared=[("one",GIB)]*2)
        self.assertEqual(need["shared_bytes"],GIB)
        self.assertEqual(need["private_bytes"],64*GIB)
        obs=dict(available=63*GIB,capacity=100*GIB,memlock=8*GIB,cpu=8)
        admit(envelope([b]),obs,100*GIB,[8*GIB],100*GIB)
        with self.assertRaises(ValueError):
            admit(need,obs,100*GIB,[8*GIB]*2,100*GIB)
        with self.assertRaises(ValueError):
            admit(need,dict(obs,available=90*GIB),100*GIB,[6*GIB,16*GIB],100*GIB)
        self.assertGreater(envelope([b,b],large=True,offload=True)["available"],200*GIB)
        self.assertEqual(partition(7,3,[1,4,2]),[1,4,2])
        for counts in ([0,5,2],[-1,4,4],[1,4,3]):
            with self.assertRaises(ValueError):
                partition(7,3,counts)
        with self.assertRaises(ValueError):
            controls("B",["qkv"],2,0,128)

    def test_resume_identity_and_counts(self):
        order=["a","b"]
        ident={k:k for k in IDENTITY}
        ident.update(input_order=order,layer_counts=[1,2])
        first=digest(ident)
        p=self.path/"record"
        p.write_bytes(b"raw")
        cert=dict(identity=first,previous=first,case="a",roles=list(ROLES),scope="T08_FORMAL",
                  drained=True,completed_ranks=[0,1],files=dict(record=m.launch.digest(p)))
        c=self.path/"000000.certificate.json"
        c.write_text(json.dumps(cert))
        replay=lambda *args:True
        self.assertEqual(prefix(self.path,ident,order,replay),1)
        for other in (dict(ident,devices="other"),dict(ident,precision="other"),dict(ident,authorization="other")):
            with self.assertRaises(ValueError):
                prefix(self.path,other,order,replay)
        with self.assertRaises(ValueError):
            prefix(self.path,ident,order,lambda *args:False)
        c.write_text(json.dumps(dict(cert,completed_ranks=[0])))
        with self.assertRaises(ValueError):
            prefix(self.path,ident,order,replay)

    def test_performance_and_empty_selection(self):
        row=dict(id=1,epoch=2,submit_ns=10,committed_ns=[11,16],received_ns=[12,18],
                 outputs=2,expected_ids=[1,3],delivered_ids=[1,3])
        data=dict(requests=[row,dict(row,id=2)],drained=True,profile=False,readback=False,
                  warmup=False,start_ns=9,end_ns=19)
        self.assertEqual(timing(data)["tokens_per_second"],4e8)
        for key in ("profile","warmup","readback"):
            with self.assertRaises(ValueError):
                timing(dict(data,**{key:True}))
        with self.assertRaises(ValueError):
            choose([],{})


if __name__=="__main__":
    unittest.main()
