"""Cold transfer receipts and event accounting on CPU, never evidence of a CUDA run."""
import unittest
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as S
from unittest.mock import patch
import torch
from tests.test_accept_shared_transfer import unit
from layer_streaming.benchmarking import comparison_fingerprint as fingerprint
from layer_streaming.mixed_runtime import MixedDtypeRuntime
from layer_streaming.pipeline import DeviceLease
from layer_streaming.transfer_accounting import WeightTransferLedger
from tools.b4_capture import Trace
from tools.compare_weight_transfers import compare,main
class F:
    def __init__(self,tr):self.tr=tr;self.done=False
    def record(self,s):self.tr.note("record",s,self)
class Stream:
    def __init__(self,tr):self.tr=tr
    def wait_event(self,e):self.tr.note("wait",self,e)
    def synchronize(self):self.tr.note("sync",self)

def panel(mode="full_pinned"):
    units=(unit(0),unit(1)); ep={"slot_count":1,"units":[u.as_dict() for u in units]}
    plan={"schema":"cascade.b4.frozen.v1","entry_identity":{"device":"cpu","weight_plan_sha256":fingerprint(ep)},
          "device":"cpu","runtime_instance":"real-cpu-test","store_generation":1,"store_mode":mode,"resident_units":[],"execution_plan":ep}
    def run(ids,j):
        rt=object.__new__(MixedDtypeRuntime);rt.device=torch.device("cpu");rt.profile=False;rt.transfer_slots=[torch.zeros(32,dtype=torch.uint8)]
        tr=Trace(rt);rt.compute_stream=Stream(tr);rt.copy_stream=Stream(tr);rt.coordinator=Stream(tr);tr.active=True
        rt.ready_events=[F(tr) for _ in units];led=rt._transfer_ledger=WeightTransferLedger(units,"cpu",1,tuple(ids),detailed=True)
        x=torch.tensor(ids,dtype=torch.float32)[:,None].expand(-1,2).clone();initial=x.clone();prev=None
        w=torch.tensor([[1.,2.],[-1.,3.]]);raw=w.view(torch.uint8).reshape(-1)
        with patch("torch.cuda.device",lambda *_:nullcontext()),patch("torch.cuda.stream",lambda *_:nullcontext()):
            for i,u in enumerate(units):
                source=((0,raw),) if mode=="full_pinned" else torch.cat([raw,torch.zeros(16,dtype=torch.uint8)])
                e=rt._submit_copy(S(index=i,unit=u,source=source),DeviceLease(0,prev));rt.compute_stream.wait_event(e)
                x=x@rt.transfer_slots[0][:16].view(torch.float32).reshape(2,2)
                led.gemm(u.unit_id,u.tensors[0].weight_name,ids,len(ids))
                prev=F(tr);prev.record(rt.compute_stream);led.consumed(u.unit_id,e,prev);e.done=prev.done=True
        assert torch.equal(x,(initial@w)@w)
        rt.coordinator.wait_event(prev);rt.coordinator.synchronize();receipt=led.finish();tr.bind(led,receipt,"cpu",lambda e:e.done)
        receipt.update({k:plan[k] for k in ("runtime_instance","device","store_generation","store_mode","resident_units")})
        receipt.update(work_ordinal=j,starts=[1]*len(ids),phase="decode",scope="streamed_transformer_units_only",
                       counter_delta=[1,receipt["commands"],receipt["payload_bytes"]])
        return receipt
    pack=run([3,4],3);ss=[{"prefix":[1,i],"receipt":run([7+i],i)} for i in range(2)]
    return plan,{"schema":"cascade.b4.panel.v2","plan_sha256":fingerprint(plan),"packed":pack,"packed_prefixes":[[1,0],[1,1]],"serial":ss}

class B4FrozenCompare(unittest.TestCase):
    def test_real_cpu_copy_payload_staging_and_direct(self):
        for mode,n in (("full_pinned",32),("pinned_staging",64)):
            p,r=panel(mode);s=compare(r,p);self.assertEqual((s["rows"],s["packed_copy_payload_bytes"],s["serial_copy_payload_bytes"]),(2,n,2*n))
            self.assertIsNone(s["physical_pcie_bytes"]);self.assertIn("not hardware",s["qualification"])
    def test_identical_errors_in_every_arm_do_not_cancel_out(self):
        for key,value in (("payload_bytes",1),("commands",3),("shards",[["wrong","dense",0,16,0]])):
            p,r=panel()
            for t in [r["packed"]]+[a["receipt"] for a in r["serial"]]:
                t["entries"][0][key]=value
            with self.assertRaisesRegex(ValueError,"frozen plan"):compare(r,p)
        p,r=panel()
        for t in [r["packed"]]+[a["receipt"] for a in r["serial"]]:
            e=t["entries"][0];e["consumers"]={"unrelated":next(iter(e["consumers"].values()))}
        with self.assertRaisesRegex(ValueError,"unrelated"):compare(r,p)
    def test_missing_fence_owner_or_external_plan_rejected(self):
        p,r=panel()
        for key,v in (("ready_complete",False),("free_complete",False),("reuse_wait",None),("compute_wait",0)):
            z=deepcopy(r);z["packed"]["entries"][1]["proof"][key]=v
            with self.assertRaises(ValueError):compare(z,p)
        z=deepcopy(r);z["packed"]["drain"]["waited_last_free"]=False
        with self.assertRaisesRegex(ValueError,"drain"):compare(z,p)
        z=deepcopy(r);z["packed_prefixes"].reverse()
        with self.assertRaisesRegex(ValueError,"prefix"):compare(z,p)
        z=deepcopy(p);z["execution_plan"]["units"].pop()
        with self.assertRaisesRegex(ValueError,"frozen plan"):compare(r,z)
    def test_capture_refuses_no_gpu_without_reading_model(self):
        with self.assertRaises(SystemExit):main(["capture","--manifest","absent","--workload","absent","--output","absent"])

    def test_actual_tiny_cpu_service_cannot_issue_card_comparison(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.make_manifest_tiny_checkpoint import fixture
        from layer_streaming.entry_manifest import load_manifest,serve_manifest
        from tools.compare_weight_transfers import capture
        with TemporaryDirectory() as p:
            root=Path(p);_,path=fixture(root);m=load_manifest(path)
            with self.assertRaisesRegex(ValueError,"actual Native CUDA Dense service"):
                serve_manifest(m,on_ready=lambda svc,ident:capture(svc,ident,[],root))
            self.assertFalse((root/"frozen-plan.json").exists())
            self.assertFalse((root/"comparison.json").exists())

    def test_no_device_query_source_bindings_refuse_wrong_host_slice(self):
        from tools.b4_capture import verify_source_rows
        want=[(0,100,16),(32,200,32)]
        rows=[(0,100,16,True,"cpu"),(32,200,32,True,"cpu")]
        good=verify_source_rows("full_pinned",rows,want)
        self.assertEqual(good["piece_count"],2)
        for bad in ((32,201,32,True,"cpu"),(31,200,32,True,"cpu"),(32,200,32,False,"cpu"),
                    (32,200,32,True,"cuda"),(32,200,16,True,"cpu")):
            with self.assertRaisesRegex(ValueError,"pinned CPU"):verify_source_rows("full_pinned",[rows[0],bad],want)
