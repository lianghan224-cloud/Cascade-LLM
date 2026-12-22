from contextlib import nullcontext
from types import SimpleNamespace as S
from unittest.mock import patch
import unittest
import torch

from layer_streaming.transfer_accounting import WeightTransferLedger
from layer_streaming.mixed_runtime import MixedDtypeRuntime
from layer_streaming.pipeline import DeviceLease
from layer_streaming.execution_plan import TransferTensor, TransferUnit


class Fence:
    def __init__(self):
        self.recorded = []
    def record(self,stream):
        self.recorded.append(stream)
class Stream:
    def __init__(self): self.waited=[]
    def wait_event(self,event): self.waited.append(event)


def unit(n):
    shard=TransferTensor(f"w{n}","dense",n*32,16,0,"dense")
    return TransferUnit(f"u{n}",n,"mlp",(shard,),32,0)


class WeightConsumerCPU(unittest.TestCase):
    def run_rows(self, rows):
        # Actual runtime copy calls on CPU tensors, stand-ins for streams/events.
        units=(unit(0),unit(1)); owners=tuple(rows)
        rt=object.__new__(MixedDtypeRuntime);rt.transfer_slots=[torch.empty(32,dtype=torch.uint8)]
        rt.device=torch.device("cpu");rt.profile=False;rt.copy_stream=Stream()
        rt.ready_events=[Fence() for u in units]
        led=rt._transfer_ledger=WeightTransferLedger(units,"cpu",7,owners,detailed=True)
        current=torch.tensor(rows,dtype=torch.float32)[:,None].expand(-1,2).clone()
        free=None; expect=current
        mats=(torch.tensor([[1.,-2.],[2.,3.]]),torch.tensor([[-1.,4.],[3.,0.]]))
        with patch("torch.cuda.device",lambda *_:nullcontext()),patch("torch.cuda.stream",lambda *_:nullcontext()):
            for i,(u,mat) in enumerate(zip(units,mats)):
                payload=mat.view(torch.uint8).reshape(-1)
                src=torch.cat((payload,torch.zeros(16,dtype=torch.uint8))) if not i else ((0,payload),)
                ev=rt._submit_copy(S(index=i,unit=u,source=src),DeviceLease(0,free))
                self.assertTrue(ev.recorded)
                w=rt.transfer_slots[0][:16].view(torch.float32).reshape(2,2)
                current=current @ w
                expect=expect @ mat
                led.gemm(u.unit_id,"w"+str(i),owners,len(owners))
                free=Fence();free.record("cpu-compute");led.consumed(u.unit_id,ev,free)
        self.assertTrue(torch.equal(current,expect));self.assertEqual(len(rt.copy_stream.waited),1)
        return current,led.finish()

    def test_frozen_cold_packed_matches_serial_actual_copy_sites(self):
        packed,res=self.run_rows((1,3,7));serial=[self.run_rows((i,)) for i in (1,3,7)]
        self.assertTrue(torch.equal(packed,torch.cat([r[0] for r in serial])))
        self.assertEqual(res["payload_bytes"],48)
        self.assertEqual(res["commands"],2)
        self.assertEqual(sum(r[1]["payload_bytes"] for r in serial),144)
        self.assertEqual(res["entries"][1]["consumers"]["w1"],[((1,3,7),3)])

    def test_cancel_and_delayed_fence_do_not_recycle_owner(self):
        a,b=unit(0),unit(1);led=WeightTransferLedger((a,b),"cpu",7,(1,2))
        entry=led.start(a,DeviceLease(0),object())
        with self.assertRaises(RuntimeError): led.start(b,DeviceLease(0),object())
        with self.assertRaises(ValueError):led.start(a,DeviceLease(1),object())
        with self.assertRaises(RuntimeError):led.finish()
        entry.commands=1;ready=Fence();led.submitted(entry,ready);free=Fence()
        with self.assertRaises(RuntimeError):led.consumed(a.unit_id,Fence(),free)
        led.consumed(a.unit_id,ready,free)
        with self.assertRaises(RuntimeError):led.start(b,DeviceLease(0,Fence()),object())
        led.start(b,DeviceLease(0,free),object())
        with self.assertRaises(RuntimeError):led.finish()
