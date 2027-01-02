"""Partial H2D write simulated on CPU storage. No real driver/copy engine."""
from concurrent.futures import Future
from contextlib import nullcontext
import queue
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch
import torch
from layer_streaming.moe import ExpertCache,ExpertKey,ExpertResidencyManager,UnifiedResidentWeightBudget
from layer_streaming.moe.runtime import ExpertDeviceArena,ExpertTransferEngine
from layer_streaming.pipeline import StageLease

class CopyStream:
    def __init__(self): self.block=False
    def synchronize(self):
        if self.block: raise IOError("completion unproved")

class ExpertCopyFailure(unittest.TestCase):
    def setup_engine(self):
        k0,k1=ExpertKey(0,0),ExpertKey(0,1);mgr=ExpertResidencyManager()
        for k in (k0,k1): mgr.register(k)
        cache=ExpertCache(mgr,UnifiedResidentWeightBudget(8,0))
        arena=object.__new__(ExpertDeviceArena);arena.capacity_bytes=8
        arena.arena=torch.full((8,),42,dtype=torch.uint8)
        arena._allocations={};arena._free=[(0,8)]
        arena.allocate(k0,8);cache.reserve(k0,8)
        mgr.mark_inflight(k0);mgr.mark_ready(k0,location="cpu-buffer",ready_event=object())
        cache.mark_ready(k0,location="cpu-buffer",ready_event=object());mgr.acquire(k0);mgr.release(k0)
        q=queue.Queue();q.put(StageLease(0))
        source=((0,torch.tensor([3,4],dtype=torch.uint8)),(7,torch.ones(3,dtype=torch.uint8)))
        f=Future();f.set_result(source)
        e=object.__new__(ExpertTransferEngine)
        for key,val in dict(cache=cache,arena=arena,residency=mgr,temporary_cache=None,
            temporary_arena=None,runtime=S(pipeline=S(staging_queue=q),source_timeout_seconds=1),
            _tickets={},_closed=False,profile=False,_copy_quarantine={},store=S(prepare_unit=lambda *a,**k:f),
            host_stage_wait_ms=0.,copy_stream=CopyStream(),device="cpu",workspace=None).items():
            setattr(e,key,val)
        return e,k0,k1,q

    def run_fault(self, block):
        e,k0,k1,q=self.setup_engine()
        e.copy_stream.block=block
        unit=S(transfer_bytes=8)
        with patch("torch.cuda.device",lambda *_:nullcontext()),patch("torch.cuda.stream",lambda *_:nullcontext()),patch("torch.cuda.Event",return_value=object()):
            with self.assertRaises((RuntimeError,IOError)):e.submit(k1,unit)
        self.assertEqual(e.arena.arena[:2].tolist(),[3,4])
        self.assertFalse(e.cache.contains(k0),"overwritten victim cannot become a cache hit")
        if block:
            self.assertEqual(len(e._copy_quarantine),1)
            self.assertEqual(q.qsize(),0)
            with self.assertRaisesRegex(RuntimeError,"quarantined"): e.submit(k1,unit)
            with self.assertRaises(IOError):e.close()
            self.assertTrue(e.arena._allocations)
            e.copy_stream.block=False
            e.close()
            self.assertEqual(q.qsize(),1)
            self.assertFalse(e._copy_quarantine)
        else:
            self.assertEqual(q.qsize(),1)
            self.assertFalse(e.arena._allocations)
    def test_drained_partial_copy_does_not_reinstate_victim(self): self.run_fault(False)
    def test_unproved_partial_copy_held_until_retry(self): self.run_fault(True)
