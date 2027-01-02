"""Cross-path ownership contracts, guarded CPU and explicit simulator only."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from layer_streaming.transfer_owner import TransferSlotOwner, drain_legacy_buffers, _LEGACY_DRAIN_QUARANTINE


class SlotContracts(unittest.TestCase):
    def test_two_pools_stale_copy_fence_and_pointer(self):
        buf=torch.empty(8,dtype=torch.uint8); other=buf.clone()
        a,b=TransferSlotOwner(buf),TransferSlotOwner(other)
        one=a.begin(buf,None); foreign=b.begin(other,None)
        with self.assertRaisesRegex(RuntimeError,"busy"):a.begin(buf,None)
        ready,free=object(),object()
        a.submitted(one,ready)
        for t,src,event in ((foreign,buf,ready),(one,other,ready),(one,buf,object())):
            with self.subTest(t=t),self.assertRaises(RuntimeError):a.consume(t,src,event)
        a.consume(one,buf,ready)
        with self.assertRaises(RuntimeError):a.consume(one,buf,ready)
        a.release(one,free)
        with self.assertRaises(RuntimeError):a.begin(buf,object())
        two=a.begin(buf,free)
        self.assertGreater(two.generation,one.generation)
        with self.assertRaises(RuntimeError):a.release(one,free)
        a.quarantine(two)
        with self.assertRaises(RuntimeError):a.begin(buf,free)
        # Same Python tensor object with swapped allocation is not valid.
        guard=TransferSlotOwner(buf); buf.set_(other)
        with self.assertRaisesRegex(RuntimeError,"pointer changed"):guard.begin(buf,None)

    def test_qwen4_real_simulator_refuses_substituted_slot_before_copy(self):
        from tests.test_qwen4_streaming_binding import fixture,plan
        from layer_streaming.qwen4_transfer import make_transport
        c,_=fixture();tr=make_transport(plan(c,slots=1,prefetch=False).transfer,device="sim")
        before=tr.counters.copy()
        tr._slots[0].dev=tr._slots[0].dev.clone()
        try:
            with self.assertRaisesRegex(RuntimeError,"allocation"):
                tr.submit([("x",torch.ones(1))],"fixture")
            self.assertTrue(tr.quarantined)
            self.assertEqual(tr.counters,before)
        finally: tr.close()

    def test_legacy_close_retains_source_until_both_streams_proven(self):
        arena=object();r=SimpleNamespace(store=SimpleNamespace(arena=arena),pipeline=Mock(),copy_stream=Mock(),compute_stream=Mock())
        r.compute_stream.synchronize.side_effect=RuntimeError("incomplete")
        with self.assertRaisesRegex(RuntimeError,"incomplete"):drain_legacy_buffers(r)
        self.assertIs(_LEGACY_DRAIN_QUARANTINE[id(r)][1],arena)
        r.pipeline.forget_drained_slots.assert_not_called()
        r.store.arena=None
        r.compute_stream.synchronize.side_effect=None
        drain_legacy_buffers(r)
        self.assertNotIn(id(r),_LEGACY_DRAIN_QUARANTINE)
        r.pipeline.forget_drained_slots.assert_called_once()

class SerialTransfers(unittest.TestCase):
    def test_no_prefetch_two_steps_reuse_final_fence_then_refuse_wrong_allocation(self):
        from layer_streaming.mixed_runtime import MixedDtypeRuntime
        from tests.test_no_prefetch_runtime import _Event, _Store
        trace=[];r=MixedDtypeRuntime.__new__(MixedDtypeRuntime)
        r.slot_count=1;r.source_timeout_seconds=1;r.store=_Store(trace)
        r.streamed_units=(SimpleNamespace(unit_id="u"),);r.transfer_slots=[object()]
        r.pipeline=SimpleNamespace(owners=(TransferSlotOwner(r.transfer_slots[0]),))
        r._serial_ready=r._serial_free=None
        calls=[]
        def copy(prepared,lease):
            calls.append(lease.reuse_event)
            return _Event("copy",trace)
        r._submit_copy=copy
        leases=[]
        def consume(ready,cb,state):
            leases.append(ready.ownership.generation)
            return [*state,ready.unit.unit_id],_Event("free",trace)
        r._consume=consume
        a,f=r._run_without_prefetch(None,[]);b,_=r._run_without_prefetch(None,a)
        self.assertEqual(b,["u","u"]);self.assertEqual(leases,[1,2])
        self.assertIsNone(calls[0]);self.assertIs(calls[1],f)
        r.transfer_slots[0]=object()
        with self.assertRaisesRegex(RuntimeError,"allocation"):r._run_without_prefetch(None,b)
        self.assertEqual(len(calls),2)
