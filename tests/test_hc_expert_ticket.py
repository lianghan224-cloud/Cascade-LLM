"""Run real residency/cache transition code with CPU allocations and capture fences."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import torch
from layer_streaming.moe.runtime import ExpertTransferEngine,ExpertTransferTicket,ExpertScheduler


class ExpertTickets(unittest.TestCase):
    def bound(self):
        from tests.test_moe_residency_cache import ExpertCacheTest
        base=ExpertCacheTest();base.setUp()
        cache,key,unit=base._cache(1),base.keys[0],object()
        entry=cache.reserve(key,10);base.manager.mark_inflight(key)
        dst=torch.empty(10,dtype=torch.uint8); ready=Mock()
        base.manager.attach_inflight(key,dst,ready)
        engine=ExpertTransferEngine.__new__(ExpertTransferEngine)
        engine._closed=False;engine.cache=cache;engine.residency=base.manager
        engine.arena=SimpleNamespace(bytes_view=lambda _:dst.view(-1),free=Mock())
        engine.compute_stream=Mock();engine.weight_views=Mock(return_value="views")
        ticket=ExpertTransferTicket(key,unit,entry,ready,0,0)
        engine._tickets={key:ticket}
        return engine,ticket,dst

    def test_stale_or_same_fields_foreign_cannot_activate_or_cancel(self):
        e,t,_=self.bound();fake=replace(t)
        for action in (lambda:e.activate(fake),lambda:ExpertScheduler(e,lambda _:None)._cancel_tickets([fake])):
            with self.assertRaisesRegex(RuntimeError,"stale|foreign"):action()
            self.assertIs(e._tickets[t.key],t)
            self.assertIs(e.residency.require(t.key).ready_event,t.ready_event)
            t.ready_event.synchronize.assert_not_called()
            e.compute_stream.wait_event.assert_not_called()
        self.assertEqual(e.activate(t),"views")
        e.compute_stream.wait_event.assert_called_once_with(t.ready_event)
        with self.assertRaisesRegex(RuntimeError,"stale|foreign"):e.activate(t)

    def test_correct_ticket_wrong_inflight_destination_or_unit_rejected(self):
        e,t,dst=self.bound()
        with self.assertRaisesRegex(RuntimeError,"unit"):e.submit(t.key,object())
        self.assertIs(e.submit(t.key,t.unit),t)
        e.arena.bytes_view=lambda _:dst.clone()
        with self.assertRaisesRegex(RuntimeError,"destination"):e.activate(t)
        e.compute_stream.wait_event.assert_not_called()
        self.assertIs(e._tickets[t.key],t)
