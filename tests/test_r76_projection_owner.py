"""Owner identity is checked before looking up a stream, request, replica or live work item."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig
from layer_streaming.batch_generation import run_batch_work_item
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.data_parallel import DataParallelScheduler
from layer_streaming.kv.api import FixedBatchKVCache
from layer_streaming.service import StreamingBatchService
from tests.test_batch_scheduler import FakeKVRuntime


class OwnerIdentity(TestCase):
    options = dict(sampling=SamplingConfig(max_new_tokens=2))
    aliases = (True, 1.0, 1.875, "1", np.bool_(True), torch.tensor(1))

    def scheduler(self):
        sched = ContinuousBatchScheduler.scheduled(
            FakeKVRuntime(), NS(top_k=2, kv_cache=None), NS(device=torch.device("cpu")))
        self.addCleanup(sched.close)
        return sched

    def test_active_and_terminal_aliases_never_release_or_retire_owner(self):
        sched = self.scheduler()
        for bad in self.aliases:
            with self.assertRaises(ValueError):
                sched.submit(bad, [3], **self.options)
        self.assertFalse(sched.requests)
        req = sched.submit(np.int64(1), [3], **self.options)
        self.assertIs(type(req.request_id), int)
        self.assertEqual(sched.admit(), [1])
        for bad in self.aliases:
            for method in (sched.cancel, sched.completion_won, sched.can_retry_cancel):
                with self.subTest(bad=bad, call=method.__name__), self.assertRaises(ValueError):
                    method(bad)
        self.assertEqual(req.status, "active")
        self.assertFalse(sched.kv_runtime.released)
        sched.cancel(np.int64(1))
        for bad in self.aliases:
            with self.assertRaises(ValueError):
                sched.retire(bad)
        self.assertIs(sched.requests[1], req)
        self.assertEqual(sched.retire(1), "cancelled")
        self.assertEqual(sched.kv_runtime.released, [1])
        fresh = sched.submit(1, [2], **self.options)
        self.assertIsNot(fresh, req)

    def test_stream_boundaries_and_replica_map(self):
        pool = DataParallelScheduler([self.scheduler(), self.scheduler()])
        svc = StreamingBatchService(pool)
        self.addCleanup(svc.close)
        svc.submit(None, [3], **self.options)
        for bad in self.aliases:
            for call in (pool.cancel, pool.retire, svc.cancel, svc.release_stream,
                         lambda key: next(svc.events(key)), lambda key: next(svc.stream(key)), svc.collect,
                         lambda key: pool.submit(key, [2], **self.options),
                         lambda key: svc.submit(key, [2], **self.options)):
                with self.subTest(bad=bad, call=call.__name__), self.assertRaises(ValueError):
                    call(bad)
        self.assertEqual(pool.owners, {1: 0})
        self.assertEqual(pool.next_replica, 1)
        self.assertEqual(list(svc.streams), [1])
        self.assertTrue(svc.streams[1].empty())
        self.assertFalse(svc.completed)
        svc.submit(np.int64(2), [4], **self.options)
        self.assertEqual(pool.owners, {1: 0, 2: 1})
        svc.release_stream(2)
        svc.release_stream(1)
        self.assertFalse(pool.owners or svc.streams)

    def test_http_auto_id_respects_same_limit_under_lock(self):
        svc = StreamingBatchService(self.scheduler())
        self.addCleanup(svc.close)
        body = dict(prompt_tokens=[1], sampling={"max_new_tokens": 2})
        last = 2**63 - 2
        svc.submit_body(dict(body, request_id=last - 1), 0.)
        self.assertEqual(svc.submit_body(body, 0.).request_id, last)
        for request in (body, dict(body, request_id=last+1), dict(body, request_id=True)):
            with self.assertRaisesRegex(ValueError, "request_id"):
                svc.submit_body(request, 0.)
        self.assertEqual(svc.last_request_id, last)
        for key in (last, last - 1):
            svc.release_stream(key)
        self.assertFalse(svc.streams)
        # The HTTP frame limit is not a new limit for an in-process Python queue.
        svc.submit(None, [2], **self.options)
        svc.release_stream(last + 1)

    def test_work_and_metadata_reject_equal_value_aliases_before_dispatch(self):
        state = NS(request_id=1, sequence_length=0, _generation=1, version=0)
        states = (state,)
        executor = NS(kv_cache=FixedBatchKVCache(NS(), states), begin=Mock())
        meta = WorkItemMeta.capture("prefill", states, (1,))
        for bad in self.aliases:
            with self.assertRaises(ValueError):
                run_batch_work_item(executor, NS(device="cpu"), [bad], [[2]], [[0]])
            with self.assertRaises(ValueError):
                replace(meta, request_ids=(bad,)).check_live(states)
        executor.begin.assert_not_called()
        for values in (dict(starts=(False,)), dict(query_lengths=(True,)),
                       dict(generations=((True, 0),)), dict(generations=((1, False),))):
            with self.assertRaises(ValueError):
                replace(meta, **values).check_live(states)
        state.version = 1
        meta.check_owners(states)
        with self.assertRaises(ValueError):
            meta.check_live(states)

    def test_bad_credit_cannot_launch_or_quarantine_a_window(self):
        window = Mock()
        queue = NS(_window=window, _schedule=NS(capability=NS(phase_separated=True)), _window_step=Mock())
        queue._validate_consumer_demand = lambda ids: ContinuousBatchScheduler._validate_consumer_demand(queue, ids)
        for alias in self.aliases:
            with self.assertRaises(ValueError):
                ContinuousBatchScheduler.step(queue, consumer_demand=frozenset((alias,)))
        queue._window_step.assert_not_called()
        credit = frozenset((1, 2))
        ContinuousBatchScheduler.step(queue, consumer_demand=credit)
        queue._window_step.assert_called_once_with(credit)
