import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig
from layer_streaming import batch_scheduler
from layer_streaming.data_parallel import DataParallelScheduler
from tests.test_batch_scheduler import FakeKVRuntime


class DataParallelTest(unittest.TestCase):
    def replicas(self):
        schedulers = []
        runtimes = []
        for _ in range(2):
            kv = FakeKVRuntime()
            schedulers.append(ContinuousBatchScheduler(
                kv, SimpleNamespace(top_k=2, kv_cache=None),
                SimpleNamespace(device=torch.device("cpu")),
            ))
            runtimes.append(kv)
        return DataParallelScheduler(schedulers), runtimes

    def test_round_robin_ownership_and_cancel(self):
        pool, kv = self.replicas()
        config = SamplingConfig(top_k=1, max_new_tokens=2)
        for request_id in range(4):
            pool.submit(request_id, [request_id + 1], sampling=config)
        self.assertEqual(pool.owners, {0: 0, 1: 1, 2: 0, 3: 1})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pool.submit(0, [1], sampling=config)
        pool.replicas[0].admit()
        self.assertEqual(pool.cancel(0).status, "cancelled")
        self.assertEqual(kv[0].released, [0])
        self.assertEqual(kv[1].released, [])
        self.assertEqual(pool.retire(0), "cancelled")
        self.assertNotIn(0, pool.owners)
        self.assertNotIn(0, pool.replicas[0].requests)

    def test_one_replica_failure_does_not_cancel_other(self):
        pool, kv = self.replicas()
        config = SamplingConfig(top_k=1, max_new_tokens=1)
        pool.submit(10, [1], sampling=config)
        pool.submit(11, [2], sampling=config)

        def work(executor, runtime, request_ids, tokens, positions):
            if 10 in request_ids:
                raise RuntimeError("replica 0 failed")
            for state, submitted in zip(executor.kv_cache.states, tokens):
                state.sequence_length += len(submitted)
            return {
                request_id: (torch.tensor([2.0, 1.0]), torch.tensor([5, 2]))
                for request_id in request_ids
            }

        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=work):
            result = pool.step()
        self.assertEqual(result.emitted, {11: 5})
        self.assertIn("replica 0 failed", str(result.failures[0]))
        self.assertEqual(kv[0].released, [10])
        self.assertEqual(kv[1].released, [11])

    def test_stream_service_close_releases_active_and_queued_then_retires(self):
        from layer_streaming.service import StreamingBatchService

        pool, kv = self.replicas()
        svc = StreamingBatchService(pool)
        config = SamplingConfig(max_new_tokens=2)
        for rid in (1, 2):
            svc.submit(rid, [rid], sampling=config)
        for replica in pool.replicas:
            replica.admit()
        for rid in (3, 4):
            svc.submit(rid, [rid], sampling=config)
        svc.close()
        svc.close()
        self.assertFalse(svc.is_ready())
        self.assertEqual(pool.shutdown_state, "closed")
        self.assertTrue(all(child.closed for child in pool.replicas))
        self.assertEqual([item.released for item in kv], [[1], [2]])
        self.assertEqual(pool.owners, {1: 0, 2: 1, 3: 0, 4: 1})
        for rid in (1, 2, 3, 4):
            self.assertEqual(svc.streams[rid].get_nowait(), ("done", {"status": "cancelled"}))
            svc.release_stream(rid)
        self.assertFalse(pool.owners or svc.streams or svc.cleanup_errors)
        self.assertFalse(any(child.requests for child in pool.replicas))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.submit(5, [1], sampling=config)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            pool.step()

    def test_close_preserves_failed_owners_and_retries_only_incomplete_ranks(self):
        pool, kv = self.replicas()
        for rid in (1, 2):
            pool.submit(rid, [rid], sampling=SamplingConfig(max_new_tokens=2))
        for replica in pool.replicas:
            replica.admit()
        other = pool.replicas[1]
        with patch.object(other, "close", wraps=other.close) as closed:
            with patch.object(kv[0], "quiesce", side_effect=RuntimeError("unsettled")):
                with self.assertRaisesRegex(RuntimeError, "replica shutdown") as failure:
                    pool.close()
            self.assertEqual(set(failure.exception.replica_failures), {0})
            self.assertEqual(pool.shutdown_state, "close_failed")
            self.assertEqual(pool.owners, {1: 0, 2: 1})
            self.assertEqual([item.released for item in kv], [[], [2]])
            self.assertEqual(pool.retire(2), "cancelled")
            with self.assertRaises(RuntimeError):
                pool.retire(1)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                pool.step()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                pool.submit(3, [1], sampling=SamplingConfig(max_new_tokens=2))
            pool.close()
            pool.close()
            closed.assert_called_once_with()
        self.assertEqual(pool.retire(1), "cancelled")
        self.assertFalse(pool.owners)
        self.assertEqual([item.released for item in kv], [[1], [2]])
        self.assertEqual(pool.shutdown_state, "closed")


if __name__ == "__main__":
    unittest.main()
