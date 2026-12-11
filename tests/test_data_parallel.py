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


if __name__ == "__main__":
    unittest.main()
