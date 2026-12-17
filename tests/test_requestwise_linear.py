"""Validate independent GEMM shape without restarting the streamed slot."""
from types import SimpleNamespace
import unittest

import torch

from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.llama31 import Llama31DecodeExecutor


class RequestwiseLinearTests(unittest.TestCase):
    def test_ragged_partition_preserves_shape_and_single_profiler_span(self):
        executor = Llama31DecodeExecutor.__new__(Llama31DecodeExecutor)
        executor.kv_cache = RaggedBatchKVCache(
            None, [SimpleNamespace(request_id=i) for i in range(3)]
        ).set_work_item((2, 1, 3))
        executor.requestwise_linear = True
        spans = []
        executor.linear_profile_callback = lambda phase, key: spans.append((phase, key))
        executor.linear_trace_callback = None
        calls = []
        weights = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        data = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)

        def execute(part):
            calls.append(tuple(part.shape))
            return torch.nn.functional.linear(part, weights)

        same_slot = SimpleNamespace(execute=execute)
        actual = executor._linear(0, "q_proj", data, same_slot)
        self.assertTrue(torch.equal(actual, torch.nn.functional.linear(data, weights)))
        self.assertEqual(calls, [(1, 2, 4), (1, 1, 4), (1, 3, 4)])
        key = "model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(spans, [("start", key), ("end", key)])

        executor.requestwise_linear = False
        calls.clear()
        self.assertTrue(torch.equal(executor._linear(0, "q_proj", data, same_slot), actual))
        self.assertEqual(calls, [(1, 6, 4)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
