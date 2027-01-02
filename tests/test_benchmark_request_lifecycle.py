"""CPU check for benchmark request execution and release."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools import benchmark


class BenchmarkRequestLifecycleTest(unittest.TestCase):
    def test_synthetic_tokens_run_as_one_session_and_release_request(self):
        calls = []

        class Manager:
            page_pool = SimpleNamespace(allocated_pages=0)

            def create_request(self, limit):
                calls.append(("create", limit))
                return SimpleNamespace()

            def release(self, state):
                calls.append(("release", state))

            def quiesce(self):
                calls.append(("quiesce",))

        class Executor:
            def __init__(self, config, resident, *, kv_cache, **kwargs):
                self.kv_cache = kv_cache

            def begin(self, input_ids):
                return SimpleNamespace(input_ids=input_ids)

            def finish(self, state):
                calls.append(("finish", state.input_ids.tolist()))
                return state

            def close(self):
                calls.append(("executor_close",))

        class Runtime:
            device = torch.device("cpu")
            plan = SimpleNamespace()
            last_profile = {"wall_ms": 1.0}

            def run(self, executor, state):
                calls.append(("run", state.input_ids.tolist()))
                return state

        with patch("layer_streaming.llama31.Llama31DecodeExecutor", Executor), patch.object(
            benchmark, "compute_dtype", return_value=torch.float32
        ), patch.object(torch.cuda, "synchronize"):
            profiles, vocab_profiles, _, latencies = benchmark.execute_request(
                Runtime(), {}, None, Manager(),
                SimpleNamespace(model_type="llama", vocab_size=20),
                SimpleNamespace(prefill_tokens=2, decode_tokens=2),
            )

        self.assertEqual(
            [item[1] for item in calls if item[0] == "run"],
            [[[1, 5]], [[4]], [[5]]],
        )
        self.assertEqual(len(profiles), 3)
        self.assertEqual(len(vocab_profiles), 3)
        self.assertEqual(len(latencies), 2)
        self.assertEqual(len([item for item in calls if item[0] == "release"]), 1)
        self.assertEqual(calls[-1], ("executor_close",))


if __name__ == "__main__":
    unittest.main()
