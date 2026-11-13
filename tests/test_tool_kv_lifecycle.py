"""Public tool requests release paged KV state on setup failures."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import benchmark, soak_tiny


class ToolKVLifecycleTest(unittest.TestCase):
    def test_benchmark_executor_setup_failure_releases_request(self):
        manager = Mock()
        manager.create_request.return_value = Mock()
        runtime = SimpleNamespace(plan=object())
        config = SimpleNamespace(vocab_size=32)
        args = SimpleNamespace(prefill_tokens=2, decode_tokens=1)
        with patch.object(benchmark, "compute_dtype", return_value=None), patch.object(
            benchmark, "Llama31DecodeExecutor", side_effect=RuntimeError("setup failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "setup failed"):
                benchmark.execute_request(runtime, object(), None, manager, config, args)
        manager.release.assert_called_once_with(manager.create_request.return_value)

    def test_soak_executor_setup_failure_releases_request(self):
        manager = Mock()
        manager.create_request.return_value = Mock()
        runtime = SimpleNamespace(plan=object())
        config = SimpleNamespace(vocab_size=32)
        with patch.object(soak_tiny, "compute_dtype_for_plan", return_value=None), patch.object(
            soak_tiny, "Llama31DecodeExecutor", side_effect=RuntimeError("setup failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "setup failed"):
                soak_tiny.run_tokens(
                    runtime, object(), None, manager, config, 1, 0,
                    sample_every=1, sample_start=0,
                )
        manager.release.assert_called_once_with(manager.create_request.return_value)


if __name__ == "__main__":
    unittest.main()
