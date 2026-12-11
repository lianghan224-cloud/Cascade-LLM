"""CPU-only startup accounting and staging rollback checks."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming import ExecutionPolicy, LlamaModelAdapter
from layer_streaming.mixed_vocab import MixedVocabStreamingRuntime
from layer_streaming.multi_dtype_store import MultiDtypeWeightStore
from tests.test_plan import tiny_config


class StartupMetricsTest(unittest.TestCase):
    def plan(self):
        return LlamaModelAdapter().build_execution_plan(
            tiny_config(num_hidden_layers=1), ExecutionPolicy(vocab_chunk_bytes=4096)
        )

    def test_staging_budget_bytes_and_fake_reuse_event(self):
        plan = self.plan()
        original_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return original_empty(*args, **kwargs)

        class FakeEvent:
            calls = 0

            def synchronize(self):
                self.calls += 1
                time.sleep(0.002)

        with patch("layer_streaming.multi_dtype_store.torch.empty", side_effect=cpu_empty):
            with MultiDtypeWeightStore(plan, "pinned_staging", staging_slot_count=2) as store:
                self.assertEqual(store.pinned_bytes, 2 * plan.slot_bytes)
                self.assertEqual(store.pageable_bytes,
                                 sum(region.bytes for region in plan.regions.values()))
                event = FakeEvent()
                unit = plan.units[0]
                source = store.prepare_unit(unit, 0, reuse_event=event).result(timeout=2)
                self.assertEqual(source.numel(), unit.transfer_bytes)
                stats = store.profile_stats()
                self.assertEqual(stats["staging_copy_count"], 1)
                self.assertEqual(stats["staging_copy_bytes"], unit.transfer_bytes)
                self.assertEqual(event.calls, 1)
                self.assertGreater(stats["staging_buffer_wait_sum_ms"], 0)
                self.assertGreaterEqual(stats["pageable_to_pinned_copy_sum_ms"], 0)
            self.assertEqual(store.resource_stats()["worker_thread_count"], 0)

    def test_lm_head_staging_waits_and_copies_with_fake_event(self):
        source = torch.arange(12, dtype=torch.float32).view(4, 3)
        runtime = MixedVocabStreamingRuntime.__new__(MixedVocabStreamingRuntime)
        runtime.store = SimpleNamespace(view=lambda name: source)
        runtime.vocab = SimpleNamespace(lm_head_name="lm_head.weight")
        runtime.head_staging_slots = [torch.zeros(2, 3)]

        class FakeEvent:
            calls = 0

            def synchronize(self):
                self.calls += 1
                time.sleep(0.002)

        event = FakeEvent()
        staged, wait_ms, copy_ms = runtime._head_source(1, 3, 0, event)
        torch.testing.assert_close(staged, source[1:3])
        self.assertEqual(event.calls, 1)
        self.assertGreater(wait_ms, 0)
        self.assertGreaterEqual(copy_ms, 0)
        self.assertEqual(staged.numel() * staged.element_size(), 24)

    def test_failed_arena_allocation_releases_partial_regions(self):
        plan = self.plan()
        original_empty = torch.empty
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise MemoryError("synthetic arena failure")
            kwargs.pop("pin_memory", None)
            return original_empty(*args, **kwargs)

        store = MultiDtypeWeightStore.__new__(MultiDtypeWeightStore)
        with patch("layer_streaming.multi_dtype_store.torch.empty", side_effect=fail_second):
            with self.assertRaisesRegex(MemoryError, "synthetic arena failure"):
                store.__init__(plan, "pinned_staging")
        self.assertTrue(store.resource_stats()["closed"])
        self.assertEqual(store.resource_stats()["region_count"], 0)
        self.assertEqual(store.resource_stats()["worker_thread_count"], 0)


if __name__ == "__main__":
    unittest.main()
