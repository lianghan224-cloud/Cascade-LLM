"""A batch work item invokes the dense runtime once for all requests."""

from types import SimpleNamespace
import unittest

import torch

from layer_streaming import run_batch_work_item
from layer_streaming.kv import FixedBatchKVCache, RaggedBatchKVCache
from layer_streaming.mixed_runtime import MixedDtypeRuntime
from layer_streaming.parallel_topology import LocalLayerKVCache


class FakeExecutor:
    def __init__(self, cache):
        self.kv_cache = cache
        self.inputs = []

    def begin(self, input_ids, position_ids, output_positions=None):
        self.inputs.append((input_ids.clone(), position_ids.clone(), output_positions))
        return SimpleNamespace(input_ids=input_ids, selected=output_positions)

    def finish(self, state):
        count = len(self.kv_cache.states)
        shape = (1, count, 2) if state.selected is not None else (count, 1, 2)
        state.topk_values = torch.ones(shape)
        state.topk_indices = torch.arange(count).reshape(-1, 1).expand(count, 2)
        if state.selected is not None:
            state.topk_indices = state.topk_indices.unsqueeze(0)
        else:
            state.topk_indices = state.topk_indices.unsqueeze(1)
        return state


class SpyRuntime:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0

    def run(self, executor, state):
        self.calls += 1
        return state


class BatchWorkItemTest(unittest.TestCase):
    def test_rank_local_ragged_cache_preserves_batch_contract(self):
        base = self.make_cache(RaggedBatchKVCache, 2)
        base.append_only = lambda layer, key, value: layer
        rank = SimpleNamespace(layer_start=4, layer_stop=5)
        cache = LocalLayerKVCache(base, rank)
        executor = FakeExecutor(cache)
        runtime = SpyRuntime()
        result = run_batch_work_item(
            executor, runtime, (10, 11), ((1, 2), (3,)),
            ((0, 1), (0,)),
        )
        self.assertEqual(tuple(result), (10, 11))
        self.assertEqual(base.query_lengths, (2, 1))
        self.assertEqual(runtime.calls, 1)
        self.assertEqual(cache.append_only(4, None, None), 0)
        with self.assertRaisesRegex(ValueError, "not owned"):
            cache.append_only(3, None, None)

    def make_cache(self, kind, batch_size):
        if kind is RaggedBatchKVCache:
            return kind.legacy(None, [SimpleNamespace(request_id=i + 10) for i in range(batch_size)])
        cache = object.__new__(kind)
        cache.states = tuple(SimpleNamespace(request_id=index + 10) for index in range(batch_size))
        return cache

    def test_fixed_and_ragged_batches_use_one_runtime_call(self):
        for kind in (FixedBatchKVCache, RaggedBatchKVCache):
            for batch_size in (1, 2, 4, 8):
                with self.subTest(kind=kind.__name__, batch_size=batch_size):
                    cache = self.make_cache(kind, batch_size)
                    executor = FakeExecutor(cache)
                    runtime = SpyRuntime()
                    lengths = (
                        (2,) * batch_size if kind is FixedBatchKVCache
                        else tuple(index + 1 for index in range(batch_size))
                    )
                    tokens = [torch.arange(length) + 1 for length in lengths]
                    positions = [torch.arange(length) for length in lengths]
                    result = run_batch_work_item(
                        executor, runtime,
                        [state.request_id for state in cache.states], tokens, positions,
                    )
                    self.assertEqual(runtime.calls, 1)
                    self.assertEqual(tuple(result), tuple(state.request_id for state in cache.states))
                    self.assertEqual([result[key][1][0].item() for key in result], list(range(batch_size)))
                    if kind is RaggedBatchKVCache:
                        self.assertEqual(cache.query_lengths, lengths)
                        self.assertEqual(
                            executor.inputs[0][2],
                            tuple(sum(lengths[:index + 1]) - 1 for index in range(batch_size)),
                        )

    def test_mismatched_request_ids_fail_before_model_run(self):
        cache = self.make_cache(FixedBatchKVCache, 2)
        runtime = SpyRuntime()
        with self.assertRaisesRegex(ValueError, "request IDs"):
            run_batch_work_item(
                FakeExecutor(cache), runtime, (10, 99),
                ([1], [2]), ([0], [0]),
            )
        self.assertEqual(runtime.calls, 0)

    def test_each_dense_transfer_unit_is_prepared_once_for_batch(self):
        prepared = []

        class ImmediateEvent:
            def synchronize(self):
                return None

        class Store:
            def prepare_unit(self, unit, slot, reuse_event=None):
                prepared.append(unit)
                return SimpleNamespace(result=lambda timeout: object())

        mixed = object.__new__(MixedDtypeRuntime)
        mixed.streamed_units = tuple(range(4))
        mixed.slot_count = 1
        mixed.source_timeout_seconds = 1.0
        mixed.store = Store()
        from layer_streaming.transfer_owner import TransferSlotOwner
        mixed.transfer_slots=[object()]
        mixed.pipeline=SimpleNamespace(last_stats=None,owners=(TransferSlotOwner(mixed.transfer_slots[0]),))
        mixed._serial_ready=mixed._serial_free=None
        mixed._submit_copy = lambda prepared, lease: ImmediateEvent()
        mixed._consume = lambda ready, executor, state: (state, ImmediateEvent())

        class Runtime:
            device = torch.device("cpu")

            def run(self, executor, state):
                return MixedDtypeRuntime._run_without_prefetch(mixed, executor, state)[0]

        cache = self.make_cache(FixedBatchKVCache, 4)
        run_batch_work_item(
            FakeExecutor(cache), Runtime(),
            [state.request_id for state in cache.states],
            ([1], [2], [3], [4]), ([0], [0], [0], [0]),
        )
        self.assertEqual(prepared, [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
