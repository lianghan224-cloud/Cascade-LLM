"""Run genuine GenerationSession and CPU paged attention, using known per-token values."""
from types import SimpleNamespace
import unittest

import torch

from layer_streaming import GenerationSession, SamplingConfig
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.api import RequestKVCacheV1


class MarkedExecutor:
    top_k = 1
    config = SimpleNamespace(vocab_size=128)

    def __init__(self, cache):
        self.kv_cache = cache
        self.history = []
        self.rows = []

    def begin(self, ids):
        return SimpleNamespace(ids=ids)

    def run(self, executor, step):
        cache = self.kv_cache
        ids = step.ids[0].tolist()
        start = len(self.history)
        self.history.extend(ids)
        positions = torch.arange(start, len(self.history))[None]
        if cache.work_item_meta is not None:
            positions = cache.create_work_positions("cpu")
        for layer in (0, 1):
            key = torch.zeros(1, 1, len(ids), 8, dtype=torch.bfloat16)
            values = key.clone()
            values[..., 0] = step.ids + layer
            cache.append_only(layer, key, values)
            y = cache.attend(layer, key, position_ids=positions)
            # Every allowed key has zero score. Future and unwritten positions are invisible.
            reference = [sum(self.history[:j])/j + layer for j in range(start+1, len(self.history)+1)]
            torch.testing.assert_close(y[0, 0, :, 0], torch.tensor(reference, dtype=y.dtype), atol=0, rtol=0)
            self.rows.append((cache.runtime.dispatcher.last_decision["workload"], layer,
                              positions[0].tolist(), cache.state.sequence_length,
                              cache.state.pending_append is not None))
        return step

    def finish(self, step):
        step.topk_values = torch.ones(1, 1, 1)
        step.topk_indices = torch.tensor([[[7]]])
        return step


class ExplicitSessionPhase(unittest.TestCase):
    def test_same_one_token_can_be_prefill_or_decode(self):
        for planned in (False, True):
            for cut in (15, 16, 17):
                with self.subTest(planned=planned, cut=cut), PagedKVRuntime(
                    2, 1, 1, 8, 2, 16, device="cpu", dtype=torch.bfloat16, allow_reference=True
                ) as kv:
                    cache = RequestKVCacheV1(kv, kv.create_request(32, 1))
                    runner = MarkedExecutor(cache)
                    checks = []
                    if planned:
                        runner.backend_phase_plan = SimpleNamespace(
                            check_item=lambda item, grouped: checks.append((item.phase, item.query_lengths)))
                    with GenerationSession(runner, runner, SamplingConfig(top_k=1, max_new_tokens=4)) as session:
                        prompt = list(range(1, cut+1))
                        session.prefill(prompt)
                        session.continue_prefill([7])
                        self.assertEqual(session.generated_tokens, [])
                        for _ in range(2):
                            self.assertEqual(session.decode_one().item(), 7)
                        self.assertEqual(session.token_history, prompt+[7, 7, 7])
                        self.assertEqual(runner.history, prompt+[7, 7])
                        self.assertIsNone(cache.work_item_meta)
                        self.assertEqual(checks, [("prefill", (cut,)), ("prefill", (1,)),
                                                  ("decode", (1,))] if planned else [])
                        expected = [(kind, layer, list(range(start, end)),
                                     start if layer == 0 else end, layer == 0)
                                    for kind, start, end in (("full_prefill", 0, cut),
                                                             ("short_suffix", cut, cut+1),
                                                             ("decode", cut+1, cut+2))
                                    for layer in (0, 1)]
                        self.assertEqual(runner.rows, expected)
                    self.assertEqual(kv.page_pool.free_pages, 2)

    def test_benchmark_measures_preset_decode(self):
        from unittest.mock import patch
        from tools import benchmark

        for planned in (False, True):
            with self.subTest(planned=planned), PagedKVRuntime(
                2, 1, 1, 8, 2, 16, device="cpu", dtype=torch.bfloat16, allow_reference=True
            ) as kv:
                runner = MarkedExecutor(None)
                runner.plan = object()
                runner.device = torch.device("cpu")
                runner.last_profile = {}
                runner.close = lambda: None
                checks = []
                if planned:
                    runner.backend_phase_plan = SimpleNamespace(
                        check_item=lambda item, grouped: checks.append((item.phase, item.starts)))

                def build(config, resident, *, kv_cache, **kwargs):
                    runner.kv_cache = kv_cache
                    return runner

                with patch.object(benchmark, "compute_dtype", return_value=torch.bfloat16), \
                        patch.object(torch.cuda, "synchronize"):
                    profiles, _, _, latencies = benchmark.execute_request(
                        runner, {}, None, kv, runner.config,
                        SimpleNamespace(prefill_tokens=2, decode_tokens=2),
                        backend_plan=SimpleNamespace(factory=lambda: build))
                self.assertEqual((len(profiles), len(latencies)), (3, 2))
                self.assertEqual(runner.history, [1, 5, 4, 5])
                self.assertEqual(kv.page_pool.free_pages, 2)
                self.assertEqual(checks, [("prefill", (0,)), ("decode", (2,)),
                                          ("decode", (3,))] if planned else [])
                self.assertEqual([row[0] for row in runner.rows], ["full_prefill"]*2+["decode"]*4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
