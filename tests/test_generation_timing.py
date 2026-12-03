"""C6 outer wall boundaries and comparison eligibility."""

import unittest
from types import SimpleNamespace

from layer_streaming.service import StreamingBatchService
from layer_streaming.timing import (GenerationTiming,
                                    compare_complete_generations,
                                    measure_complete_generation)


class FakeClock:
    def __init__(self):
        self.value = 0.0
        self.syncs = []

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds

    def synchronize(self):
        self.syncs.append(self.value)


class GenerationTimingTest(unittest.TestCase):
    def test_init_wait_sample_and_complete_generation_have_distinct_boundaries(self):
        clock = FakeClock()
        timing = GenerationTiming({"checkpoint_revision": "rev1", "host_mode": "full_pinned"},
                                  clock=clock, synchronize=clock.synchronize)
        clock.advance(5)  # Arena and pinned allocation, checkpoint fill, KV.
        self.assertEqual(timing.ready()["initialization_seconds"], 5)
        request = timing.request()
        clock.advance(2)  # Queue and staging wait.
        clock.advance(3)  # Prefill returned; no output sampled yet.
        self.assertIsNone(request.as_dict()["request_ttft_seconds"])
        clock.advance(1)  # Sampled token is now deliverable.
        request.first_token()
        clock.advance(2)
        request.next_token()
        clock.advance(1)
        record = request.end(2)
        self.assertEqual(record["warm_ttft_seconds"], 6)
        self.assertEqual(record["cold_first_token_seconds"], 11)
        self.assertEqual(record["generation_seconds"], 9)
        self.assertEqual(record["output_tokens_per_second"], 2 / 9)
        self.assertEqual(record["decode_tokens_per_second"], 1 / 2)
        self.assertEqual(len(clock.syncs), 5)
        self.assertEqual(request.as_dict(), record)

    def test_modes_are_independent_and_wait_before_new_ready_is_ttft(self):
        clock = FakeClock()
        first = GenerationTiming({"host_mode": "full_pinned", "slots": 2}, clock=clock)
        clock.advance(8)
        first.ready()
        request = first.request()
        clock.advance(1)
        request.first_token()
        request.end(1)
        second = GenerationTiming({"host_mode": "pinned_staging", "slots": 2}, clock=clock)
        queued_at = clock()
        clock.advance(4)
        second.ready()
        waiting = second.request(start_at=queued_at)
        clock.advance(2)
        waiting.first_token()
        record = waiting.end(1)
        self.assertNotEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(second.initialization()["initialization_seconds"], 4)
        self.assertEqual(second.initialization()["reconfiguration"], "unsupported")
        self.assertEqual(record["request_ttft_seconds"], 6)
        self.assertIsNone(record["warm_ttft_seconds"])
        self.assertEqual(record["cold_first_token_seconds"], 6)

    def test_airllm_comparison_uses_actual_new_tokens_and_rejects_microbench(self):
        workload = {"checkpoint_revision": "rev1", "input_ids": [1, 2],
                    "max_new_tokens": 4, "sampling": "greedy", "batch": 1,
                    "dtype": "bf16", "gpu_budget_bytes": 16, "devices": [0]}
        cascade = {"measurement_kind": "complete_generate", "scope": "engine",
                   "workload": workload,
                   "actual_new_tokens": 3, "generation_seconds": 2.0,
                   "request_ttft_seconds": 0.5, "decode_tokens_per_second": 2.0}
        airllm = dict(cascade, generation_seconds=4.0)
        result = compare_complete_generations(cascade, airllm)
        self.assertEqual(result["cascade_output_tokens_per_second"], 1.5)
        self.assertEqual(result["airllm_over_cascade_generation_speedup"], 2.0)
        with self.assertRaisesRegex(ValueError, "complete sampled"):
            compare_complete_generations(dict(cascade, measurement_kind="preset_token_forward_microbenchmark"), airllm)
        with self.assertRaisesRegex(ValueError, "same positive"):
            compare_complete_generations(cascade, dict(airllm, actual_new_tokens=4))
        with self.assertRaisesRegex(ValueError, "immutable checkpoint"):
            compare_complete_generations(dict(cascade, workload=dict(workload, checkpoint_revision=None)),
                                         dict(airllm, workload=dict(workload, checkpoint_revision=None)))
        with self.assertRaisesRegex(ValueError, "outer timing scope"):
            compare_complete_generations(cascade, dict(airllm, scope="client_http"))

    def test_service_queue_wait_and_terminal_boundaries(self):
        clock = FakeClock()
        timing = GenerationTiming({"host_mode": "pinned_staging"}, clock=clock,
                                  synchronize=clock.synchronize)
        clock.advance(3)
        timing.ready()

        class Scheduler:
            def submit(self, *_args, **_kwargs):
                return SimpleNamespace()

            def cancel(self, _request_id):
                pass

        service = StreamingBatchService(Scheduler(), timing=timing)
        service.submit(1, [1], request_start_seconds=clock())
        clock.advance(4)  # Service queue and staging wait.
        service._enqueue(1, "token", {"token_id": 9})
        clock.advance(2)
        service._enqueue(1, "done", {"status": "finished"})
        self.assertEqual(len(service.completed_timings), 1)
        record = service.completed_timings[0][1]
        self.assertEqual(record["scope"], "http_to_service_queue")
        self.assertEqual(record["warm_ttft_seconds"], 4)
        self.assertEqual(record["generation_seconds"], 6)
        self.assertEqual(record["actual_new_tokens"], 1)
        self.assertIsNone(record["decode_tokens_per_second"])

    def test_shared_outer_wrapper_counts_only_real_output_and_allows_missing_ttft(self):
        clock = FakeClock()
        timing = GenerationTiming({"host_mode": "pinned_staging"}, clock=clock,
                                  synchronize=clock.synchronize)
        timing.ready()
        workload = {"checkpoint_revision": "immutable", "input_ids": [1, 2],
                    "sampling": "greedy", "max_new_tokens": 3}

        def generate(first_token):
            clock.advance(2)
            first_token()
            clock.advance(3)
            return {"outputs": ((4, 5), (6,)), "prompt_and_padding": 10}

        result, record = measure_complete_generation(
            generate, lambda output: sum(map(len, output["outputs"])),
            timing, workload)
        self.assertEqual(result["prompt_and_padding"], 10)
        self.assertEqual(record["actual_new_tokens"], 3)
        self.assertEqual(record["generation_seconds"], 5)
        self.assertEqual(record["warm_ttft_seconds"], 2)
        self.assertEqual(record["workload"], workload)
        _, no_steps = measure_complete_generation(
            lambda _first: (7,), len, timing, workload)
        self.assertIsNone(no_steps["request_ttft_seconds"])
        self.assertIsNone(no_steps["decode_tokens_per_second"])


if __name__ == "__main__":
    unittest.main()
