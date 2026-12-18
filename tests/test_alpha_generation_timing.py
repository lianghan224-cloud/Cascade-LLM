"""Cold-start ownership is independent of request completion order."""
import unittest

from layer_streaming.timing import GenerationTiming


class AlphaGenerationTimingTest(unittest.TestCase):
    def test_cold_first_token_uses_first_delivery_for_both_finish_orders(self):
        for order in ((0, 1), (1, 0)):
            with self.subTest(order=order):
                now = [0]
                timing = GenerationTiming({}, clock=lambda: now[0])
                now[0] = 1
                timing.ready()
                reqs = [timing.request(), timing.request()]
                now[0] = 2
                reqs[0].first_token()
                now[0] = 5
                reqs[1].first_token()
                self.assertEqual(reqs[0].as_dict()["cold_first_token_seconds"], 2)
                records = {}
                for tick, index in enumerate(order, 6):
                    now[0] = tick
                    records[index] = reqs[index].end(1)
                self.assertEqual(records[0]["cold_first_token_seconds"], 2)
                self.assertIsNone(records[1]["cold_first_token_seconds"])
                self.assertEqual(records[0]["request_ttft_seconds"], 1)
                self.assertEqual(records[1]["request_ttft_seconds"], 4)

    def test_zero_token_completion_cannot_claim_cold_first_token(self):
        now = [0]
        timing = GenerationTiming({}, clock=lambda: now[0])
        timing.ready()
        none, first = timing.request(), timing.request()
        now[0] = 2
        self.assertIsNone(none.end(0)["cold_first_token_seconds"])
        now[0] = 3
        first.next_token()
        self.assertEqual(first.end(1)["cold_first_token_seconds"], 3)
