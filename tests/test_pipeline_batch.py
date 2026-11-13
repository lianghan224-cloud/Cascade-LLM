import unittest

import torch

from layer_streaming.pipeline_batch import run_pipeline_microbatches


class PipelineBatchTest(unittest.TestCase):
    def test_fixed_batches_match_unsplit_reference(self):
        for batch in (1, 2, 4, 8):
            for microbatch_size in (1, 2, 4):
                with self.subTest(batch=batch, microbatch_size=microbatch_size):
                    values = torch.arange(batch * 3 * 5).reshape(batch, 3, 5).float()
                    calls = []

                    def first(current, *, step, microbatch):
                        calls.append((0, step, microbatch, current.shape[0]))
                        return current * 2

                    def second(current, *, step, microbatch):
                        calls.append((1, step, microbatch, current.shape[0]))
                        return current + 3

                    actual = run_pipeline_microbatches(
                        (first, second), values,
                        microbatch_size=microbatch_size, step=9,
                    )
                    torch.testing.assert_close(actual, values * 2 + 3)
                    self.assertEqual(len(calls), 2 * ((batch + microbatch_size - 1)
                                                       // microbatch_size))
                    self.assertTrue(all(call[1] == 9 for call in calls))

    def test_empty_batch_and_failure(self):
        values = torch.empty(0, 3, 5)
        self.assertEqual(run_pipeline_microbatches(
            (lambda current, **_: current,), values, microbatch_size=2,
        ).shape, values.shape)
        with self.assertRaisesRegex(ValueError, "changed activation"):
            run_pipeline_microbatches(
                (lambda current, **_: current[:, :-1],),
                torch.zeros(2, 3, 5), microbatch_size=1,
            )
        def fail(current, **kwargs):
            raise RuntimeError("stage failed")

        with self.assertRaisesRegex(RuntimeError, "stage failed"):
            run_pipeline_microbatches(
                (fail,),
                torch.zeros(2, 3, 5), microbatch_size=1,
            )


if __name__ == "__main__":
    unittest.main()
