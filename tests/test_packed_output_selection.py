"""Packed batch LM Head selects one output position per request."""

from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from layer_streaming.llama31 import Llama31DecodeExecutor


class PackedOutputSelectionTest(unittest.TestCase):
    def executor(self):
        executor = object.__new__(Llama31DecodeExecutor)
        executor.config = SimpleNamespace(rms_norm_eps=1e-5, vocab_size=7)
        executor.resident = {
            "model.norm.weight": torch.ones(4),
            "lm_head.weight": torch.arange(28, dtype=torch.float32).reshape(7, 4) / 10,
            "model.embed_tokens.weight": torch.arange(32, dtype=torch.float32).reshape(8, 4),
        }
        executor.kv_cache = SimpleNamespace(sequence_length=lambda: 0)
        executor.vocab_runtime = None
        executor.top_k = 2
        executor.return_full_logits = False
        executor.logits_observer = None
        executor.trace_callback = None
        executor.stage_profile_callback = None
        return executor

    def test_selected_logits_match_per_request_last_tokens(self):
        executor = self.executor()
        input_ids = torch.tensor([[1, 2, 3, 4, 5]])
        positions = torch.tensor([[0, 1, 0, 1, 2]])
        state = executor.begin(input_ids, positions, output_positions=(1, 4))
        self.assertEqual(state.output_positions.tolist(), [1, 4])
        result = executor.finish(state)
        selected = F.embedding(input_ids, executor.resident["model.embed_tokens.weight"])
        selected = selected[:, [1, 4], :]
        expected = F.linear(F.normalize(selected, p=2, dim=-1) * 2, executor.resident["lm_head.weight"])
        torch.testing.assert_close(result.logits, expected)
        self.assertEqual(tuple(result.topk_indices.shape), (1, 2, 2))

    def test_invalid_output_positions_fail_before_embedding(self):
        executor = self.executor()
        for selected in ((), (-1,), (2,)):
            with self.subTest(selected=selected), self.assertRaisesRegex(ValueError, "selected output positions"):
                executor.begin(torch.tensor([[1, 2]]), output_positions=selected)


if __name__ == "__main__":
    unittest.main()
