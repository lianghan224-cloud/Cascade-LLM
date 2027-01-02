"""Physical CPU projection rows and non-interfering, optional receipts."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn import functional as F

from layer_streaming.mixed_vocab import MixedVocabStreamingRuntime
from tests.test_native_dense_steps import executor


class HeadProjection(TestCase):
    def test_diagnostic_and_runtime_consumers_receive_same_actual_shapes(self):
        ex = executor()
        observed, diagnostic = [], []
        ex.set_weight_consumer_observer(lambda *x: observed.append(x))
        ex._diagnostic_weight_consumer = lambda *x: diagnostic.append(x)
        x, w = torch.ones(1, 4, 8), torch.ones(8, 8)
        for split in (True, False):
            observed.clear()
            diagnostic.clear()
            ex.requestwise_linear = split
            with patch.object(F, "linear", wraps=F.linear) as leaf:
                y = ex._linear(1, "q_proj", x, w)
            self.assertTrue(torch.equal(y, F.linear(x, w)))
            self.assertEqual(observed, diagnostic)
            self.assertEqual([c.args[0].shape[1] for c in leaf.call_args_list],
                             [m for key, ids, m in diagnostic])
            self.assertEqual([ids for key, ids, m in diagnostic], [(91,), (90,)] if split else [(91, 90)])
        ex.set_weight_consumer_observer(None)
        diagnostic.clear()
        ex._linear(1, "q_proj", x, w)
        self.assertEqual(diagnostic, [(ex._matrix_key(1, "q_proj"), (91, 90), 4)])

    def test_resident_observer_preserves_selected_logits_and_topk(self):
        g = torch.Generator().manual_seed(3037)
        ex = executor()
        ex.config = SimpleNamespace(rms_norm_eps=1e-6, vocab_size=13)
        ex.resident = {"model.norm.weight": torch.ones(8).bfloat16(),
                       "lm_head.weight": torch.randn(13, 8, generator=g).bfloat16()}
        ex.vocab_runtime = ex.logits_observer = ex.stage_profile_callback = None
        ex.top_k = 3
        ex.return_full_logits = False
        hidden = torch.randn(1, 4, 8, generator=g).bfloat16()
        def finish():
            return ex.finish(SimpleNamespace(hidden_states=hidden, output_positions=torch.tensor([0, 3])))
        plain = finish()
        receipts, actual = [], []
        ex._diagnostic_head_projection = receipts.append
        ex.logits_observer = actual.append
        checked = finish()
        self.assertEqual(receipts, [dict(storage="resident", backend="torch_linear_cpu",
            row_start=0, row_end=2, vocab_start=0, vocab_end=13)])
        self.assertTrue(torch.equal(actual[0], plain.logits))
        self.assertTrue(torch.equal(checked.topk_indices, plain.topk_indices))
        self.assertTrue(torch.equal(checked.topk_values, plain.topk_values))

    def test_rowwise_streamed_chunk_math_and_projection_bounds(self):
        # CPU execution of the math shared by the streaming loop. No H2D or CUDA events.
        r = MixedVocabStreamingRuntime.__new__(MixedVocabStreamingRuntime)
        r.requestwise_projection = True
        x = torch.arange(32).reshape(1, 4, 8).bfloat16()
        w = torch.arange(24).reshape(3, 8).bfloat16()
        receipts = []
        with patch.object(F, "linear", wraps=F.linear) as leaf:
            y = r._project_chunk(x, w, 17, receipts)
        self.assertEqual(len(receipts), 4)
        for i, (receipt, call) in enumerate(zip(receipts, leaf.call_args_list, strict=True)):
            self.assertEqual(receipt, dict(storage="streamed", backend="requestwise_torch_bf16",
                row_start=i, row_end=i+1, vocab_start=17, vocab_end=20))
            self.assertIs(call.args[1], w)
            self.assertEqual(call.args[0].shape, (1, 8))
            self.assertTrue(torch.equal(y[:, i], F.linear(x[:, i], w)))
        self.assertTrue(torch.equal(y, r._project_chunk(x, w, 17, None)))
