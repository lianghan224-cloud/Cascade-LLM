"""CPU checks for live-row projection, vocabulary tail and slot ordering."""

from contextlib import nullcontext
import threading
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, call, patch

import torch
import torch.nn.functional as F

from layer_streaming import llama31, mixed_vocab
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.mixed_runtime import MixedDtypeRuntime
from layer_streaming.vocab import merge_ordered_tiles, ordered_vocab_topk


def executor(owners, phase="prefill"):
    lens = (3, 1, 2) if phase == "prefill" else (1, 1, 1)
    states = tuple(NS(request_id=n, sequence_length=n+64, pending_append=None) for n in range(3))
    cache = RaggedBatchKVCache(None, states)
    cache.use_sdpa_projection = True
    cache.output_request_indices = owners
    cache.work_item_meta = WorkItemMeta.capture(phase, states, lens)
    cache.set_work_item(lens)
    ex = llama31.Llama31DecodeExecutor.__new__(llama31.Llama31DecodeExecutor)
    ex.requestwise_linear = True
    ex.kv_cache = cache
    ex.return_full_logits = False
    ex.top_k = 3
    ex.config = NS(vocab_size=13, rms_norm_eps=1e-6)
    ex.trace_callback = ex.stage_profile_callback = None
    ex.linear_trace_callback = ex.linear_profile_callback = None
    ex.vocab_runtime = ex.logits_observer = None
    g = torch.Generator().manual_seed(713)
    ex.resident = {
        "model.embed_tokens.weight": torch.randn(13, 8, generator=g).bfloat16(),
        "model.norm.weight": torch.ones(8).bfloat16(),
        "lm_head.weight": torch.randn(13, 8, generator=g).bfloat16(),
    }
    return ex


def streamed_runtime(weight):
    """Exercise the actual streaming loop on CPU byte slots with recorded waits."""
    shared = MixedDtypeRuntime.__new__(MixedDtypeRuntime)
    shared._step_lock = threading.Lock()
    shared._closed = shared._closing = False
    shared._transfer_failure = None
    shared.copy_stream, shared.compute_stream = Mock(), Mock()
    rt = mixed_vocab.MixedVocabStreamingRuntime.__new__(mixed_vocab.MixedVocabStreamingRuntime)
    rt.runtime = shared
    rt.copy_stream, rt.compute_stream = shared.copy_stream, shared.compute_stream
    rt.coordinator = Mock()
    rt._closed = False
    rt.stream_lm_head = True
    rt.device = torch.device("cpu")
    rt.plan = NS(geometry=NS(hidden_size=8, vocab_size=13))
    rt.vocab = NS(stream_lm_head=True, stream_embedding=False,
                  chunk_rows=2, lm_head_name="lm_head.weight")
    rt.lm_spec = NS(storage_dtype="bfloat16")
    rt.store = NS(view=lambda name: weight)
    rt.device_slots = [torch.empty(6*8*2, dtype=torch.uint8) for _ in range(2)]
    rt.head_staging_slots = [torch.empty_like(weight[:2]) for _ in range(2)]
    rt.chunk_count = 7
    rt.ready_events = [Mock() for _ in range(rt.chunk_count)]
    rt.free_events = [Mock() for _ in range(rt.chunk_count)]
    rt.lm_head_input_ready = Mock()
    rt.last_embedding_wall_ms = 0
    return rt


class PracticalCompute(TestCase):
    def test_suffix_transformer_and_qk_norm_use_only_submitted_rows(self):
        ex = executor((0, 2))
        calls = []
        ex._diagnostic_weight_consumer = lambda _, owners, m: calls.append((owners, m))
        x = torch.arange(48).view(1, 6, 8).bfloat16()
        w = torch.eye(8).bfloat16()
        with patch.object(F, "pad", side_effect=AssertionError("prompt padding")), \
                patch.object(F, "linear", wraps=F.linear) as linear:
            self.assertTrue(torch.equal(ex._linear(0, "q_proj", x, w), x))
            self.assertEqual([c.args[0].size(1) for c in linear.call_args_list], [3, 1, 2])
            for t in (x, x.view(1, 6, 2, 4)):
                norm = torch.ones(t.size(-1)).bfloat16()
                with patch.object(llama31, "_rms_norm", wraps=llama31._rms_norm) as leaf:
                    y = ex._requestwise_rms_norm(t, norm, 1e-6)
                    self.assertEqual([c.args[0].size(1) for c in leaf.call_args_list], [3, 1, 2])
                self.assertTrue(torch.equal(y, llama31._rms_norm(t, norm, 1e-6)))
        self.assertEqual(calls, [((0,), 3), ((1,), 1), ((2,), 2)])

    def test_partial_selection_and_all_row_diagnostics(self):
        ex = executor((0, 2))
        inp = torch.arange(6)[None]
        for wrong in ((), (0, 5), (2, 3, 5), (5, 2)):
            with self.assertRaises(ValueError):
                ex.begin(inp, output_positions=wrong)
        state = ex.begin(inp, output_positions=(2, 5))
        receipts = []
        ex._diagnostic_head_projection = receipts.append
        with patch.object(llama31, "_rms_norm", wraps=llama31._rms_norm) as leaf:
            selected = ex.finish(state)
            self.assertEqual([c.args[0].size(1) for c in leaf.call_args_list], [1, 1])
        self.assertEqual([r["m"] for r in receipts], [1, 1])
        expected = llama31._rms_norm(state.hidden_states, ex.resident["model.norm.weight"], 1e-6)
        logits = F.linear(expected, ex.resident["lm_head.weight"]).float()
        torch.testing.assert_close(selected.logits, logits[:, [2, 5]], rtol=0, atol=0)
        receipts.clear()
        all_rows = ex.begin(inp, output_positions=(2, 5))
        all_rows.output_positions = torch.arange(6)
        diagnostic = ex.finish(all_rows)
        self.assertEqual([r["m"] for r in receipts], [3, 1, 2])
        torch.testing.assert_close(diagnostic.logits, logits, rtol=0, atol=0)

    def test_no_endpoint_skips_head_and_norm_even_with_observer(self):
        ex = executor(())
        ex.vocab_runtime = streamed_runtime(ex.resident["lm_head.weight"])
        ex.vocab_runtime.last_profile = {"h2d_bytes": 100}
        ex.logits_observer = Mock()
        ex._diagnostic_head_projection = Mock()
        state = ex.begin(torch.arange(6)[None], output_positions=())
        with patch.object(llama31, "_rms_norm", side_effect=AssertionError("unexpected norm")):
            ex.finish(state)
        ex.logits_observer.assert_called_once()
        self.assertEqual(tuple(ex.logits_observer.call_args.args[0].shape), (1, 0, 13))
        self.assertEqual(tuple(state.topk_values.shape), (1, 0, 3))
        self.assertEqual(state.topk_indices.shape, state.topk_values.shape)
        ex._diagnostic_head_projection.assert_not_called()
        ex.vocab_runtime.lm_head_input_ready.record.assert_not_called()
        self.assertIsNone(ex.vocab_runtime.last_profile)

    def test_decode_uses_every_owner_and_greedy_ties_choose_first(self):
        ex = executor((0, 1, 2), phase="decode")
        ex.top_k = 1
        ex.resident["lm_head.weight"].zero_()
        state = ex.begin(torch.arange(3)[None], output_positions=(0, 1, 2))
        with patch.object(torch, "argsort", side_effect=AssertionError("greedy sort")):
            ex.finish(state)
        self.assertEqual(state.topk_indices.tolist(), [[[0], [0], [0]]])
        ex.kv_cache.output_request_indices = (0, 2)
        with self.assertRaises(ValueError):
            ex.begin(torch.arange(3)[None], output_positions=(0, 2))

    def test_stable_topk_across_tiles_including_partial_last_tile(self):
        scores = torch.tensor([[[3, 1, 1, 3, -1, 3, 4], [2, 2, 2, 2, 2, 2, 2]]]).float()
        for k in range(1, 8):
            values = indices = None
            for start in range(0, 7, 3):
                block = scores[..., start:start+3]
                v, i = ordered_vocab_topk(block, min(block.size(-1), k))
                values, indices = merge_ordered_tiles(values, indices, v, i+start, k)
            expected = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]
            self.assertTrue(torch.equal(indices, expected))
            self.assertTrue(torch.equal(values, scores.gather(-1, expected)))

    @patch.object(torch.cuda, "current_stream", return_value=object())
    @patch.object(torch.cuda, "stream", side_effect=lambda _: nullcontext())
    def test_streamed_tile_tail_slots_and_exception_drain(self, _, producer):
        weight = -(torch.arange(104).view(13, 8) % 3 + 1).bfloat16()
        weight[-1].fill_(-1)
        rt = streamed_runtime(weight)
        x = torch.arange(24).view(1, 3, 8).bfloat16()
        receipts = []
        def observe(r):
            rt.coordinator.synchronize.assert_called_once()
            receipts.append(r)
        options = dict(projection_geometry=((1, 1), (2, 2)), projection_observer=observe)
        with patch.object(F, "linear", wraps=F.linear) as linear:
            out = rt.lm_head_topk(x, 7, True, **options)
        expected = F.linear(x, weight).float()
        order = torch.argsort(expected, descending=True, stable=True)[..., :7]
        self.assertTrue(torch.equal(out["logits"], expected))
        self.assertTrue(torch.equal(out["indices"], order))
        launches = [(c.args[0].size(0), c.args[1].size(0)) for c in linear.call_args_list]
        self.assertEqual(launches, [(1, 6), (2, 6)] * 2 + [(1, 1), (2, 1)])
        self.assertEqual(launches, [(r["m"], r["n"]) for r in receipts])
        self.assertEqual(rt.last_profile["h2d_bytes"], weight.numel()*2)
        self.assertTrue(torch.equal(rt.device_slots[0].view(torch.bfloat16).view(6, 8)[1:], weight[1:6]))
        rt.lm_head_input_ready.record.assert_called_once_with(producer.return_value)
        self.assertEqual(rt.compute_stream.wait_event.call_args_list,
                         [call(rt.lm_head_input_ready)] + [call(rt.ready_events[i]) for i in (2, 5, 6)])
        rt.copy_stream.wait_event.assert_called_once_with(rt.free_events[2])
        rt.coordinator.wait_event.assert_called_once_with(rt.free_events[6])
        for i, event in enumerate(rt.ready_events):
            self.assertEqual(event.synchronize.call_count, int(i < 5))
        with patch.object(mixed_vocab, "project_by_request", side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                rt.lm_head_topk(x, 1, False, **options)
        rt.copy_stream.synchronize.assert_called_once()
        rt.compute_stream.synchronize.assert_called_once()
        self.assertFalse(rt.runtime._step_lock.locked())
        self.assertEqual(len(receipts), 6)

    def test_grouped_geometry_rejects_padding_before_submission(self):
        weight = torch.zeros(13, 8, dtype=torch.bfloat16)
        rt = streamed_runtime(weight)
        x = torch.ones(1, 3, 8, dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            rt.lm_head_topk(x, 1, False, projection_geometry=((3, 73),))
        rt.lm_head_input_ready.record.assert_not_called()
        with self.assertRaises(ValueError):
            mixed_vocab.project_by_request(x, weight, ((3, 3),), "streamed", 0, 11, None)
