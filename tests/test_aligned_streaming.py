"""CPU contracts for the request-stable CUDA profile. No network or GPU required."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from layer_streaming import ContinuousBatchScheduler, SamplingConfig, batch_scheduler
from layer_streaming.aligned_bf16 import AlignedLlamaBF16, packed_projection
from layer_streaming.attention.paged.flash2_bf16 import Flash2PagedBF16, dense_ranges
from layer_streaming.attention.paged.workspace import PagedWorkspaceShape
from layer_streaming.chat import collect_stop_token_ids, select_next_token
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.service import StreamingBatchService
from tests.test_batch_scheduler import FakeKVRuntime


class ProjectionTests(unittest.TestCase):
    def test_norm_dispatch_is_isolated_across_256_threshold(self):
        executor = object.__new__(AlignedLlamaBF16)
        executor.config = SimpleNamespace(hidden_size=8, rms_norm_eps=1e-5)
        executor.resident = {"w": torch.ones(8)}
        executor.ops = Mock()
        executor.kv_cache = SimpleNamespace(query_lengths=(1, 255, 256, 257))
        x = torch.zeros((1, 769, 8), dtype=torch.bfloat16)
        executor._norm(x, None, "w")
        executor._norm(x, x.clone(), "w")
        for op in (executor.ops.rms_norm, executor.ops.fused_add_rms_norm):
            self.assertEqual([call.args[0].shape[0] for call in op.call_args_list],
                             [1, 255, 256, 257])
        executor.kv_cache.query_lengths = (1, 255, 255, 257)
        with self.assertRaises(ValueError):
            executor._norm(x, None, "w")

    def test_join_views_in_same_slot(self):
        slot = torch.arange(72).to(torch.bfloat16)
        matrices = slot[8:].reshape(8, 8).split((4, 2, 2))
        joined = packed_projection(matrices)
        self.assertEqual(joined.data_ptr(), matrices[0].data_ptr())
        self.assertTrue(torch.equal(joined, torch.cat(matrices)))
        for bad in ([matrices[0], matrices[2]], [matrices[1], matrices[0]],
                    [matrices[0], matrices[1].clone()], [matrices[0].float()]):
            with self.assertRaises(ValueError):
                packed_projection(bad)

    @staticmethod
    def request():
        def ints(*values):
            return torch.tensor(values, dtype=torch.int32)
        # First request crosses the page boundary, the second has no past KV.
        b = SimpleNamespace(
            batch_size=2, host_sequence_lengths=(17, 2), host_query_lengths=(3, 2),
            sequence_lengths=ints(17, 2), query_lengths=ints(3, 2),
            block_table_indptr=ints(0, 2, 3), flat_block_table=ints(2, 0, 1),
            flat_logical_block_ids=ints(0, 1, 0), flat_page_valid_tokens=ints(16, 1, 2),
            query_indptr=ints(0, 3, 5))
        return SimpleNamespace(batch_view=b, num_query_heads=32, num_kv_heads=8, head_dim=128,
            page_size=16, selected_pages=SimpleNamespace(selection_name="dense", exact=True),
            flat_block_table=b.flat_block_table, block_table_indptr=b.block_table_indptr,
            logical_block_ids=b.flat_logical_block_ids, page_valid_tokens=b.flat_page_valid_tokens,
            query_positions=ints(14, 15, 16, 0, 1), query=torch.zeros(5, 32, 128, dtype=torch.bfloat16),
            key_pool_view=torch.empty(3, 8, 16, 128, dtype=torch.bfloat16),
            value_pool_view=torch.empty(3, 8, 16, 128, dtype=torch.bfloat16),
            causal=True, return_logsumexp=False)

    def test_truncated_query_lengths_rejected(self):
        req = self.request()
        batch = req.batch_view
        batch.query_lengths = batch.query_lengths[:1]
        batch.host_query_lengths = (3,)
        with self.assertRaises(KVUnsupportedError):
            dense_ranges(req)

    def test_paged_suffix_metadata(self):
        self.assertEqual(dense_ranges(self.request()), [(0, 3, 0, 2, 17), (3, 5, 2, 3, 2)])

    def test_wrong_layout_and_holes_rejected(self):
        for attr, value in (("flat_block_table", 3), ("logical_block_ids", 8),
                            ("page_valid_tokens", 0), ("query_positions", 1),
                            ("block_table_indptr", 1)):
            req = self.request()
            getattr(req, attr)[0] = value
            with self.subTest(attr=attr), self.assertRaises(KVUnsupportedError):
                dense_ranges(req)
        req = self.request()
        req.selected_pages.exact = False
        with self.assertRaises(KVUnsupportedError):
            dense_ranges(req)

    def test_value_pool_must_be_bf16(self):
        req = self.request()
        req.value_pool_view = req.value_pool_view.float()
        with self.assertRaisesRegex(KVUnsupportedError, "expected BF16 values"):
            dense_ranges(req)

    def test_workspace_is_bounded(self):
        f = Flash2PagedBF16()
        shapes = [PagedWorkspaceShape(16, size, 32, 8, 128, 16, "bf16", 2)
                  for size in (16, 16384, 16385)]
        small = f.estimate_workspace_shape(shapes[0]).validate_production()
        self.assertEqual(small, f.estimate_workspace_shape(shapes[1]))
        with self.assertRaises(KVUnsupportedError):
            f.estimate_workspace_shape(shapes[-1])


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.kv = FakeKVRuntime(pages=256)
        self.scheduler = ContinuousBatchScheduler(self.kv,
            SimpleNamespace(top_k=10, kv_cache=None, max_context_tokens=80,
                            config=SimpleNamespace(vocab_size=99, max_position_embeddings=128)),
            SimpleNamespace(device=torch.device("cpu")))
        tok = SimpleNamespace(chat_template="template", eos_token_id=5, unk_token_id=98,
            all_special_tokens=["<|eom_id|>"], all_special_ids=[9],
            encode=Mock(return_value=[1, 2]), apply_chat_template=Mock(return_value=[1, 7, 8]),
            convert_tokens_to_ids=lambda s: 9 if s == "<|eom_id|>" else 98,
            decode=lambda tokens, **kw: "")
        stops = collect_stop_token_ids(SimpleNamespace(model_type="llama", eos_token_id=[5, 6]), tok)
        self.service = StreamingBatchService(self.scheduler, tokenizer=tok,
                                             default_eos_token_ids=stops)
        self.addCleanup(self.service.close)

    @staticmethod
    def work(executor, runtime, request_ids, tokens, positions):
        for st, ids in zip(executor.kv_cache.states, tokens):
            st.sequence_length += len(ids)
        return {key: (torch.tensor([4., 3., 2., 1.]), torch.tensor([5, 6, 9, 2]))
                for key in request_ids}

    def test_chat_template_once_and_model_stops(self):
        messages = [{"role": "user", "content": "Hello"}]
        req = self.service.submit_body({"messages": messages}, 0)
        self.assertEqual(req.prompt, (1, 7, 8))
        self.service.tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=True, add_generation_prompt=True, truncation=False)
        self.service.tokenizer.encode.assert_not_called()
        self.assertEqual(req.eos_token_ids, frozenset({5, 6, 9}))
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=self.work):
            result = self.service.collect(req.request_id)
        self.assertEqual(result["token_ids"], [5])

    def test_min_tokens_uses_next_legal_token_before_topk(self):
        req = self.service.submit_body({"prompt_tokens": [2, 1], "sampling":
                            {"min_new_tokens": 2, "max_new_tokens": 5, "top_k": 1}}, 0)
        self.assertEqual(req.prompt, (2, 1))
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=self.work):
            result = self.service.collect(req.request_id)
        self.assertEqual(result["token_ids"], [2, 2, 5])
        self.assertFalse(self.scheduler.requests)

    def test_template_date_is_explicit(self):
        self.service.chat_template_date = "14 Dec 2026"
        messages = [{"role": "user", "content": "Hi"}]
        self.service.encode_messages(messages)
        self.service.tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=True, add_generation_prompt=True, truncation=False,
            date_string="14 Dec 2026")

    def test_disable_eos_explicitly(self):
        req = self.service.submit_body({"prompt": "p", "sampling": {"max_new_tokens": 2},
                                        "eos_token_ids": []}, 0)
        with patch.object(batch_scheduler, "run_batch_work_item", side_effect=self.work):
            self.assertEqual(self.service.collect(req.request_id)["token_ids"], [5, 5])

    def test_request_id_race_disconnect_and_idempotent_release(self):
        with ThreadPoolExecutor(max_workers=8) as threads:
            requests = list(threads.map(lambda x: self.service.submit_body(
                {"prompt_tokens": [x], "sampling": {"max_new_tokens": 1}}, 0), range(16)))
        self.assertEqual(sorted(r.request_id for r in requests), list(range(1, 17)))
        self.scheduler.admit()
        for req in requests:
            self.service.release_stream(req.request_id)
            self.service.release_stream(req.request_id)
        self.assertFalse(self.scheduler.requests)
        self.assertEqual(sorted(self.kv.released), list(range(1, 9)))
        self.assertFalse(self.service.streams or self.service.cleanup_errors)

    def test_invalid_options_never_enter_queue(self):
        for extra in ({"request_id": True}, {"prompt_tokens": [False]}, {"seed": 1.2},
                      {"prompt": "x"}, {"messages": []}, {"eos_token_ids": [99]},
                      {"prompt_tokens": [0] * 17}, {"prompt_tokens": [99]}, {"top_k": 2},
                      {"sampling": {"max_new_tokens": 5.5}}, {"sampling": {"top_k": True}},
                      {"sampling": {"temperature": float("nan")}},
                      {"sampling": {"presence_penalty": float("inf")}}):
            with self.subTest(extra=extra), self.assertRaises((TypeError, ValueError)):
                self.service.submit_body(dict({"prompt_tokens": [2]}, **extra), 0)
        self.assertFalse(self.scheduler.requests or self.scheduler.queued or self.service.streams)

    def test_nonfinite_logits_fail_closed(self):
        with self.assertRaises(ValueError):
            select_next_token(torch.tensor([1.0, float("nan")]), torch.tensor([3, 2]))

    def test_close_notifies_active_and_queued_consumers(self):
        self.scheduler.max_active = 1
        ids = [self.service.submit_body({"prompt_tokens": [2]}, 0).request_id for _ in range(2)]
        self.scheduler.admit()
        self.service.close()
        self.assertEqual(self.kv.released, [ids[0]])
        for rid in ids:
            self.assertEqual(list(self.service.events(rid)), [("done", {"status": "cancelled"})])
        self.assertFalse(self.scheduler.requests or self.service.streams)


if __name__ == "__main__":
    unittest.main()
