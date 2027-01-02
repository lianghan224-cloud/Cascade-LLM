"""Tiny CPU Llama ragged batches match serial reference logits."""

from types import SimpleNamespace
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import (
    ContinuousBatchScheduler, Llama31DecodeExecutor, SamplingConfig,
    run_batch_work_item,
)
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.llama31 import MATRIX_ORDER


class ResidentCPUModelRuntime:
    device = torch.device("cpu")

    def __init__(self, weights):
        self.weights = weights
        self.calls = 0

    def run(self, executor, state):
        self.calls += 1
        for layer in range(executor.config.num_hidden_layers):
            for operation in MATRIX_ORDER:
                key = executor._matrix_key(layer, operation)
                state = executor(
                    SimpleNamespace(layer_index=layer, operation=operation),
                    {key: self.weights[key]}, state,
                )
        return state


class ResidentWeights(dict):
    device = torch.device("cpu")


class TinyRaggedBatchE2ETest(unittest.TestCase):
    def test_scheduler_mixes_chunked_prefill_with_decode(self):
        torch.manual_seed(31)
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=1, vocab_size=32,
            max_position_embeddings=64,
        )
        reference = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        weights = ResidentWeights(reference.state_dict())
        prompts = ((1, 2), (3, 4, 5))
        with PagedKVRuntime(
            layer_count=1, num_query_heads=4, num_kv_heads=2, head_dim=4,
            page_count=2, page_size=16, dtype=torch.bfloat16,
            device="cpu", allow_reference=True,
        ) as kv:
            executor = Llama31DecodeExecutor(
                config, weights, kv_cache=SimpleNamespace(sequence_length=lambda: 0),
                top_k=3,
            )
            runtime = ResidentCPUModelRuntime(weights)
            scheduler = ContinuousBatchScheduler(
                kv, executor, runtime, prefill_chunk_tokens=2,
            )
            sampling = SamplingConfig(top_k=3, max_new_tokens=2)
            for index, prompt in enumerate(prompts, 1):
                scheduler.submit(index, prompt, sampling)
            try:
                with torch.inference_mode():
                    for _ in range(5):
                        scheduler.step()
                        if all(item.status == "finished" for item in scheduler.requests.values()):
                            break
                    self.assertTrue(all(item.status == "finished" for item in scheduler.requests.values()))
                    for index, prompt in enumerate(prompts, 1):
                        serial = list(prompt)
                        expected = []
                        for _ in range(2):
                            token = int(reference(torch.tensor([serial])).logits[0, -1].argmax())
                            expected.append(token)
                            serial.append(token)
                        self.assertEqual(scheduler.requests[index].generated, expected)
                self.assertEqual(kv.page_pool.allocated_pages, 0)
            finally:
                executor.close()

    def test_ragged_prefill_and_decode_match_serial_model(self):
        torch.manual_seed(23)
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=1, vocab_size=32,
            max_position_embeddings=64,
        )
        reference = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        weights = ResidentWeights(reference.state_dict())
        for batch_size in (2, 4, 8):
            with self.subTest(batch_size=batch_size), PagedKVRuntime(
                layer_count=1, num_query_heads=4, num_kv_heads=2, head_dim=4,
                page_count=batch_size, page_size=16, dtype=torch.bfloat16,
                device="cpu", allow_reference=True,
            ) as kv:
                prompts = [tuple(range(1, index + 3)) for index in range(batch_size)]
                states = [kv.create_request(16) for _ in prompts]
                cache = RaggedBatchKVCache.legacy(kv, states)
                executor = Llama31DecodeExecutor(
                    config, weights, kv_cache=cache, top_k=3,
                )
                runtime = ResidentCPUModelRuntime(weights)
                try:
                    with torch.inference_mode():
                        results = run_batch_work_item(
                            executor, runtime, [state.request_id for state in states],
                            prompts, [range(len(prompt)) for prompt in prompts],
                        )
                        next_tokens = []
                        for prompt, state in zip(prompts, states):
                            logits = reference(torch.tensor([prompt])).logits[0, -1]
                            values, indices = torch.topk(logits, 3)
                            actual_values, actual_indices = results[state.request_id]
                            torch.testing.assert_close(actual_values, values.float(), atol=3e-2, rtol=3e-2)
                            self.assertEqual(int(actual_indices[0]), int(indices[0]))
                            self.assertEqual(set(actual_indices.tolist()), set(indices.tolist()))
                            next_tokens.append(int(indices[0]))
                        results = run_batch_work_item(
                            executor, runtime, [state.request_id for state in states],
                            [(token,) for token in next_tokens],
                            [(len(prompt),) for prompt in prompts],
                        )
                        for prompt, token, state in zip(prompts, next_tokens, states):
                            logits = reference(torch.tensor([prompt + (token,)])).logits[0, -1]
                            values, indices = torch.topk(logits, 3)
                            actual_values, actual_indices = results[state.request_id]
                            torch.testing.assert_close(actual_values, values.float(), atol=3e-2, rtol=3e-2)
                            self.assertEqual(int(actual_indices[0]), int(indices[0]))
                            self.assertEqual(set(actual_indices.tolist()), set(indices.tolist()))
                    self.assertEqual(runtime.calls, 2)
                finally:
                    cache.close()
                    executor.close()
                self.assertEqual(kv.page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
