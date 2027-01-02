"""Packed B16 executes every Dense weight unit once for all requests."""

import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter
from layer_streaming.batch_generation import run_batch_work_item
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache


class BatchWorkItemCPUTest(unittest.TestCase):
    def test_sixteen_requests_share_unit_execution(self):
        torch.manual_seed(62)
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
            max_position_embeddings=64,
        )
        reference = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        class Resident(dict):
            device = torch.device("cpu")

        weights = Resident(reference.state_dict())
        plan = LlamaModelAdapter().build_execution_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
        )
        seen = []

        class Runtime:
            device = torch.device("cpu")

            def run(self, executor, state):
                for unit in plan.units:
                    seen.append(unit.unit_id)
                    state = executor(unit, weights, state)
                return state

        with PagedKVRuntime(
            layer_count=2, num_query_heads=4, num_kv_heads=2,
            head_dim=4, page_count=16, page_size=16,
            dtype=torch.bfloat16, device="cpu", allow_reference=True,
        ) as manager:
            ids = tuple(range(16))
            states = [manager.create_request(2, request_id=item) for item in ids]
            cache = RaggedBatchKVCache.legacy(manager, states)
            with Llama31DecodeExecutor(config, weights, kv_cache=cache, top_k=3) as executor:
                with torch.inference_mode():
                    output = run_batch_work_item(
                        executor, Runtime(), ids, ((1,),) * 16, ((0,),) * 16,
                    )
                    expected = reference(torch.tensor([[1]])).logits[0, -1]
                self.assertEqual(len(output), 16)
                self.assertEqual(seen, [unit.unit_id for unit in plan.units])
                self.assertEqual(cache.states[0].sequence_length, 1)
                for values, indices in output.values():
                    torch.testing.assert_close(values, torch.topk(expected, 3).values.float(),
                                               rtol=3e-2, atol=3e-2)
                    self.assertEqual(indices.tolist(), torch.topk(expected, 3).indices.tolist())
            cache.close()
            self.assertEqual(manager.page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
