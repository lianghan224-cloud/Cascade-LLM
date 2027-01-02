"""Two rank-local CPU KV pools run packed ragged PP against serial Llama."""

import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor, LlamaModelAdapter
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.parallel_topology import (
    LocalLayerKVCache, pack_pipeline_handoff, plan_pipeline_ranks,
    run_rank_cpu_stage, unpack_pipeline_handoff,
)


class Resident(dict):
    device = torch.device("cpu")


class PipelineRaggedCPUTest(unittest.TestCase):
    def test_rank_local_packed_prefill_and_decode_match_serial(self):
        torch.manual_seed(41)
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
            max_position_embeddings=64,
        )
        reference = LlamaForCausalLM(config).to(torch.bfloat16).eval()
        all_weights = Resident(reference.state_dict())
        plan = LlamaModelAdapter().build_execution_plan(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
        )
        ranks = plan_pipeline_ranks(plan, ("cpu:0", "cpu:1"))
        managers = []
        executors = []
        caches = []
        local_weights = []
        ids = (7, 9)
        try:
            for rank in ranks:
                manager = PagedKVRuntime(
                    layer_count=1, num_query_heads=4, num_kv_heads=2,
                    head_dim=4, page_count=2, page_size=16,
                    dtype=torch.bfloat16, device="cpu", allow_reference=True,
                )
                managers.append(manager)
                states = [manager.create_request(16, request_id=item) for item in ids]
                cache = LocalLayerKVCache(RaggedBatchKVCache.legacy(manager, states), rank)
                caches.append(cache)
                resident = Resident({name: all_weights[name] for name in rank.weight_names
                                     if name in all_weights})
                local_weights.append(resident)
                executors.append(Llama31DecodeExecutor(
                    config, resident, kv_cache=cache, top_k=3,
                ))
            batches = (
                (((1, 2), (3, 4, 5)), ((0, 1), (0, 1, 2))),
                (((6,), (7,)), ((2,), (3,))),
            )
            with torch.inference_mode():
                for tokens, positions in batches:
                    lengths = tuple(map(len, tokens))
                    for executor in executors:
                        executor.kv_cache.set_work_item(lengths)
                    input_ids = torch.tensor([sum((list(item) for item in tokens), [])])
                    position_ids = torch.tensor([sum((list(item) for item in positions), [])])
                    output_positions = torch.tensor(
                        [sum(lengths[:index + 1]) - 1 for index in range(len(ids))],
                    )
                    state = run_rank_cpu_stage(
                        ranks[0], plan, executors[0], local_weights[0],
                        input_ids=input_ids, position_ids=position_ids,
                        output_positions=output_positions,
                    )
                    handoff = pack_pipeline_handoff(state, ids)
                    state = run_rank_cpu_stage(
                        ranks[1], plan, executors[1], local_weights[1],
                        state=unpack_pipeline_handoff(handoff, ids),
                    )
                    for index, item in enumerate(ids):
                        prompt = [1, 2] if item == 7 else [3, 4, 5]
                        if positions[index][0] > 0:
                            prompt += list(tokens[index])
                        expected = reference(torch.tensor([prompt])).logits[0, -1]
                        values, indices = torch.topk(expected, 3)
                        torch.testing.assert_close(
                            state.topk_values[0, index], values.float(),
                            atol=3e-2, rtol=3e-2,
                        )
                        self.assertEqual(
                            set(state.topk_indices[0, index].tolist()),
                            set(indices.tolist()),
                        )
            self.assertEqual([manager.layer_count for manager in managers], [1, 1])
        finally:
            for executor in executors:
                executor.close()
            for cache in caches:
                cache.close()
            for manager in managers:
                self.assertEqual(manager.page_pool.allocated_pages, 0)
                manager.close()


if __name__ == "__main__":
    unittest.main()
