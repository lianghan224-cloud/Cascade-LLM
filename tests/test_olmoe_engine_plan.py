"""OLMoE single-card planning keeps Experts out of the Dense transfer loop."""

import unittest

import torch
from transformers import OlmoeForCausalLM

from layer_streaming import ExecutionPolicy
from layer_streaming.kv import FixedBatchKVCache, PagedKVRuntime, RequestKVCacheV1
from layer_streaming.llama31 import _rms_norm
from layer_streaming.moe import (ExpertDispatcher, ExpertWeights, MoEFFN,
                                 NaiveExpertBackend, Router)
from layer_streaming.moe.olmoe_engine import (OlmoeAttentionExecutor,
                                               plan_olmoe_streaming)
from tests.test_moe_adapter import tiny_olmoe_config


class OlmoeEnginePlanTest(unittest.TestCase):
    def test_shared_batch_kv_budget_counts_entire_pool(self):
        config = tiny_olmoe_config()
        policy = ExecutionPolicy(vocab_chunk_bytes=4096)
        options = dict(max_batch_tokens=4, max_context_tokens=16,
                       expert_cache_bytes=0, gpu_budget_bytes=1 << 30,
                       pinned_budget_bytes=1 << 30)
        _, _, single = plan_olmoe_streaming(config, policy, **options)
        _, _, shared = plan_olmoe_streaming(
            config, policy, kv_page_count=8, kv_page_size=16, **options)
        self.assertEqual(shared.gpu_kv_bytes, single.gpu_kv_bytes * 8)
        self.assertEqual(shared.gpu_total_bytes - single.gpu_total_bytes,
                         shared.gpu_kv_bytes - single.gpu_kv_bytes)
        with self.assertRaisesRegex(ValueError, "GPU slots"):
            plan_olmoe_streaming(
                config, policy, kv_page_count=8, kv_page_size=16,
                **dict(options, gpu_budget_bytes=shared.gpu_total_bytes - 1))

    def test_b1_b4_complete_cpu_equation_matches_hf(self):
        config = tiny_olmoe_config()
        reference = OlmoeForCausalLM(config).to(torch.bfloat16).eval()

        class Resident(dict):
            device = torch.device("cpu")

        weights = Resident(reference.state_dict())
        sidecar, runtime_plan, _ = plan_olmoe_streaming(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
            max_batch_tokens=4, max_context_tokens=16,
            expert_cache_bytes=0, gpu_budget_bytes=1 << 30,
            pinned_budget_bytes=1 << 30,
        )
        for batch in (1, 4):
            with self.subTest(batch=batch), PagedKVRuntime(
                layer_count=config.num_hidden_layers,
                num_query_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.hidden_size // config.num_attention_heads,
                page_count=batch * config.num_hidden_layers, page_size=16,
                dtype=torch.bfloat16, device="cpu", allow_reference=True,
            ) as manager:
                cache = FixedBatchKVCache(manager, [manager.create_request(
                    16, request_id=index) for index in range(batch)
                ])
                with OlmoeAttentionExecutor(config, weights, kv_cache=cache,
                                            top_k=3) as executor, torch.inference_mode():
                    tokens = torch.arange(1, batch + 1).unsqueeze(1)
                    state = executor.begin(tokens)
                    for layer in range(config.num_hidden_layers):
                        for unit in runtime_plan.units:
                            if unit.layer_id == layer:
                                state = executor(unit, weights, state)
                        normalized = _rms_norm(
                            state.hidden_states,
                            weights["model.layers.{}.post_attention_layernorm.weight".format(layer)],
                            config.rms_norm_eps,
                        )
                        expert_weights = {}
                        for expert in range(config.num_experts):
                            prefix = "model.layers.{}.mlp.experts.{}".format(layer, expert)
                            expert_weights[expert] = ExpertWeights(
                                weights[prefix + ".gate_proj.weight"],
                                weights[prefix + ".up_proj.weight"],
                                weights[prefix + ".down_proj.weight"],
                            )
                        moe = MoEFFN(
                            Router(sidecar.moe_config,
                                   weights[sidecar.router_names_by_layer[layer]]),
                            ExpertDispatcher(config.num_experts),
                            NaiveExpertBackend(), expert_weights,
                        )
                        output, routing, dispatch = moe(normalized)
                        self.assertEqual(dispatch.assignment_count,
                                         batch * config.num_experts_per_tok)
                        self.assertTrue(set(routing.expert_ids.flatten().tolist())
                                        <= set(range(config.num_experts)))
                        state.hidden_states += output
                        state.layer_values = {}
                    actual = executor.finish(state).logits[:, -1]
                    expected = reference(tokens).logits[:, -1].float()
                    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
                cache.close()
                self.assertEqual(manager.page_pool.allocated_pages, 0)

    def test_attention_stage_matches_hf_one_token(self):
        config = tiny_olmoe_config()
        reference = OlmoeForCausalLM(config).to(torch.bfloat16).eval()

        class Resident(dict):
            device = torch.device("cpu")

        weights = Resident(reference.state_dict())
        sidecar, runtime_plan, _ = plan_olmoe_streaming(
            config, ExecutionPolicy(vocab_chunk_bytes=4096),
            max_batch_tokens=1, max_context_tokens=16,
            expert_cache_bytes=0, gpu_budget_bytes=1 << 30,
            pinned_budget_bytes=1 << 30,
        )
        with PagedKVRuntime(
            layer_count=config.num_hidden_layers,
            num_query_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            page_count=config.num_hidden_layers, page_size=16,
            dtype=torch.bfloat16, device="cpu", allow_reference=True,
        ) as manager:
            cache = RequestKVCacheV1(manager, manager.create_request(16))
            with OlmoeAttentionExecutor(config, weights, kv_cache=cache,
                                        top_k=2) as executor, torch.inference_mode():
                token = torch.tensor([[1]])
                state = executor.begin(token)
                for unit in runtime_plan.units:
                    if unit.layer_id == 0:
                        state = executor(unit, weights, state)
                embedding = reference.model.embed_tokens(token)
                layer = reference.model.layers[0]
                position = torch.tensor([[0]])
                position_embeddings = reference.model.rotary_emb(embedding, position)
                attention, *_ = layer.self_attn(
                    layer.input_layernorm(embedding), position_ids=position,
                    position_embeddings=position_embeddings,
                )
                torch.testing.assert_close(state.hidden_states, embedding + attention,
                                           rtol=3e-2, atol=3e-2)
            cache.close()
            self.assertEqual(manager.page_pool.allocated_pages, 0)

    def test_b1_b4_exact_expert_workspace_and_early_budget_rejection(self):
        config = tiny_olmoe_config()
        policy = ExecutionPolicy(vocab_chunk_bytes=4096, slot_count=2)
        options = dict(max_context_tokens=32, expert_cache_bytes=0,
                       gpu_budget_bytes=1 << 30, pinned_budget_bytes=1 << 30)
        for batch in (1, 4):
            with self.subTest(batch=batch):
                sidecar, runtime_plan, budget = plan_olmoe_streaming(
                    config, policy, max_batch_tokens=batch, **options,
                )
                self.assertTrue(runtime_plan.units)
                self.assertGreaterEqual(runtime_plan.slot_bytes,
                                        runtime_plan.vocab.chunk_bytes)
                self.assertTrue(all(unit.operation != "expert"
                                    for unit in runtime_plan.units))
                self.assertTrue(any(unit.operation == "expert"
                                    for unit in sidecar.execution_plan.units))
                self.assertEqual(budget.gpu_expert_cache_bytes, 0)
                self.assertGreater(budget.gpu_expert_temporary_bytes, 0)
                self.assertGreater(budget.host_pinned_bytes, 0)
                self.assertEqual(budget.host_bridge_bytes,
                                 batch * config.num_experts_per_tok * 8)
                self.assertGreater(budget.gpu_router_bytes, 0)
                self.assertGreater(budget.gpu_dispatch_bytes, 0)
                self.assertGreater(budget.gpu_expert_work_bytes, 0)
                self.assertGreaterEqual(
                    budget.gpu_activation_bytes,
                    budget.gpu_router_bytes + budget.gpu_dispatch_bytes
                    + budget.gpu_expert_work_bytes,
                )
                self.assertEqual(budget.gpu_total_bytes,
                                 budget.gpu_resident_bytes + budget.gpu_dense_slot_bytes
                                 + budget.gpu_expert_cache_bytes
                                 + budget.gpu_expert_temporary_bytes
                                 + runtime_plan.workspace_bytes + budget.gpu_kv_bytes
                                 + budget.gpu_activation_bytes)
        _, _, small = plan_olmoe_streaming(config, policy,
                                            max_batch_tokens=1, **options)
        _, _, large = plan_olmoe_streaming(config, policy,
                                            max_batch_tokens=4, **options)
        self.assertGreater(large.gpu_activation_bytes, small.gpu_activation_bytes)
        self.assertGreater(large.host_pinned_bytes, small.host_pinned_bytes)
        with self.assertRaisesRegex(ValueError, "GPU slots, Experts"):
            plan_olmoe_streaming(config, policy, max_batch_tokens=4,
                                 **{**options, "gpu_budget_bytes": large.gpu_total_bytes - 1})
        with self.assertRaisesRegex(ValueError, "pinned staging"):
            plan_olmoe_streaming(config, policy, max_batch_tokens=4,
                                 **{**options, "pinned_budget_bytes": large.host_pinned_bytes - 1})
        with self.assertRaisesRegex(ValueError, "GPU slots, Experts"):
            plan_olmoe_streaming(config, policy, max_batch_tokens=4,
                                 **{**options, "gpu_budget_bytes": 1})
        with self.assertRaisesRegex(ValueError, "pinned staging"):
            plan_olmoe_streaming(config, policy, max_batch_tokens=4,
                                 **{**options, "pinned_budget_bytes": 1})


if __name__ == "__main__":
    unittest.main()
