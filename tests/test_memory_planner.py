import unittest

from layer_streaming import (
    ExecutionPolicy,
    LlamaModelAdapter,
    MemoryPlanner,
    KVPolicy,
    PlacementMode,
    SystemCapacity,
)

from tests.test_plan import tiny_config
from layer_streaming.attention.paged import (
    PagedWorkspaceEstimate,
    ReferencePagedExactBackend,
)
from layer_streaming.kv.selection import RGKVGPUScorer


class MemoryPlannerTest(unittest.TestCase):
    def make_planner(self, **kwargs):
        adapter = LlamaModelAdapter()
        config = tiny_config(num_hidden_layers=2, vocab_size=100)
        geometry = adapter.build_geometry(config)
        policy = ExecutionPolicy(
            cpu_weight_mode="pinned_staging",
            embedding_mode=PlacementMode.STREAMED,
            lm_head_mode=PlacementMode.STREAMED,
            vocab_chunk_bytes=4096,
        )
        plan = adapter.build_plan(config, policy)
        return MemoryPlanner(
            plan,
            geometry,
            policy=policy,
            max_context=33,
            max_prefill_tokens=8,
            kv_block_size=16,
            cuda_safety_margin_bytes=0,
            **kwargs
        )

    def test_dense_decode_reserves_expanded_kv_and_keeps_other_routes(self):
        from dataclasses import replace
        from layer_streaming.memory import dense_decode_workspace
        from layer_streaming.kv_policy import KVDataType
        from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
        from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher, default_paged_registry
        geometry = self.make_planner().geometry
        policy = KVPolicy()
        provider = GatherSDPAPrefillBackend()
        name = provider.name
        bound = dense_decode_workspace(geometry, policy, name, 33)
        self.assertEqual(bound, provider.estimate_ragged_prefill_bound(
            1, 33, 1, 1, geometry.num_attention_heads, geometry.num_key_value_heads, geometry.head_dim, 2))
        self.assertGreater(bound, 33 * geometry.num_attention_heads * geometry.head_dim * 4)
        for q in (1, 3, 4, 5, 17, 32, 33):
            total = min(q, 32)
            expected = provider.estimate_ragged_prefill_bound(
                1, 33, total, total, geometry.num_attention_heads, geometry.num_key_value_heads,
                geometry.head_dim, 2)
            self.assertEqual(dense_decode_workspace(geometry, policy, name, 33, max_query=q), expected)
            if q > 1:
                self.assertGreater(expected, bound)
        for invalid in (True, 0, -1, 2.0, 34):
            with self.assertRaisesRegex(ValueError, "continuation"):
                dense_decode_workspace(geometry, policy, name, 33, max_query=invalid)
        for bad in (True, -1, 0, geometry.max_position_embeddings + 1):
            with self.assertRaises(ValueError):
                dense_decode_workspace(geometry, policy, name, bad)
        for alternate in (replace(policy, dtype=KVDataType.FP16),
                          replace(policy, experimental_dense_decode=True),
                          replace(policy, attention_backend="native_flash_sdpa_decode")):
            self.assertEqual(dense_decode_workspace(geometry, alternate, name, 33), 0)
        self.assertEqual(dense_decode_workspace(geometry, policy, "reference_paged_exact", 33), 0)
        registry = default_paged_registry(load_cuda=False)
        from layer_streaming.kv.errors import KVUnsupportedError
        with self.assertRaises(KVUnsupportedError):
            PagedAttentionDispatcher(registry,"reference_paged_exact",prefill_provider_name=name,
                                     dense_decode_bytes=bound)
        for size in (False, -1, "0"):
            with self.assertRaises(ValueError):
                PagedAttentionDispatcher(registry,"reference_paged_exact",dense_decode_bytes=size)

    def test_prompt_layout_uses_the_enrolled_owner_and_live_rows(self):
        from dataclasses import replace
        from layer_streaming.batch_schedule import WorkItemMeta
        from layer_streaming.grouped_projection import prompt_fragment
        item = WorkItemMeta("prefill", (9,), (0,), (17,), ((1, 0),))
        shape = (1, 17, 97)
        self.assertIsNone(prompt_fragment(item, (17,), shape, 31))
        self.assertEqual(prompt_fragment(item, (25,), shape, 31), (25,))
        tail = replace(item, starts=(17,), query_lengths=(1,))
        self.assertEqual(prompt_fragment(tail, (18,), (1, 1, 97), 31), (18,))
        self.assertIsNone(prompt_fragment(replace(tail, phase="decode"), None, (1, 1, 97), 31))
        for bad in (None, (True,), (16,), (32,), [17], (17, 17)):
            with self.assertRaises(ValueError):
                prompt_fragment(item, bad, shape, 31)
        for bad in (replace(item, phase="decode"), replace(item, starts=(-1,)),
                    replace(item, starts=(2,)), replace(item, request_ids=(1, 2)),
                    replace(item, request_ids=None), replace(item, generations=()),
                    replace(item, generations=((1,),)), replace(item, starts=[0]),
                    replace(item, request_ids=[9]), replace(item, query_lengths=[17]),
                    replace(item, query_lengths=(16,))):
            with self.assertRaises(ValueError):
                prompt_fragment(bad, (17,), shape, 31)

    def test_packed_suffix_retains_live_positions_and_admitted_scratch(self):
        import torch
        from layer_streaming.attention.paged.reference import (
            _PackedSuffix, _pack_suffix_heads, GatherSDPAPrefillBackend, _gather_sdpa_workspace_breakdown,
        )
        for q, n, kv, g, d in ((1, 2, 1, 1, 8), (2, 33, 3, 4, 48), (15, 17, 2, 3, 80),
                               (1, 193, 2, 8, 128), (63, 129, 4, 1, 64), (17, 521, 2, 2, 256)):
            h = kv*g
            v = torch.arange(kv*n*d).reshape(kv, n, d).bfloat16()
            y = _pack_suffix_heads(list(v.split(7, dim=1)), g)
            self.assertTrue(y[0].transpose(0, 1).is_contiguous())
            self.assertTrue(torch.equal(y[0], v.repeat_interleave(g, dim=0)))
            seen = []
            def record(x, k, value, cq, ck, mq, mk, dropout, causal, debug, *, scale):
                self.assertEqual((x.storage_offset(), x.stride()), (0, (h*d, d, 1)))
                self.assertEqual(x.untyped_storage().nbytes(), x.numel()*x.element_size())
                seen.append((tuple(x.shape), tuple(k.shape), cq.tolist(), ck.tolist(),
                             mq, mk, dropout, causal, debug, scale))
                return x.clone(), torch.zeros(1, h, mq)
            plan = _PackedSuffix(q, n, h, d, record)
            probe = y[:, :, -q:]
            self.assertTrue(torch.equal(plan.apply(probe, y, y, 0.25), probe))
            self.assertEqual(seen, [((q,h,d), (n,h,d), [0,q], [0,n], n,n,0.,True,False,0.25)])
            b = _gather_sdpa_workspace_breakdown(batch_size=1, max_sequence_length=n,
                max_query_length=q, total_query_tokens=q, num_query_heads=h, num_kv_heads=kv,
                head_dim=d, dtype_bytes=2, explicit_mask=q>1, packed_tokens=q)
            charge = plan.workspace(b)
            self.assertEqual(charge["explicit_bytes"]-b["explicit_bytes"], 4*n*h+32+2*q*h*d)
            self.assertLessEqual(charge["total_bytes"],
                GatherSDPAPrefillBackend().estimate_ragged_prefill_bound(1,n,q,q,h,kv,d,2))

    def test_terminal_bias_uses_absolute_positions_and_rejects_gaps(self):
        import torch
        from types import SimpleNamespace
        from layer_streaming.attention.paged.reference import _continuation_bias
        from layer_streaming.kv.errors import KVUnsupportedError
        for n, q in ((2, 1), (7, 3), (16, 4), (17, 5), (31, 7)):
            row = SimpleNamespace(query_length=q, visible_length=n, left=0, right=0, kv_pad=0,
                                  sdpa_mask=q > 1, build_mask=q > 1, implicit_causal=False,
                                  positions=tuple(range(n-q, n)))
            bias = _continuation_bias(row, "prefill")
            # The value is the key index, uniform scores yield half the last visible index.
            x = torch.zeros(1, 1, q, 1)
            values = torch.arange(n, dtype=x.dtype).reshape(1, 1, n, 1)
            got = torch.nn.functional.scaled_dot_product_attention(
                x, torch.zeros_like(values), values, attn_mask=bias)
            torch.testing.assert_close(got.flatten(), torch.arange(n-q, n, dtype=x.dtype) / 2)
            if q == 1:
                self.assertIsNone(_continuation_bias(row, "decode"))
            else:
                with self.assertRaises(KVUnsupportedError):
                    _continuation_bias(row, "decode")
            row.positions = tuple(range(n-q-1, n-1))
            with self.assertRaises(KVUnsupportedError):
                _continuation_bias(row, "prefill")

    def test_kv_budget_rounds_to_blocks(self):
        planner = self.make_planner()
        estimate = planner.estimate()
        expected = 2 * 2 * 1 * 2 * 48 * 16 * 2
        self.assertEqual(estimate.kv_cache_bytes, expected)
        self.assertGreater(estimate.pinned_staging_bytes, 0)
        self.assertGreater(estimate.estimated_gpu_peak_bytes, expected)
        self.assertEqual(estimate.kv_total_context_bytes, expected)
        self.assertEqual(estimate.kv_gpu_cache_capacity_bytes, expected)
        self.assertEqual(estimate.kv_cpu_pinned_backing_bytes, 0)
        self.assertEqual(estimate.kv_gpu_migration_slots_bytes, 0)
        self.assertEqual(estimate.kv_cpu_migration_slots_bytes, 0)
        self.assertEqual(
            estimate.gpu_weight_budget_bytes,
            estimate.gpu_transfer_slots_bytes
            + estimate.resident_parameters_bytes,
        )
        self.assertEqual(
            estimate.kv_admission_required_bytes,
            estimate.kv_total_context_bytes,
        )
        self.assertEqual(
            estimate.kv_admission_capacity_bytes,
            estimate.kv_total_context_bytes,
        )
        self.assertEqual(estimate.kv_admission_headroom_bytes, 0)
        self.assertEqual(estimate.kv_decode_attention_workspace_bytes, 0)

    def test_batch_kv_page_count_and_descriptor_budget_are_explicit(self):
        single = self.make_planner().estimate()
        batched = self.make_planner(
            batch_size=3,
            kv_reserved_free_pages=2,
        ).estimate()
        self.assertEqual(batched.kv_page_count, 3 * single.kv_page_count)
        self.assertEqual(batched.kv_page_bytes, single.kv_page_bytes)
        self.assertEqual(batched.kv_cache_bytes, 3 * single.kv_cache_bytes)
        self.assertEqual(
            batched.kv_reserved_page_bytes,
            2 * single.kv_page_bytes,
        )
        pages_per_request = 3
        expected_metadata = (
            3 * pages_per_request * 4
            + (3 + 1) * 4 * 2
            + 3 * 4 * 3
            + 3 * 8 * 2 * 4
        )
        self.assertEqual(batched.kv_block_table_bytes, expected_metadata)

    def test_preflight_reports_all_capacity_failures(self):
        planner = self.make_planner()
        result = planner.preflight(
            capacity=SystemCapacity(
                cpu_available_bytes=1,
                memlock_limit_bytes=1,
                gpu_free_bytes=1,
                gpu_total_bytes=1,
            ),
            raise_on_error=False,
        )
        self.assertFalse(result.ok)
        self.assertEqual(len(result.errors), 3)
        self.assertTrue(result.suggestions)

    def test_full_logits_are_explicitly_budgeted(self):
        planner = self.make_planner(return_full_logits=True, logits_tokens=8)
        estimate = planner.estimate()
        self.assertEqual(estimate.full_logits_bytes, 1 * 8 * 100 * 4)
        self.assertEqual(estimate.lm_head_buffer_bytes, 0)

    def test_deterministic_topk_sort_workspace_is_explicit(self):
        planner = self.make_planner(top_k=10)
        estimate = planner.estimate()
        expected = 10 * (4 + 8) + planner.plan.vocab.chunk_rows * 48
        self.assertEqual(estimate.topk_bytes, expected)

    def test_kv_dtype_tiers_and_index_are_budgeted_independently(self):
        bf16 = self.make_planner().estimate()
        int8 = self.make_planner(
            kv_policy=KVPolicy(
                accuracy="quantized",
                dtype="int8",
                page_size=16,
            )
        ).estimate()
        self.assertEqual(bf16.kv_gpu_pool_bytes, 2 * int8.kv_gpu_pool_bytes)

        tiered_sparse = self.make_planner(
            kv_policy=KVPolicy(
                accuracy="sparse",
                storage="gpu_cpu_nvme",
                dtype="bf16",
                selection="quest_flat",
                reuse="prefix_persistent",
                page_size=16,
                cpu_budget_bytes=8192,
                nvme_budget_bytes=16384,
                gpu_migration_slots_bytes=2048,
                cpu_migration_slots_bytes=2048,
            )
        ).estimate()
        self.assertEqual(tiered_sparse.kv_cpu_pool_bytes, 8192)
        self.assertEqual(tiered_sparse.kv_nvme_budget_bytes, 16384)
        self.assertGreater(tiered_sparse.kv_index_bytes, 0)
        self.assertGreaterEqual(
            tiered_sparse.pinned_staging_bytes,
            bf16.pinned_staging_bytes + 8192,
        )

    def test_gpu_cpu_tier_admission_uses_explicit_byte_capacities(self):
        dense = self.make_planner().estimate()
        page_bytes = dense.kv_page_bytes
        tiered = self.make_planner(
            kv_policy=KVPolicy(
                storage="gpu_cpu",
                page_size=16,
                gpu_hot_budget_bytes=page_bytes,
                cpu_budget_bytes=dense.kv_total_context_bytes - page_bytes,
                gpu_migration_slots_bytes=2048,
                cpu_migration_slots_bytes=4096,
                gpu_high_watermark_bytes=page_bytes,
                gpu_low_watermark_bytes=0,
                cpu_high_watermark_bytes=(
                    dense.kv_total_context_bytes - page_bytes
                ),
                cpu_low_watermark_bytes=page_bytes,
            )
        ).estimate()
        self.assertEqual(
            tiered.kv_total_context_bytes, dense.kv_total_context_bytes
        )
        self.assertEqual(tiered.kv_gpu_cache_capacity_bytes, page_bytes)
        self.assertEqual(
            tiered.kv_cpu_pinned_backing_bytes,
            dense.kv_total_context_bytes - page_bytes,
        )
        self.assertEqual(tiered.kv_gpu_migration_slots_bytes, 2048)
        self.assertEqual(tiered.kv_cpu_migration_slots_bytes, 4096)
        self.assertEqual(tiered.kv_layer_page_bytes, 2048)
        self.assertEqual(tiered.kv_gpu_migration_slot_count, 1)
        self.assertEqual(tiered.kv_cpu_migration_slot_count, 2)
        self.assertEqual(
            tiered.kv_admission_capacity_bytes,
            dense.kv_total_context_bytes,
        )
        self.assertEqual(tiered.kv_admission_headroom_bytes, 0)
        self.assertEqual(
            tiered.estimated_gpu_peak_bytes,
            dense.estimated_gpu_peak_bytes
            - dense.kv_total_context_bytes
            + page_bytes
            + 2048
            + tiered.kv_device_page_table_bytes,
        )
        self.assertEqual(
            tiered.pinned_staging_bytes,
            dense.pinned_staging_bytes
            + dense.kv_total_context_bytes
            - page_bytes
            + 4096,
        )

    def test_gpu_cpu_tier_rejects_insufficient_total_capacity(self):
        dense = self.make_planner().estimate()
        with self.assertRaisesRegex(ValueError, "below total context"):
            self.make_planner(
                kv_policy=KVPolicy(
                    storage="gpu_cpu",
                    page_size=16,
                    gpu_hot_budget_bytes=dense.kv_page_bytes,
                    cpu_budget_bytes=(
                        dense.kv_total_context_bytes
                        - dense.kv_page_bytes
                        - 1
                    ),
                    gpu_migration_slots_bytes=2048,
                    cpu_migration_slots_bytes=2048,
                )
            ).estimate()

    def test_tier_migration_slots_are_complete_layer_pages(self):
        dense = self.make_planner().estimate()
        common = {
            "storage": "gpu_cpu",
            "page_size": 16,
            "gpu_hot_budget_bytes": dense.kv_page_bytes,
            "cpu_budget_bytes": dense.kv_total_context_bytes,
        }
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.make_planner(kv_policy=KVPolicy(**common)).estimate()
        with self.assertRaisesRegex(ValueError, "multiple"):
            self.make_planner(
                kv_policy=KVPolicy(
                    **common,
                    gpu_migration_slots_bytes=2049,
                    cpu_migration_slots_bytes=2048,
                )
            ).estimate()

    def test_tensorized_rgkv_index_and_workspace_are_provider_estimated(self):
        planner = self.make_planner(
            kv_policy=KVPolicy(
                accuracy="sparse",
                selection="quest_flat",
                page_size=16,
                page_budget=2,
                recent_window=16,
                quest_scorer="torch_tensorized",
            )
        )
        estimate = planner.estimate()
        pages = estimate.kv_page_count
        dimensions = (
            planner.geometry.num_key_value_heads * planner.geometry.head_dim
        )
        per_layer = RGKVGPUScorer.estimate_workspace(
            pages, dimensions
        )
        self.assertEqual(estimate.rgkv_cpu_reference_index_bytes, 0)
        self.assertEqual(
            estimate.rgkv_gpu_index_bytes,
            planner.geometry.num_hidden_layers * per_layer.index_bytes,
        )
        self.assertEqual(
            estimate.rgkv_scoring_workspace_bytes
            + estimate.rgkv_topk_workspace_bytes,
            per_layer.temporary_bytes,
        )
        self.assertEqual(
            estimate.kv_index_bytes,
            estimate.rgkv_cpu_reference_index_bytes
            + estimate.rgkv_gpu_index_bytes,
        )
        self.assertEqual(estimate.kv_selected_metadata_bytes, 2 * 64)

    def test_tier_watermarks_are_byte_based_and_bounded(self):
        dense = self.make_planner().estimate()
        common = {
            "storage": "gpu_cpu",
            "page_size": 16,
            "gpu_hot_budget_bytes": dense.kv_page_bytes,
            "cpu_budget_bytes": dense.kv_total_context_bytes,
            "gpu_migration_slots_bytes": 2048,
            "cpu_migration_slots_bytes": 2048,
        }
        with self.assertRaisesRegex(ValueError, "below its high"):
            self.make_planner(
                kv_policy=KVPolicy(
                    **common,
                    gpu_high_watermark_bytes=dense.kv_page_bytes,
                    gpu_low_watermark_bytes=dense.kv_page_bytes,
                )
            ).estimate()
        with self.assertRaisesRegex(ValueError, "exceeds tier capacity"):
            self.make_planner(
                kv_policy=KVPolicy(
                    **common,
                    cpu_high_watermark_bytes=(
                        dense.kv_total_context_bytes + 1
                    ),
                )
            ).estimate()

    def test_gather_sdpa_prefill_workspace_is_admitted(self):
        planner = self.make_planner(
            kv_prefill_backend="gather_sdpa_prefill"
        )
        estimate = planner.estimate()
        groups = (
            planner.geometry.num_attention_heads
            // planner.geometry.num_key_value_heads
        )
        gather_only = (
            estimate.kv_cache_bytes
            // planner.geometry.num_hidden_layers
        ) * (1 + groups)
        # The Provider contract also covers output, worst-case chunked mask
        # and positions, plus its local SDPA/allocator guard.  The Planner
        # must not budget only the gathered and GQA-expanded K/V tensors.
        self.assertGreater(
            estimate.kv_attention_workspace_bytes,
            gather_only + 256 * 1024,
        )
        reference = self.make_planner().estimate()
        self.assertEqual(reference.kv_attention_workspace_bytes, 0)
        self.assertEqual(
            estimate.estimated_gpu_peak_bytes
            - reference.estimated_gpu_peak_bytes,
            estimate.kv_attention_workspace_bytes,
        )

    def test_reserved_pages_equal_to_pool_are_rejected_by_planner(self):
        with self.assertRaisesRegex(ValueError, "smaller than the page pool"):
            self.make_planner(kv_reserved_free_pages=3).estimate()

    def test_workspace_budget_is_driven_by_provider_shape_interface(self):
        class FixedWorkspaceProvider(ReferencePagedExactBackend):
            name = "fixed_workspace_test"

            def __init__(self):
                self.seen_shape = None

            def estimate_workspace_shape(self, shape):
                self.validate_shape(shape)
                self.seen_shape = shape
                return PagedWorkspaceEstimate(
                    12345, "test", False, False, False
                )

        provider = FixedWorkspaceProvider()
        estimate = self.make_planner(
            kv_prefill_backend=provider.name,
            kv_prefill_provider=provider,
        ).estimate()
        self.assertEqual(estimate.kv_attention_workspace_bytes, 12345)
        self.assertEqual(provider.seen_shape.max_sequence_length, 48)
        self.assertEqual(provider.seen_shape.page_size, 16)


if __name__ == "__main__":
    unittest.main()
