# KV 缓存退役：契约与回归对应表

[删除前的完整源码](https://github.com/lianghan224-cloud/Cascade-LLM/tree/a094b2733974e2274bec3719a6be8efffd8b70e0)保留历史消融工具与实现。旧用例 1–11 位于 `tests/test_kv_cache.py::KVCacheTest`，用例 12 位于 `tests/test_stability.py::StabilityTest`。下表使用 R = `tests/test_kv_retirement_contract.py::KVRetirementContractTest`、F = `tests/test_kv_framework_v1.py::KVFrameworkV1CPUTest`、P = `tests/test_page_invariance.py::PageInvarianceTest`。这是 CPU 合同与输入覆盖，不构成 CUDA、真实模型或生产资格证明。

自动回归由 `paged_correctness`、`lifecycle` 和 `kv_retirement` 覆盖。`kv_retirement` 在同一 CPU 防护和进程隔离下精确运行 5 个模块的 10 个方法，不导入其余测试到执行列表；Native 方法使用替身算子，不初始化 CUDA。

|#|旧测试|现代覆盖、退役边界|
|---|---|---|
|1|test_append_uses_stable_preallocated_page_arena|R.test_arena_pointers_stable_across_append_and_page_boundary：逐层 K/V 两个 data_ptr 不变、跨页且检查实际数值。|
|2|test_reset_release_and_page_reuse|R.test_clear_reappend_reuses_pages_but_rejects_old_generation；F.test_page_generation_rejects_stale_handle：同请求 clear 后同物理页 ID、不同 generation、旧句柄拒绝、无活动请求。|
|3|test_capacity_and_order_errors_are_controlled|R.test_duplicate_layer_transaction_rejected_and_request_recovers + F.test_admission_and_release_are_predictable：旧“第一层必须是 0”属于具体实现，现代按 completed_layers 唯一集合提交，测试重复层拒绝、未提前发布、请求上限/总容量；不引入无根据的顺序限制。|
|4|test_noncontiguous_physical_pages_follow_request_table|F.test_chunked_prefill_reads_random_noncontiguous_pages：物理 0,2，独立 FP32 oracle 检查输出；P.test_reference_gqa_page_invariance 另验页大小和 FP64 oracle。|
|5|test_fork_shares_sealed_pages_and_copies_mutable_tail|R.test_fork_parent_child_divergent_write_preserves_sealed_prefix_and_payload + F.test_fork_tail_cow_beam_and_speculative_commit：检查满页共享、写后尾页隔离和 parent/child 实际 KV 值。旧的“fork 当场复制”已被惰性 COW 取代；不要求两种实现拷贝时点一致。|
|6|test_dense_paged_attention_matches_sdpa_for_gqa_prefill_and_decode|R.test_gqa_prefill_and_terminal_decode_independent_sdpa：不同组的 dyadic fixture，对独立 FP32 SDPA 检查两阶段，atol=rtol=0；R.test_gqa_nonuniform_prefill_and_decode_match_fp64_and_reject_wrong_k_group 增加非零非均匀 Q/K/V、跨页连续 Decode、FP64 因果对照以及 K 单独错组负控，与 BF16 舍入的 oracle 逐位一致；F.test_ragged_batch_prefill_mha_gqa_and_mqa 和 P.test_reference_gqa_page_invariance 提供随机额外控制。不是新 GPU 证明。别用名称含 prefill_decode 的 CUDA 测试冒充双阶段：test_kv_framework_v1.py:705–725 单次全 Prefill 且选择 reference。|
|7|test_online_paged_attention_avoids_full_kv_materialization|tests/test_tiered_streaming_attention.py::TieredStreamingAttentionTest.test_six_page_request_uses_one_page_working_set_and_matches_reference：单页 loader 峰值、实际访序、FP32 SDPA、full_kv_workspace=False。仅限作此承诺的 Tiered 路径；旧专有统计字段退役，Native/Gather 不承诺零完整物化。|
|8|test_single_page_decode_does_not_pass_an_all_true_mask_to_sdpa|tests/test_gather_sdpa_absolute_positions.py::GatherAbsolutePositionsTest.test_legacy_single_query_at_nonterminal_position_masks_later_keys 同时验证终点无遮挡、非终点必须有 mask；tests/test_native_flash_sdpa_decode.py::NativeFlashDecodeTest.test_grouped_operand_replay_uses_valid_slots_and_exact_native_op_contract 检查实际传给替身 ATen op 的 kwargs 无 mask。旧“关键字必须缺席”不是跨 API 契约；None 亦不物化全真 mask。|
|9|test_attention_inputs_fail_before_materialization|R.test_empty_bad_layer_and_bad_group_rejected_before_backend + tests/test_gather_sdpa_absolute_positions.py::GatherAbsolutePositionsTest.test_malformed_positions_reject_before_gather_or_sdpa：空 KV、层越界、groups 错误在 execute/execute_device 前拒绝，位置错误时不 concat/不调 SDPA。|
|10|test_reset_is_atomic_when_a_page_is_pinned|R.test_pinned_reset_preserves_both_pages_and_committed_payload：已提交的两页请求，单页手动 pin，reset 明确失败且两页、refcount、长度和 payload 未改；unpin 后归零。只证明已提交、无 pending append 的该例，不推广所有 tier。|
|11|test_one_hundred_allocate_release_cycles_restore_all_pages|R.test_hundred_fresh_request_cycles_return_all_resources：每轮新建、跨页 append、release 后请求零、占页零、空闲页全数、pool invariants 成立；100 次；另有 tests/test_rgkv_lifecycle_transactions.py::RgkvLifecycleTransactionTest.test_fork_cow_rollback_release_1000_cycles_has_no_index_drift（存活母请求场景，不能单独替代前者）。|
|12|test_kv_resource_snapshot_tracks_release|tests/test_stability.py::StabilityTest.test_paged_kv_snapshot_tracks_request_release，现代 RequestKVCacheV1 的快照两页/一请求→零/零，与旧观察字段等价。保留现代方法；只退役旧方法与其专用导入。|

页状态值的冻结合同不变。COW 复制中止时，实际页池会解除两端的 IO pin 并将未发布目标页恢复为 ALLOCATED：`layer_streaming/kv/page_pool.py::abort_copy`；对应 `tests/test_kv_lifecycle_hardening.py::KVLifecycleHardeningTest.test_copy_pins_source_and_target_until_abort`。旧孤立转移表并非该路径。
