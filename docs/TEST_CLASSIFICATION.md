# Test classification

Classification is a run boundary, not a coverage certificate. Only explicit profiles are default CPU execution. Unknown modules are not automatically discovered or imported.

| File | Classification | Basis |
|---|---|---|
| test_active_tier_cli.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_active_tier_coordinator.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_active_tier_qualification_runner.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_active_tier_runtime.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_adapter_geometry.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_advanced_preflight.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_advanced_text_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_api_contract.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_backend_capability.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_batch_scheduler.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_batch_work_item.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_batch_work_item_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_benchmark_request_lifecycle.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_benchmarking.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_capability_state.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_chat_generation_lifecycle.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_chat_session_load.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_checkpoint_manifest.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_checkpoint_validation.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_cleanup_contracts.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_cli.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_compare_reference_diagnostics.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_compare_step_topk.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_compatibility_report.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_compatibility_resolver.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_compressed_tensors_checkpoint.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_config_cli.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_cpu_reference_entry.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_cross_node.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_cutlass_provider.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_data_parallel.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_fp8.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_mla.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_moe.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_routing.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_text_tokens_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_v2_tower_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_v2_weights.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_v3_tower_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_deepseek_v3_weights.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_dense_decode_execution.py | CPU_ONLY | Explicit reviewed dense_fake profile; guarded actual results retained |
| test_dense_decode_validator.py | CPU_ONLY | Explicit reviewed dense_fake profile; guarded actual results retained |
| test_dense_r68_lifecycle.py | CPU_ONLY | Explicit reviewed dense_fake profile; guarded actual results retained |
| test_dense_side_stream_contract.py | CPU_ONLY | Explicit reviewed dense_fake profile; guarded actual results retained |
| test_device_kv_metadata.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_device_paged_attention_abi.py | CONDITIONAL | CONDITIONAL; mixed CPU and actual GPU cases |
| test_docker_contracts.py | CPU_ONLY | Explicit reviewed deployment profile; guarded actual results retained |
| test_engine_resources.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_expert_parallel.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_fixed_batch_kv.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_fused_provider_dispatch.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_gather_sdpa_prefill_qualification.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_generation_session.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_generation_session_active_tier.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_generation_timing.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_gloo_batch_service.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_gloo_ragged_model.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_gloo_transport.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_gpu_hot_cache.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_hardware_profile.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_hardware_provider_registry.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_humaneval_isolation.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_hybrid_state.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_int4_pack_unpack.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_kv_b21_closure.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_kv_cache.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_kv_cuda_async_harness.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_kv_framework_v1.py | CONDITIONAL | CONDITIONAL; includes real device cases |
| test_kv_lifecycle_hardening.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_kv_long_stability.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_kv_metrics.py | CONDITIONAL | CONDITIONAL; contains one real CUDA Event test |
| test_kv_policy.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_kv_remediation.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_kv_resource_audit.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_linear_backends.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_llama70b_qualification_runner.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_llama70b_single_gpu_benchmark.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_llama_reference.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_memory_metadata_only.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_memory_planner.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_mixed_dtype_plan.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_mixtral_adapter.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_adapter.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_backends.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_continuous_ready.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_policy_benchmark.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_residency_cache.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_routing_dispatch.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_streaming_cuda.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_moe_weight_objects.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_no_prefetch_runtime.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_numerical_contract.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_numerical_contract_registry_hardware.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_olmoe_engine_plan.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_olmoe_ordered_combine.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_olmoe_public_batch.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_olmoe_service_batch.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_olmoe_stream_handoff.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_packed_output_selection.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_packed_quant.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_page_local_sdpa.py | GPU_REQUIRED | Cases explicitly require CUDA; not default CPU acceptance |
| test_parallel_grid.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_pinned_cpu_store.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_pipeline_batch.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_pipeline_idle.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_pipeline_n_failure.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_pipeline_ragged_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_pipeline_topology.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_plan.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_policy_resolution.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_portable_deployment.py | CPU_ONLY | Explicit reviewed deployment profile; guarded actual results retained |
| test_prefix_cache_budget.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_provider_build_metadata.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qualification_mechanical.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qualify_llama_pp2_nccl.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_quantization_cache.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_quantization_spec.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_quest_compact.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_quest_quality_gate.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_quest_tensorized.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_decoder_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_delta.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_full_attention.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_moe_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_text_tokens_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_text_tower_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen35_text_weights.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen3_adapter.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen3_moe_adapter.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_qwen3_public_cpu.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_replay_validation_service.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_active_tier.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_api.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_device_attention_gate.py | CONDITIONAL | CONDITIONAL; explicit CUDA skip guards and CPU tensorized cases |
| test_rgkv_device_attention_runner.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_e2e_runner.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_hot_path_audit.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_index.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_lifecycle_transactions.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_rgkv_quality_runner.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_run_report.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_runtime_failure.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_runtime_order.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_runtime_unit_selection.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_serve_entry.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_serve_pp3_integration.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_service_sse.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_single_token_prefill.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_stability.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_startup_metrics.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_static_placement.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_tensor_migration.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_tensor_parallel.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_tiered_fences.py | CPU_ONLY | Explicit reviewed lifecycle profile; guarded actual results retained |
| test_tiered_streaming_attention.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_timeline.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_tiny_model_e2e.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_tiny_ragged_batch_e2e.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_tool_kv_lifecycle.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_validation_data.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |
| test_vocab.py | CPU_ONLY | Explicit reviewed basic profile; guarded actual results retained |
| test_weight_store.py | CONDITIONAL | Not approved for automatic execution; dynamic/environment/model/subprocess side effects not exhaustively reviewed |

Exact runtime IDs and Host traces are in the external execution bundle. Full static definitions are in FINAL_SYNTAX_AND_TEST_DEFINITIONS.json; they were not all executed. GPU/model/benchmark modules require separately reviewed target execution.
