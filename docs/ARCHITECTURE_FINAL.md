# Current architecture

Public import paths are preserved. Existing flat modules were not mechanically moved into new packages; that would add migration risk without a functional benefit.

| Role | Actual implementation |
|---|---|
| CLI/config | layer_streaming/cli.py, config_cli.py, policy_resolution.py; tools/run_llama31.py |
| Model geometry/checkpoint | adapter.py, model_config.py, checkpoint.py, execution_plan.py, specs.py |
| Weights | multi_dtype_store.py, mixed_runtime.py, mixed_vocab.py, placement.py, memory.py |
| Public model execution | engine.py, llama31.py, generation_session.py; MoE code under moe/ |
| KV | kv/runtime.py, active_runtime.py, api.py, ragged_api.py, ownership.py, page_pool.py, fence.py |
| Active Tier | kv/stores/{active_tier,hot_cache,pinned_cpu,tiered}.py |
| Attention | attention/paged/{routing,dispatcher,reference}.py; providers/generic_cuda and smXX |
| Query readiness | kv/ready.py and producer capture in llama31.py |
| Completion reports | kv/metrics.py, kv/runtime_profile.py, reporting.py |
| Batched service | service.py, batch_scheduler.py, engine.py, tools/serve_gloo_pp_cpu.py |
| Tests | existing tests/test_*.py retained; tests/cpu_profiles.json and tools/run_cpu_{profile,file}.py |
| Default deployment | deployment/docker/; legacy paths forward to canonical files |

## Static execution chain

CLI run -> tools/run_llama31 -> local config/tokenizer and checkpoint header validation -> policy + execution plan -> MemoryPlanner -> engine.open_dense_streaming_resources -> MultiDtypeWeightStore CPU arena -> MixedDtypeRuntime GPU weight slots -> Llama31DecodeExecutor callbacks -> RequestKVCacheV1 -> PagedKVRuntime -> KVExecutionCoordinator -> dispatcher/provider -> GenerationSession -> logits/tokens/report.

The store uses safetensors safe_open(device=cpu), validates the complete index and shape/dtype contract before filling CPU storage. Copy and compute streams use ready/reuse Events to protect bounded slots. Generic CUDA compiles embedded source to target PTX with NVRTC and launches with the Driver API on the current stream. Optional fused providers remain separately gated; generic does not depend on nvcc.

The authoritative workload classifier preserves main's distinction among full/chunked prefill, short suffix and decode. Full/chunked prefill requires an explicitly permitted fallback when Generic lacks capability. RGKV explicit Tiered routing and main's reference/SDPA workspace fixes were preserved by three-way merge.

## Experimental Dense boundary

There is one coordinator and one implementation, not two default production variants. `experimental_dense_decode` is a strict bool, false by default and serialized in the policy. Only an explicit opt-in can enter the R6.8 CUDA fast path. Private diagnostic seams remain for CPU tests, not public admission proof.

The opt-in additionally requires exact gpu_cpu/request_only/all-page selection, valid geometry, exact audited provider/function identities, native allocator, no capture, a ready-Q ticket for the exact query view, resident pages, and current generation/epoch/slot checks. Producer -> consumer ordering and allocator registration precede consumer reads. Metadata, launch and completion Event are bound to the caller stream. No Tiered replay is allowed after device submission.

Ready-Q is a process-local trusted-code declaration, not a security boundary or an automatic proof that an arbitrary caller chose the real producer. Switch-and-restore or concurrent mutation inside audited provider code remains outside proof. These facts retain hardware qualification blockers.

## Resource states

```text
acquired/no-work -> abort -> released/closed
acquired + work queued -> submitted -> same Guard Event completed -> released once/closed
submission/record/wait failure -> failed Fence + retained ownership/refs
coverage edge missing -> UNPROVEN + retained ownership/refs
```

Submitted, Event-completed, Fence failed, UNPROVEN and closed are independent facts. A failed Fence is not forcibly relabelled UNPROVEN. Timeout alone never proves safe release. Some unproven states have no implemented recovery and retain resources; process exit is not cleanup proof. Reclose is tested on CPU with fake Events; real allocator/lifetime proof is PARTIAL.

Completion reports count actual engine calls, statuses and completion associations. Legacy fields project from the same ledger. `pending_calls` includes failed tracked operations whose completion remains unproven and submitted calls with missing Fence registration; it is not a successful-call counter.

No numeric tolerance, CUDA kernel math, model-specific kernel or hot-cache policy was changed in this cleanup.
