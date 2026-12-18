# Workstation streaming candidate

This is a [historical workstation design note](https://github.com/lianghan224-cloud/Cascade-LLM/blob/bab725c82ff575c1f9a833fc82785c504f7c559d/docs/WORKSTATION_CLOSURE.md), not a current support matrix. Use [current status](STATUS.md) and the [tested opt-in profiles](CONTINUOUS_BATCHING.md) for V3; the examples below document the earlier design and are not qualified V3 launch recipes.

## Four minimal configurations

Set `CHECKPOINT` to an existing local checkpoint. These CUDA commands are
**target configurations, pending device validation**. They do not download
weights.

```bash
# Single-card Dense Llama, streamed weights and vocabulary.
.venv/bin/cascade run --checkpoint "$CHECKPOINT" --device cuda:0 \
  --prompt 'Hello' --max-new-tokens 4 --weight-store pinned_staging \
  --embedding-mode streamed --lm-head-mode streamed --slots 2 \
  --prefetch-depth 2

# Continuous batch, one card. POST token IDs to /v1/generate.
.venv/bin/cascade serve --checkpoint "$CHECKPOINT" --device cuda \
  --mode single --max-active 16 --max-batch-size 16 \
  --prefill-chunk-tokens 128 --page-count 256 --slots 2 \
  --gpu-weight-budget-mib 1024 --pinned-budget-mib 512

# Three-card PP, one rank per listed physical device; counts sum to model layers.
CUDA_VISIBLE_DEVICES=0,2,3 .venv/bin/torchrun --standalone --nproc_per_node=3 \
  tools/serve_gloo_pp_cpu.py --checkpoint "$CHECKPOINT" --device cuda \
  --mode pp --pp 3 --devices cuda:0,cuda:1,cuda:2 \
  --layer-counts 27,27,26 --gpu-weight-budget-mib 1024 \
  --pinned-budget-mib 512

# Single-card OLMoE. Zero persistent cache still reserves one temporary Expert.
.venv/bin/cascade run --checkpoint "$CHECKPOINT" --device cuda:0 \
  --prompt 'Hello' --max-new-tokens 4 --weight-store pinned_staging \
  --embedding-mode streamed --lm-head-mode streamed --slots 2 \
  --expert-cache-mib 0 --pinned-budget-mib 512 \
  --gpu-memory-budget-mib 8192

# OLMoE continuous batch on one card; inspect the budget first with --plan-only.
.venv/bin/cascade serve --checkpoint "$CHECKPOINT" --device cuda \
  --mode single --max-active 4 --max-batch-size 4 --page-count 256 \
  --prefill-chunk-tokens 128 --expert-cache-mib 0 \
  --gpu-memory-budget-mib 8192 --pinned-budget-mib 512 --plan-only
.venv/bin/cascade serve --checkpoint "$CHECKPOINT" --device cuda \
  --mode single --max-active 4 --max-batch-size 4 --page-count 256 \
  --prefill-chunk-tokens 128 --expert-cache-mib 0 \
  --gpu-memory-budget-mib 8192 --pinned-budget-mib 512
```

The three-card example assumes an 80-layer **Llama** checkpoint. Adjust
`--layer-counts` and budgets to actual metadata. Logical `cuda:0,1,2` map to
physical `0,2,3` through `CUDA_VISIBLE_DEVICES`.

The CPU reference is executable today with a local tiny Llama, Qwen3 Dense or OLMoE
checkpoint:

```bash
.venv/bin/cascade run --checkpoint "$CHECKPOINT" --device cpu \
  --prompt 'Hello' --max-new-tokens 2 --top-k 2
```

The service accepts `POST /v1/generate` with
`{"request_id":1,"prompt_tokens":[1,2],"sampling":{"top_k":2,"max_new_tokens":2}}`.
It returns SSE `token` and `done` events. CPU/Gloo tiny PP=2/3/4 and single-rank
tests use this same public request path.
OLMoE service currently accepts untied BF16 checkpoints on one CUDA device only;
`--gpu-memory-budget-mib` limits its complete GPU plan and is required for
`--plan-only`. The work-item token cap is derived from that budget. MoE×PP and
the Dense-only `--gpu-weight-budget-mib` option are rejected on this path.
`serve --host-arena pinned` is rejected: the service always uses a pageable
weight arena and bounded pinned staging. Set `--pinned-budget-mib` to bound
the latter. The standalone NCCL qualifier retains its separate host-arena
experiment option.

## Call and parameter trace

| Path or option | Planner and allocation | Runtime and evidence |
| --- | --- | --- |
| `run/chat/benchmark` Dense | `resolve_execution_policy` → `ExecutionPlan` → `open_dense_streaming_resources` | `MultiDtypeWeightStore` → `MixedDtypeRuntime` → `Llama31DecodeExecutor` → `GenerationSession`; focused CPU entry tests |
| `serve --mode single` CUDA | `plan_dense_rank_budget` → `DenseRankStreamingEngine` | `ContinuousBatchScheduler` → `run_batch_work_item`; CPU spy and B=16 work item test |
| `serve --mode pp --pp N` | `plan_pipeline_ranks`/`slice_pipeline_execution_plan` → per-rank `DenseRankStreamingEngine` | `PipelineBatchRuntime` → Gloo/NCCL activation transport → local KV; CPU/Gloo PP=2/3/4 HTTP tests |
| `run --device cuda:*` OLMoE | `plan_olmoe_streaming` → host store, pinned staging, Dense slots, Expert cache and temporary slot | `OlmoeAttentionExecutor` + `ExpertScheduler`/`ExpertTransferEngine`; B=1/4 CPU equation and public-entry spy |
| `serve --mode single --device cuda` OLMoE | full KV page pool and MoE activation/Expert budget → `OlmoeStreamingEngine` with shared KV manager | `ContinuousBatchScheduler` → `StreamingBatchService` → engine/ExpertScheduler; B=1/4 ragged CPU-injected service test, CUDA pending |
| `--weight-store`, `--slots`, `--prefetch-depth` | `ExecutionPolicy` and plan slot bytes | Host staging queue and `MixedDtypeRuntime`; synchronous depth 0 retained |
| `--embedding-mode`, `--lm-head-mode`, `--vocab-chunk-mib` | Vocabulary placement and chunk plan | `MixedVocabStreamingRuntime`; resident/streamed conflict rejected |
| `--max-batch-size`, `--prefill-chunk-tokens`, `--page-count` | Service queue and KV page budget | Scheduler admission, packed work items, request KV; B=16 and over-budget CPU tests |
| `--devices`, `--layer-counts`, `--pp` | Per-rank weight/KV ownership and activation budget | Sequential fill/drain and transport handshake; N=1/2/3/4/8 metadata, PP=2/3/4 Gloo |
| `--expert-cache-mib`, `--pinned-budget-mib`, `--gpu-memory-budget-mib` | OLMoE persistent/temporary Expert and host/GPU preflight | Selected Expert H2D; CPU budget tests, CUDA pending |

For compressed weights, the storage codec and H2D bytes are distinct. Existing
AWQ/GPTQ fallback decodes to BF16/FP16 in the host arena, then transfers the
expanded bytes. INT8 per-channel fallback transfers INT8 weights and BF16/FP16
scales, then dequantizes each matrix in a reusable GPU workspace. Its H2D
budget uses quantized storage bytes; GPU workspace is budgeted separately.
Metadata acceptance does not qualify real checkpoint numerics.

## Capability boundary

| Architecture and path | CPU status | Device status |
| --- | --- | --- |
| Llama BF16 Dense single, batch and N-rank PP streaming | tiny CPU and PP=2/3/4 Gloo pass | CUDA/NCCL and real weights pending |
| Qwen3 Dense | public tiny CPU Cascade executor to tokens; direct operator equation checks | real CUDA execution not yet qualified |
| OLMoE BF16/FP16 single-card | public CPU reference, actual service construction with injected CPU dependencies, B=1/4 ragged and request lifecycle pass | CUDA/real model pending |
| Mixtral, Qwen3-MoE | adapter and Expert fixture only | public execution blocked; F1 |
| MoE × N-rank PP | interface reuse planned | blocked; F2 |
| EP/TP/DP service and cross-node | topology/protocol fixtures only | public service rejects; later work |
| DeepSeek, Qwen3.5 and advanced codecs | metadata/reference only where available | blocked by capability gate |

F3 starts after numerical and capacity qualification. It measures bytes,
latency and throughput under the same memory budget before changing buffer
count, NUMA placement or overlap.

## C6 timing contract

The streaming `run`, `chat`, and `serve` paths now emit `c6` timing records.
The CPU reference run has its separate reference report. Initialization starts
after checkpoint metadata preflight, before Arena/Pinned allocation and weight
loading; `ready` follows resource construction and device synchronization.
The record includes the effective resource policy, budgets, topology and a
configuration fingerprint. A local checkpoint without an immutable revision
has `checkpoint_revision: null`; record its revision externally before any
cross-engine comparison. Full Pinned and Pinned staging require separate
initialization records. Online mode switching is unsupported; switch latency
is unavailable, not zero.

`request_ttft_seconds` ends only when the first sampled token can be handed to
the observed layer. `warm_ttft_seconds` is present only for requests started
after `ready`; `cold_first_token_seconds` uses the same process clock from
initialization to the first delivered token. `generation_seconds` runs from
request submission to completion with device synchronization. Offline run/chat
start at the engine call. Service records begin when the HTTP server receives
the request and end when the terminal event enters its bounded SSE queue;
network transit and client consumption are outside that scope. Queue and
staging wait are inside service TTFT. The legacy run `time_to_first_token_ms`
retains its prefill-return boundary and `load_time_seconds` retains checkpoint
fill only. Do not compare either legacy field with the new complete-generation
metrics.

`benchmark` reports `measurement_kind: preset_token_forward_microbenchmark`:
it uses preset continuation tokens and has no sampled first token or complete
generation time. For AirLLM, wrap each engine's full sampled `generate` call
with `layer_streaming.timing.measure_complete_generation`, synchronizing the
participating device before and after. Count only actual added tokens, per
request for ragged batches, excluding prompt and padding. Supply matching
`checkpoint_revision`, raw `input_ids`, `max_new_tokens`, `sampling`/EOS,
`batch`, `dtype`, `gpu_budget_bytes`, and `devices` in both workload records.
Save the two records as JSON and run:

```bash
.venv/bin/python tools/compare_generation_reports.py \
  --cascade "$RESULTS/cascade-complete.json" \
  --airllm "$RESULTS/airllm-complete.json"
```

The comparator requires identical workload and positive equal actual output
token counts. It reports `AirLLM generation_seconds / Cascade
generation_seconds`; TTFT and decode comparisons require matching boundaries
and recorded token timestamps. No AirLLM or GPU result is claimed here.
