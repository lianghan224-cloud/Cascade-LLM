# Deferred device validation (V01–V07)

Run against one recorded Git SHA. Record checkpoint repository and immutable revision, local path, input token IDs, Python and driver versions, device topology, effective policy, command, exit code, and result path. CPU fixtures listed below are simulation evidence only. A device case passes only after its stated measurements and numerical checks are recorded; keep missing hardware or weights as `not_run`.

V01–V07 are test recipes, not authorization to run them or proof of test execution. The frozen V3 short-model and Llama 2K cells are documented in [current status](STATUS.md). Unclassified tests must not be selected for automatic execution: use the allowlists in `tests/cpu_profiles.json` and the [test classification](TEST_CLASSIFICATION.md). In particular V01's historical whole-tree discovery command is **not** an approved default. 70B remains deferred.

## Common local preflight

```bash
.venv/bin/cascade validate --checkpoint "$CHECKPOINT" --metadata-only --output "$RESULTS/metadata.json"
.venv/bin/cascade run --help
.venv/bin/cascade chat --help
.venv/bin/cascade benchmark --help
.venv/bin/python tools/soak_tiny.py --help
```

Set `CHECKPOINT` to an already downloaded, revision-pinned local directory and `RESULTS` to a writable result directory. The validation command checks local metadata; it does not establish numerical or device support. Capture full stdout/stderr for each invocation.

| Case | CPU evidence now | Device run and pass condition |
| --- | --- | --- |
| V01 | `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` (CPU only); tiny metadata preflight | For revision-pinned Llama 8B BF16 and 70B INT8, run `.venv/bin/cascade validate --checkpoint "$CHECKPOINT" --output "$RESULTS/validate.json"`, `.venv/bin/cascade run --checkpoint "$CHECKPOINT" --prompt "$PROMPT" --max-new-tokens 16`, `.venv/bin/cascade chat --checkpoint "$CHECKPOINT" --prompt "$PROMPT" --max-new-tokens 16 --seed 1`, `.venv/bin/cascade benchmark --checkpoint "$CHECKPOINT" --output "$RESULTS/benchmark.json" --preset smoke`, and `.venv/bin/python tools/soak_tiny.py --checkpoint "$CHECKPOINT" --output "$RESULTS/soak.json" --decode-tokens 1000`. Use fixed prompt and seed where supported. Compare step logits and greedy IDs with the reference; record effective dtype, peak device memory, exit status and stable completion. |
| V02 | `.venv/bin/python -m unittest discover -s tests -p 'test_moe*.py'` plus `test_olmoe_service_batch.py`, `test_mixtral_adapter.py` and `test_qwen3_moe_adapter.py` | On OLMoE, Mixtral and Qwen3-MoE revisions, compare all-resident and on-demand expert execution with zero/LRU caches, hot/cold routing and cancellation. Pass when router IDs, combined outputs and post-cancel cache accounting match reference; report H2D bytes per output token, TTFT, P95 TPOT and throughput. OLMoE has public single-card CUDA run and service entry points; both require device qualification. Mixtral and Qwen3-MoE remain adapter-only. |
| V03 | `.venv/bin/python -m unittest discover -s tests -p 'test_qwen3*.py'` and quantization fixture tests | Pin Qwen3 Dense and AWQ/GPTQ revisions. Run metadata preflight first, then `.venv/bin/cascade run` and `.venv/bin/cascade benchmark` with matching codec/backend flags from `--help`. Pass when original layout and scale metadata are accepted, output meets recorded tolerance, and selected fallback/backend is explicit. |
| V04 | `.venv/bin/python -m unittest discover -s tests -p 'test_pipeline*.py'` and DP/microbatch CPU fixtures; `tools/qualify_llama_pp2_nccl.py --plan-only` and `cascade serve --plan-only` check local PP=2 ownership | First use the short single/PP=2 NCCL command below with one revision-pinned BF16 Llama checkpoint. Require both process exits 0, per-step greedy IDs equal, maximum absolute logit error at most 0.03, rank-local weight ownership complete/disjoint, KV pages released and peak memory within budget. Then qualify the CUDA/NCCL `cascade serve` path with the same checkpoint and IDs. The PP=2 service wiring is unqualified; 3/4/8 GPUs, DP×PP and wider transport remain pending. |
| V05 | `.venv/bin/python -m unittest discover -s tests -p 'test_expert_parallel.py'` and TP/combined CPU fixtures | EP=2/4/8, PP×EP, TP=2/4 and PP×TP on real devices. Include empty/hot ranks and failure cleanup. Pass when rank loads, stable token order and final output match the reference; record communication time. Device collective launcher is pending. |
| V06 | `.venv/bin/python -m unittest discover -s tests -p 'test_service_sse.py'`; CPU single/Gloo service short generation, cancellation and worker-exit fixtures | Use the real batch service and fixed-seed load at recorded concurrency/context limits; disconnect clients mid-request. Pass when success rate, P95 latency, queue depth, memory and release counts stay within a declared budget over the declared soak duration. CUDA/NCCL real-model startup and load harness remain pending V04. |
| V07 | `.venv/bin/python -m unittest discover -s tests -p 'test_cross_node.py'`; `.venv/bin/python tools/preflight_deepseek_v2_lite.py --checkpoint "$CHECKPOINT" --output "$RESULTS/v2-lite-metadata.json"` for DeepSeek V2-Lite; `.venv/bin/python tools/preflight_deepseek_fp8.py --checkpoint "$CHECKPOINT" --output "$RESULTS/fp8-metadata.json"` and `.venv/bin/python tools/preflight_deepseek_v3_text.py --checkpoint "$CHECKPOINT" --output "$RESULTS/v3-text-metadata.json"` for DeepSeek V3; `.venv/bin/python tools/preflight_qwen35_text.py --checkpoint "$CHECKPOINT" --output "$RESULTS/qwen35-text-metadata.json"` for Qwen3.5 dense or MoE text | On 2 nodes × 4 GPUs first, then 16/32 ranks, verify network links, operator availability, state ownership, weight layout and per-rank capacity before generation. DeepSeek V2-Lite/V3 and Qwen3.5 currently fail the capability gate before weight allocation; implementation and numerical qualification are pending. BW1000 and NVMe need separate backend checks. Pass only after cross-node numerical, recovery, capacity and stability records exist. |

Use an installed Wheel environment's Python when validating the installed package. Do not infer support from CPU fixtures or metadata acceptance.

For the M2.2 two-rank CPU service smoke, create a tiny local BF16 checkpoint with `tools/create_tiny_llama_checkpoint.py`, then run `.venv/bin/torchrun --standalone --nproc_per_node=2 tools/serve_gloo_pp_cpu.py --checkpoint "$CHECKPOINT" --port 8000`. POST `{"request_id":1,"prompt_tokens":[1,4],"sampling":{"top_k":3,"max_new_tokens":2}}` to `/v1/generate`; require HTTP 200, two `token` events and one `done` event. Send SIGINT to the launcher; require bounded exit and record its signal-dependent exit code. This command is CPU Gloo only and does not qualify the V04/V06 device cases.

`cascade serve` supports `--mode single --device cpu` in one process and
`--mode pp --pp N --device cpu` under N-process `torchrun`. Both accept `--plan-only`
without allocating a KV runtime or process group. The report gives effective
queue limits, rank-local weight bytes, KV capacity and the 128 MiB CPU fixture
limit. All PP ranks run on one node. The service explicitly rejects non-Llama, tied or non-BF16 weights,
DP/EP/TP other than 1, and unsupported device/options.
Prompt token IDs outside vocabulary or total context fail at admission.

After the short NCCL qualifier above exits 0 on idle devices, run the service
with the same local checkpoint and fixed request body:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/cascade serve --checkpoint "$CHECKPOINT" --device cuda --mode single --top-k 3 --port 8000
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --standalone --nproc_per_node=2 tools/serve_gloo_pp_cpu.py --checkpoint "$CHECKPOINT" --device cuda --mode pp2 --top-k 3 --port 8000
```

Run commands separately. Record the two exit codes, request/response event
trace, post-close KV pages on every rank, peak allocated/reserved VRAM,
CPU arena bytes and pinned status, and rank weight ownership from `--plan-only`.
Capture the service startup JSON for arena allocation, checkpoint fill,
resident load and runtime ready; time first token at the client. Compare service
greedy IDs with the single-GPU qualifier. The qualifier supplies per-step logits
for its own single/PP numerical comparison. Exercise cancellation, disconnect and rank failure;
require error/done termination, KV release, process-group teardown and bounded
exit. These CUDA/NCCL service checks are `not_run` until V04 device conditions
are met; CPU/Gloo results do not qualify them.

## V04 first single-GPU and PP=2 NCCL short check

Use the same locally available, revision-pinned BF16 Llama 8B checkpoint and raw token IDs in both commands. Before each run, record `nvidia-smi --query-gpu=index,memory.free,memory.used,utilization.gpu --format=csv` and other compute processes. Each selected GPU needs the rank's planned weights, KV bytes and at least 1024 MiB free safety margin. A busy GPU or missing checkpoint is `not_run`, even when a tiny shared-GPU smoke produces matching logits.

```bash
export CHECKPOINT=/path/to/revision-pinned-llama-8b
export RESULTS=/path/to/v04-results
mkdir -p "$RESULTS"
.venv/bin/python tools/qualify_llama_pp2_nccl.py --checkpoint "$CHECKPOINT" --mode pp2 --input-ids 1,2,3 --max-new-tokens 4 --plan-only --output "$RESULTS/pp2-plan.json"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/qualify_llama_pp2_nccl.py --checkpoint "$CHECKPOINT" --mode single --input-ids 1,2,3 --max-new-tokens 4 --host-arena pageable --output "$RESULTS/single.json"
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/torchrun --standalone --nproc_per_node=2 tools/qualify_llama_pp2_nccl.py --checkpoint "$CHECKPOINT" --mode pp2 --input-ids 1,2,3 --max-new-tokens 4 --host-arena pageable --output "$RESULTS/pp2.json"
```

Record both command exit codes. The result JSON contains each step's full last-position logits and greedy token, each rank's layer/weight ownership, KV peak and post-release pages, peak CUDA allocated/reserved bytes, and startup seconds for host arena allocation, checkpoint fill, resident H2D load, runtime initialization and first token. Compare steps numerically only when both commands exit 0. The first short run uses pageable rank-local host arenas; a pinned run can follow with the same revision, IDs and devices after the baseline passes. Full-pinned versus staging performance remains V01/V06 work.

## Startup and staging comparisons added to V01, V02 and V06

V01 uses the same revision-pinned checkpoint, prompt, granularity, slot count, prefetch depth and batch size for both stores. Run separate processes after recording the filesystem cache state. Label a run `cold` only when both checkpoint data and process state are cold; label an OS-cache-warm new process `warm`; measure `steady` from repeated tokens in the same loaded runtime. Keep each run's effective policy and report path.

```bash
.venv/bin/cascade run --checkpoint "$CHECKPOINT" --prompt "$PROMPT" --max-new-tokens 16 --granularity matrix_group --slots 2 --prefetch-depth 2 --weight-store full_pinned --output "$RESULTS/v01-full-pinned.json"
.venv/bin/cascade run --checkpoint "$CHECKPOINT" --prompt "$PROMPT" --max-new-tokens 16 --granularity matrix_group --slots 2 --prefetch-depth 2 --weight-store pinned_staging --output "$RESULTS/v01-staging.json"
```

Compare `timings.load_time_seconds` with `timings.startup_breakdown_seconds` (arena allocation, checkpoint fill, resident load, runtime ready and first token). The legacy load field remains checkpoint fill only. Compare `pipeline.h2d_bytes` under its existing transformer-only meaning and `pipeline.total_inference_h2d_bytes` across transformer, embedding and LM Head. Inspect `pipeline.pageable_to_pinned_copy_bytes`, staging timeline, LM Head copy/wait, ready-queue empty wait, GPU copy/compute timeline, peak CPU pinned/pageable bytes and GPU memory. Pass the comparison when numerical output matches at the chosen tolerance and all timings/bytes have the documented scope; performance ranking is a measured result, not a gate.

V02 runs the same MoE request trace with cache hits, cold expert misses and queued misses. For each route record cache state, expert IDs, pageable→pinned bytes/time, expert H2D bytes/time, queue wait, compute, output, cancellation and cleanup. Compare per-token timelines and report whether CPU copy, H2D or compute lies on the critical path. The public OLMoE CUDA runner requires device qualification; Mixtral and Qwen3-MoE remain blocked.

V06 repeats load/unload cycles and observes concurrent instances at a declared count and memory budget. Record process RSS, pinned bytes, GPU allocated/reserved/peak bytes, queue depth and post-close residuals per cycle. Use a fixed checkpoint and input. Pass when output remains correct and resources return to the declared baseline tolerance after every close. Real-model service startup and the multi-instance harness remain pending.

Only after those timelines identify a bottleneck should the next change target asynchronous LM Head staging, NUMA placement or a different buffer count; rerun the same cases after any change.


## Workstation validation sequence V-W1–V-W5

Use one immutable checkpoint revision, identical raw input IDs, a fixed seed,
and a result directory outside the repository. Record exit codes, effective
policy, host pageable/pinned bytes, H2D bytes by actual dtype, KV/expert page
release, peak allocated/reserved VRAM and per-step greedy IDs. A failed exit
code is not a numerical pass. CPU fixtures are recorded separately from GPU.

| Case | Reproduction | Pass condition |
| --- | --- | --- |
| V-W1 Dense capacity/numerics | First run the V04 single-GPU qualifier on Llama 8B; then `cascade run --checkpoint "$CHECKPOINT" --device cuda:0 --prompt "$PROMPT" --max-new-tokens 16 --weight-store pinned_staging --slots 2 --embedding-mode streamed --lm-head-mode streamed --output "$RESULTS/dense.json"`. Repeat with the fixed 70B INT8 revision after metadata validation. | Exit 0, reference greedy/logits within recorded tolerance, actual format-specific H2D bytes and measured peak within planned slots/KV/activation budget, including INT8 GPU dequant workspace. At least one checkpoint must exceed its GPU weight budget. |
| V-W2 batch/service | Start `cascade serve --checkpoint "$CHECKPOINT" --device cuda --mode single --max-active 16 --max-batch-size 16 --page-count 256`; POST fixed B=1/2/4/8/16 token ID requests to `/v1/generate`, then cancel and disconnect selected clients. | Same per-request IDs as serial reference; one Dense prepare/H2D per transfer unit per work item; bounded SSE queues and released KV on done/error/cancel. |
| V-W3 N-card PP | Run V04 PP=2 first; then for the same 32-layer Llama 8B use `CUDA_VISIBLE_DEVICES=0,1,2 .venv/bin/torchrun --standalone --nproc_per_node=3 tools/serve_gloo_pp_cpu.py --checkpoint "$CHECKPOINT" --device cuda --mode pp --pp 3 --layer-counts 11,11,10 --port 8000`. For an 80-layer checkpoint use `27,27,26` instead. Increase to 4/8 only with matching GPUs and layer counts. | PP=2/3 numerics match single-card baseline; each rank loads only owned weights/KV, respects its own budget, releases resources after success, cancel and injected middle-rank failure. All ranks exit in bounded time. |
| V-W4 OLMoE | First `cascade run --checkpoint "$CHECKPOINT" --device cuda:0 --prompt "$PROMPT" --top-k 2 --max-new-tokens 4 --expert-cache-mib 0 --pinned-budget-mib 512 --gpu-memory-budget-mib 8192 --output "$RESULTS/olmoe-zero-cache.json"`; then use the single-card batch service command below with the same checkpoint and B=1/4 requests. Repeat with finite cache. | Exact routed Expert IDs, per-request tokens and weighted output match HF reference; only selected misses transfer once per work item, zero-cache temporary slot advances, queue/KV/cache/event accounting clears on done, cancel, disconnect, error and close. Record measured peak against full pool/activation plan and process exit 0. |

OLMoE single-card batch service command, after setting `CHECKPOINT` to an
existing immutable local OLMoE BF16 revision. Inspect the plan before serving;
adjust budgets and page count to the recorded device capacity. CPU injection
tests do not qualify this CUDA path.

```bash
.venv/bin/cascade serve --checkpoint "$CHECKPOINT" --device cuda --mode single \
  --max-active 4 --max-batch-size 4 --prefill-chunk-tokens 128 \
  --page-count 256 --page-size 16 --top-k 2 --expert-cache-mib 0 \
  --gpu-memory-budget-mib 8192 --pinned-budget-mib 512 --plan-only
.venv/bin/cascade serve --checkpoint "$CHECKPOINT" --device cuda --mode single \
  --max-active 4 --max-batch-size 4 --prefill-chunk-tokens 128 \
  --page-count 256 --page-size 16 --top-k 2 --expert-cache-mib 0 \
  --gpu-memory-budget-mib 8192 --pinned-budget-mib 512 --port 8000
curl -N -H 'Content-Type: application/json' -d '{"request_id":1,"prompt_tokens":[1,2],"sampling":{"top_k":2,"max_new_tokens":4},"seed":1}' http://127.0.0.1:8000/v1/generate
```
| V-W5 lifecycle/timelines | Repeat V-W1/2/3/4 in fresh processes and concurrent instances under a declared memory budget; then run the V01 pinned/staging comparison. | Startup breakdown, CPU copy, H2D and compute timelines locate the critical path; outputs stay correct and memory returns to a declared post-close tolerance. Performance and long-run decisions follow measured timelines. |

### V-W5 C6 timing and AirLLM protocol (deferred device work)

Use each engine's same complete sampled generation boundary: synchronize the
participating device, start an outer monotonic clock, run full generation,
synchronize, then stop. Record initial configuration fingerprint and
`initialization_seconds` separately. For cold first token, use one process
clock from that initialization start through first sampled, deliverable token.
For ready TTFT, include request queue, staging, transfer and sampling. Service
logs stop at SSE queue insertion; use client-side timing separately if network
delivery matters. Current online Pinned mode switching is unsupported; run
full Pinned and staging in separate processes with independent initialization
records. No switch time can be inferred from those runs.

Run V01 with the same immutable checkpoint revision, raw input IDs, EOS and
sampling rule, slot/prefetch, batch size and GPU budget in both modes. Record
cold start, warmed request and steady batches separately. Then compare
Cascade and AirLLM with the same hardware, GPU count, precision, inputs and
actual added token counts using the C6 wrapper and
`tools/compare_generation_reports.py` (example in
[workstation closure](WORKSTATION_CLOSURE.md#c6-timing-contract)). Its ratio is
AirLLM complete generation seconds divided by Cascade seconds. The existing
`cascade benchmark` preset-token forward result is a microbenchmark, excluded
from that ratio. Record profiler/logging settings and file cache state for both.
Pass the measurement gate only when both full-generation records have matched
workload fields, equal positive actual token counts, device synchronization,
and complete timestamps. Numerical/capacity gates V-W1–V-W4 precede any
performance ranking. All V-W5 GPU, real-weight and long-run results remain
unverified in this CPU-only round.

### 2026-12-04 real data and model checkpoint

The next session starts from [the validation handoff](VALIDATION_HANDOFF_2026-12-04.md).
Local ShareGPT/LongBench 32-sample and HumanEval/MMLU-Pro 16-sample manifests,
single-card Llama/OLMoE raw reports, strict numerical failures and the
remaining gates are indexed there. GSM8K test data and an isolated HumanEval
execution runtime are absent locally. Continuous batching, PP=2/3/4/8,
70B and formal quality/performance runs remain blocked behind the recorded
single-card numerical gate; eight launched ranks alone do not satisfy PP=8.
