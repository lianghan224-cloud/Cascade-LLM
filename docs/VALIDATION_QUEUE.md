# Deferred device validation (V01–V07)

Run against one recorded Git SHA. Record checkpoint repository and immutable revision, local path, input token IDs, Python and driver versions, device topology, effective policy, command, exit code, and result path. CPU fixtures listed below are simulation evidence only. A device case passes only after its stated measurements and numerical checks are recorded; keep missing hardware or weights as `not_run`.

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
| V02 | `.venv/bin/python -m unittest discover -s tests -p 'test_moe*.py'` plus `test_mixtral_adapter.py` and `test_qwen3_moe_adapter.py` | On OLMoE, Mixtral and Qwen3-MoE revisions, compare all-resident and on-demand expert execution with zero/LRU caches, hot/cold routing and cancellation. Pass when router IDs, combined outputs and post-cancel cache accounting match reference; report H2D bytes per output token, TTFT, P95 TPOT and throughput. No public MoE device command is wired yet; add it before scheduling this run. |
| V03 | `.venv/bin/python -m unittest discover -s tests -p 'test_qwen3*.py'` and quantization fixture tests | Pin Qwen3 Dense and AWQ/GPTQ revisions. Run metadata preflight first, then `.venv/bin/cascade run` and `.venv/bin/cascade benchmark` with matching codec/backend flags from `--help`. Pass when original layout and scale metadata are accepted, output meets recorded tolerance, and selected fallback/backend is explicit. |
| V04 | `.venv/bin/python -m unittest discover -s tests -p 'test_pipeline*.py'` and DP/microbatch CPU fixtures; `tools/qualify_llama_pp2_nccl.py --plan-only` and `cascade serve --plan-only` check local PP=2 ownership | First use the short single/PP=2 NCCL command below with one revision-pinned BF16 Llama checkpoint. Require both process exits 0, per-step greedy IDs equal, maximum absolute logit error at most 0.03, rank-local weight ownership complete/disjoint, KV pages released and peak memory within budget. Then qualify the CUDA/NCCL `cascade serve` path with the same checkpoint and IDs. The PP=2 service wiring is unqualified; 3/4/8 GPUs, DP×PP and wider transport remain pending. |
| V05 | `.venv/bin/python -m unittest discover -s tests -p 'test_expert_parallel.py'` and TP/combined CPU fixtures | EP=2/4/8, PP×EP, TP=2/4 and PP×TP on real devices. Include empty/hot ranks and failure cleanup. Pass when rank loads, stable token order and final output match the reference; record communication time. Device collective launcher is pending. |
| V06 | `.venv/bin/python -m unittest discover -s tests -p 'test_service_sse.py'`; CPU single/Gloo service short generation, cancellation and worker-exit fixtures | Use the real batch service and fixed-seed load at recorded concurrency/context limits; disconnect clients mid-request. Pass when success rate, P95 latency, queue depth, memory and release counts stay within a declared budget over the declared soak duration. CUDA/NCCL real-model startup and load harness remain pending V04. |
| V07 | `.venv/bin/python -m unittest discover -s tests -p 'test_cross_node.py'`; `.venv/bin/python tools/preflight_deepseek_v2_lite.py --checkpoint "$CHECKPOINT" --output "$RESULTS/v2-lite-metadata.json"` for DeepSeek V2-Lite; `.venv/bin/python tools/preflight_deepseek_fp8.py --checkpoint "$CHECKPOINT" --output "$RESULTS/fp8-metadata.json"` and `.venv/bin/python tools/preflight_deepseek_v3_text.py --checkpoint "$CHECKPOINT" --output "$RESULTS/v3-text-metadata.json"` for DeepSeek V3; `.venv/bin/python tools/preflight_qwen35_text.py --checkpoint "$CHECKPOINT" --output "$RESULTS/qwen35-text-metadata.json"` for Qwen3.5 dense or MoE text | On 2 nodes × 4 GPUs first, then 16/32 ranks, verify network links, operator availability, state ownership, weight layout and per-rank capacity before generation. DeepSeek V2-Lite/V3 and Qwen3.5 currently fail the capability gate before weight allocation; implementation and numerical qualification are pending. BW1000 and NVMe need separate backend checks. Pass only after cross-node numerical, recovery, capacity and stability records exist. |

Use an installed Wheel environment's Python when validating the installed package. Do not infer support from CPU fixtures or metadata acceptance.

For the M2.2 two-rank CPU service smoke, create a tiny local BF16 checkpoint with `tools/create_tiny_llama_checkpoint.py`, then run `.venv/bin/torchrun --standalone --nproc_per_node=2 tools/serve_gloo_pp_cpu.py --checkpoint "$CHECKPOINT" --port 8000`. POST `{"request_id":1,"prompt_tokens":[1,4],"sampling":{"top_k":3,"max_new_tokens":2}}` to `/v1/generate`; require HTTP 200, two `token` events and one `done` event. Send SIGINT to rank 0; both ranks should exit 0. This command is CPU Gloo only and does not qualify the V04/V06 device cases.

`cascade serve` supports `--mode single --device cpu` in one process and
`--mode pp2 --device cpu` under two-process `torchrun`. Both accept `--plan-only`
without allocating a KV runtime or process group. The report gives effective
queue limits, rank-local weight bytes, KV capacity and the 128 MiB CPU fixture
limit. PP=2 requires both ranks on one node. The service explicitly rejects non-Llama, tied or non-BF16 weights,
DP/EP/TP other than 1, PP other than 1 or 2, and unsupported device/options.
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

V02 runs the same MoE request trace with cache hits, cold expert misses and queued misses. For each route record cache state, expert IDs, pageable→pinned bytes/time, expert H2D bytes/time, queue wait, compute, output, cancellation and cleanup. Compare per-token timelines and report whether CPU copy, H2D or compute lies on the critical path. A public real-model MoE runner remains pending.

V06 repeats load/unload cycles and observes concurrent instances at a declared count and memory budget. Record process RSS, pinned bytes, GPU allocated/reserved/peak bytes, queue depth and post-close residuals per cycle. Use a fixed checkpoint and input. Pass when output remains correct and resources return to the declared baseline tolerance after every close. Real-model service startup and the multi-instance harness remain pending.

Only after those timelines identify a bottleneck should the next change target asynchronous LM Head staging, NUMA placement or a different buffer count; rerun the same cases after any change.
