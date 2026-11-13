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
| V04 | `.venv/bin/python -m unittest discover -s tests -p 'test_pipeline*.py'` and DP/microbatch CPU fixtures | Use 2/3/4/8 GPUs, including 80 layers split 27/27/26 at 3 ranks. Compare PP and DP×PP outputs to a feasible reference, B=1/2/4/8 with microbatch=1/2/4, cancellation and rank failure. Record per-rank weight, KV, communication and peak memory. Public multi-GPU launcher and real transport are pending. |
| V05 | `.venv/bin/python -m unittest discover -s tests -p 'test_expert_parallel.py'` and TP/combined CPU fixtures | EP=2/4/8, PP×EP, TP=2/4 and PP×TP on real devices. Include empty/hot ranks and failure cleanup. Pass when rank loads, stable token order and final output match the reference; record communication time. Device collective launcher is pending. |
| V06 | `.venv/bin/python -m unittest discover -s tests -p 'test_service_sse.py'` | Use the real batch service and fixed-seed load at recorded concurrency/context limits; disconnect clients mid-request. Pass when success rate, P95 latency, queue depth, memory and release counts stay within a declared budget over the declared soak duration. Real model service startup and load harness are pending. |
| V07 | `.venv/bin/python -m unittest discover -s tests -p 'test_cross_node.py'` and advanced metadata preflight | On 2 nodes × 4 GPUs first, then 16/32 ranks, verify network links, operator availability, state ownership, weight layout and per-rank capacity before generation. DeepSeek V2-Lite/V3 and Qwen3.5 currently fail the capability gate before weight allocation; implementation and numerical qualification are pending. BW1000 and NVMe need separate backend checks. Pass only after cross-node numerical, recovery, capacity and stability records exist. |

Use an installed Wheel environment's Python when validating the installed package. Do not infer support from CPU fixtures or metadata acceptance.
