# D2: full-row, phase-separated numerical qualification

This is a diagnostic launcher, not a provider or service default. It exercises the explicit single-card BF16 Dense native-varlen Decode + Gather Prefill research route. It does not qualify Generic, Qwen4, arbitrary models or hardware. No CUDA run was made when developing this change.

## Frozen input and sampling
Use one `cascade.d2.case.v1` JSON per scope. The primary panel has exactly eight owners, 16 immutable prompt IDs and 32 immutable forced continuation IDs each. The tool compares 128 Prefill and 256 teacher-forced Decode full-vocabulary rows **separately**. The raw row at position *p* predicts the token at *p+1*. Capacity reserves 49 tokens; maximum visible length is 48. Boundaries, widths, dynamic arrivals and interrupted owners are separate cases; a cancelled owner contributes its actually committed prefix only. No partial primary acceptance.

The teacher runner uses the actual server's model, KV and ContinuousBatchScheduler. After a completed step, it changes only the next input token in the private research scheduler; it never overwrites logits or emits the forced ID as the predicted ID. It selects all positions at the existing LM-head finish, then gives the original selected row back to the scheduler. Each work item executes the model exactly once. The teacher and HTTP free arms then run an independent fresh service using **ordinary unchanged finish**: work items, delivered tokens and every original LM-head selected row must match bitwise or the capture is rejected. This diagnostic projection can cost more and must not be used for timing. The free arm uses real loopback HTTP/SSE with greedy selection; the first different output index is reported and logits on different prefixes are never compared. Serial repeats are separate cold processes with no overlapping runtime; all use the same pinned checkout/config/parameters.

## Commands for a later exclusive card
Activate the target pinned environment and check the scheduler allocation. Set `CVD_ORDINAL` to the **allocated physical device**, `SM` to its measured target, and `OUT` outside the clean checkout. Inputs are local pinned HF weights, project checkpoint manifest, an already-built matching project wheel (its layer_streaming Python payload is compared to the checkout), and a matrix-generated case. HF verifies one concrete Flash SDPA call in each actual official decoder block. The independent HF reference needs enough memory to load the real BF16 checkpoint; an OOM is not an inference pass. Each arm creates a never-overwritten output directory. No CLI auto-download or fallback is supported.

```bash
export CUDA_VISIBLE_DEVICES="$CVD_ORDINAL" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
BASE=(--case "$CASE" --checkpoint "$CKPT" --sm "$SM" --manifest "$MANIFEST" --wheel "$WHEEL" --workspace-mib 128 --gpu-weight-mib 4096)
python -m tools.qualify_release_d2 plan "${BASE[@]}" --output "$OUT/plan"
python -m tools.qualify_release_d2 hf "${BASE[@]}" --output "$OUT/hf"
python -m tools.qualify_release_d2 teacher "${BASE[@]}" --output "$OUT/teacher"
python -m tools.qualify_release_d2 serial "${BASE[@]}" --output "$OUT/s1"
python -m tools.qualify_release_d2 serial "${BASE[@]}" --output "$OUT/s2"
python -m tools.qualify_release_d2 free "${BASE[@]}" --output "$OUT/free"
python -m tools.qualify_release_d2 grade --case "$CASE" --inputs "$OUT/teacher" "$OUT/hf" "$OUT/s1" "$OUT/s2" "$OUT/free" --output "$OUT/graded"
```

For the unified-entry release candidate, add `--entry-manifest "$ENTRY"` to BASE for **all** arms. The manifest must select native_varlen_research, bind this checkpoint and match this case's concrete budgets. Four Cascade producers must observe exactly the same entry identity on their actual running services; no fallback to the CPU reference is allowed. Omission is legacy/private-launcher-only evidence and must never qualify the unified release path.

The grade command runs offline on CPU in the identical clean source checkout, validates real card identity, wheel/checkpoint/tokenizer and rehashes observed runtime modules. Inspect report.json for strict and practical separately. Research pass on a bounded scope is not promotion to main. Original gate/command (tools.qualify_native_varlen) is retained unchanged. Failed numerics should not be presented as passed; path/ownership failures must be repaired before numerical conclusions. Artifacts are evidence under a trusted local producer, not a cryptographic attestation against an adversary with write access to all artifacts and the runner.

Metrics: argmax/top-five stable ties choose lower token ID; top-five overlap = average intersection size / 5. Mean KL(HF || Cascade) uses natural logarithms over complete softmax distributions. Cosine is uncentered on raw logits (zero norm is invalid). In each phase practical thresholds are .99/.98/.001/.995. Strict also requires elementwise |x-y| <= .05 + .05|y| and exact ordered top-10 under PyTorch native and stable token-ID order. Raw logits are losslessly expanded to float32. Host RSS, duration or instrumented copy counts are not production GPU throughput.


## Pre-card controls (not Native GPU acceptance)
The CPU unit suite (tests.test_release_d2) uses a small, seeded BF16 Llama and independent official Transformers on CPU, the real shared scheduler, and a CPU tiered paged attention implementation. It verifies full vocabulary capture for all 384 positions and separate strict/practical decisions. Under Torch 2.4.1 the frozen tiny panel achieved 128/128 and 256/256 top-1, full top-five overlap and zero tolerance outliers. In **each** phase the native-order Top-10 failed on three rows and stable-order Top-10 on two. This is STRICT_FAIL for this CPU fixture, not a finding about the GPU Native implementation. The report records failing owner, position and strict gates rather than inferring a kernel cause. The real loopback test uses two fresh actual services, HTTP SSE delivery/credits, late admission and active cancellation. It runs outside the no-network suite.

    CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" CASCADE_TINY_D2_WITNESS=/outside/repo/tiny.json python tools/run_cpu_file.py test_release_d2 --out /outside/repo/guarded
    CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 python -m unittest tests.test_release_d2_http -v

Keep the old strict qualification run and exit code separately; the new full-panel report cannot overwrite it. Run the old CLI on its own compatible singleton-Prefill/burst scenario; an incompatible scenario or missing old artifact is not a strict pass. No hardware throughput, production publication, or other scope is implied.

Offline grading requires the same checkpoint inventory (--manifest when non-default). It verifies the actual case bytes and frozen config to determine exact layer count and vocabulary width, including both ordinary controls and HF. Pass --entry-manifest to grade to require that exact manifest; a private-launcher report does not qualify the unified entry. Old receipts without frozen geometry must be recollected.
