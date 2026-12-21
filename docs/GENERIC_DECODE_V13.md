# Original Generic B1 qualification (research only)

Run from a **clean full Git checkout**. This is not a serving backend, installed-wheel entry, performance benchmark, or production admission rule. A wheel/CLI help check is not a model run. No default or CUDA kernel is changed. Use distinct output directories **outside the checkout**: captures refuse an existing directory and a dirty checkout cannot earn a sample pass. Keep the checkout and pinned weights immutable throughout the run.

## What is actually measured

- `generic`: actual model executor, frozen weights, B1/BF16/SM86/page=16, planned `reference_paged_exact` Prefill and original paged `generic_cuda` Decode. The planned Prefill is not a new Generic Prefill kernel. Every layer/step requires an observed physical provider, completed CUDA event and, for Decode, the original driver kernel launch and PTX/source identity. Explicit WorkItemMeta classifies even a one-token Prefill. No hidden Native rescue or silent fallback.
- `native`: optional **control only**, Gather SDPA Prefill + short Native Flash Decode (MHA on OLMoE). It has a different Prefill and is explicitly unavailable above 64 visible tokens. It does not give Generic any credit.
- `hf-cuda`: separate offline Hugging Face model execution, BF16/SDPA on the same card and runtime. A sample pass requires actual Flash SDPA operator counts for every layer and step. A package version without the target model, unsupported HF kernel, or mismatched runtime is not a passing reference. Do not substitute HF eager, Native, synthetic raw, or stock CPU outputs.
- `hf-cpu`: separate genuine CPU-only PyTorch build, independent HF SDPA for diagnostic reference only. CPU HF may differ from GPU HF even if its greedy prediction matches. `plan` reads the frozen checkpoint config/index and stats the shard set; it does not read payload bytes or run a forward.
- Candidate, repeat and reference log separate Prefill/Decode rows, starting at every prompt token. Teacher-forced steps consume specified IDs; natural greedy arms read their own previous output until the configured EOS or length (no sharing generated IDs). Capture saves raw full-vocabulary FP32 storage of originally returned BF16 values and per-layer post-attention residuals. At layer 0 it saves original raw Q/K/V projections and o_proj input. Generic and HF additionally expose actual post-RoPE Q + valid K/V rows in canonical head order at the real attention call. HF broadcast/expanded groups must be bitwise duplicates before they can be collapsed; the effective causal mask is checked against absolute visibility. OLMoE also records layer-2 router logits, selected IDs and weights (HF IDs/weights reconstructed from the independently returned router logits). A stage mismatch identifies the **first observed tap**, not necessarily the first machine instruction.
- On the same consumed prefix, compare checks all vocabulary values with `abs(candidate-hf) <= .05 + .05*abs(hf)`, both torch ordered Top-10 and stable-ID Top-10, greedy predictions, generated sequences, optional predeclared TV/logprob limits, and OLMoE expert sets and matched weights. Independent Generic B1 repeat must be bitwise equal, with matching environment, source and distinct run ID. Different generated prefixes are NOT compared as though they had the same inputs. Partial captures retain diagnostic rows but cannot earn a pass. Stage/activation capture copies to the host, so timings are explicitly invalid.
- `SAMPLE_PASS` means one trusted **real GPU** case in the stated runtime only. CPU-only, no repeat or unmatched GPU reference gives `DIAGNOSTIC_ONLY` (exit 2) if numeric gates match; a failed numerical gate gives `FAIL` (exit 2); malformed evidence raises and the run remains `INCOMPLETE`. Synthetic tests cannot qualify hardware. Validating a saved receipt detects structural contradictions, not malicious replacement of an entire capture; use trusted read-only artifacts.

## Reproduction order and commands

Use the model's actual path and a local interpreter with its known-compatible Transformers and Torch versions. First run this without a card:
```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${PY:?set the research interpreter}" "${CKPT:?pinned local checkpoint}" "${OUT:?fresh evidence root outside Git}"
MODEL=llama
"$PY" -m tools.qualify_generic_decode --arm plan --model "$MODEL" --checkpoint "$CKPT" --mode forced --output "$OUT/plan"
```

Historical Llama prompt IDs are [128000,9906], forced [11]; OLMoE [12092], forced [13]. Qwen3 must use an explicitly supplied **new** case, not fabricated historical IDs. A case is JSON, e.g. keys `prompt`, `forced`, `eos_ids` with token-ID lists. In greedy mode pin the actual checkpoint's EOS list, or let the tool read the checkpoint's generation config. Preserve the case SHA; held-out IDs are not tuning inputs.

**Only after the single GPU is actually assigned and free**, run separate processes serially. Use a single explicitly assigned physical device and a known SM86 Torch 2.4.1+cu121 environment for the GPU arms. Do not run while GPUs are reserved for someone else. For each frozen historical/new/held-out case, use a separate fresh OUT directory:
```bash
: "${ASSIGNED_GPU:?set the explicitly allocated SM86 physical index}" "${CASE:?path to the frozen case JSON}"
export CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU"
for MODE in forced greedy; do
  COMMON=(--model "$MODEL" --checkpoint "$CKPT" --mode "$MODE" --case "$CASE" --greedy-steps 3)
  for ARM in hf-cuda generic; do
    "$PY" -m tools.qualify_generic_decode --arm "$ARM" "${COMMON[@]}" --output "$OUT/$MODE-$ARM" || exit $?
  done
  "$PY" -m tools.qualify_generic_decode --arm generic "${COMMON[@]}" --output "$OUT/$MODE-repeat" || exit $?
  # Only for an independently supported short Native control. At >64 omit this arm AND --native-control below.
  "$PY" -m tools.qualify_generic_decode --arm native "${COMMON[@]}" --output "$OUT/$MODE-native" || exit $?
  "$PY" -m tools.qualify_generic_decode --arm compare --candidate "$OUT/$MODE-generic" \
    --reference "$OUT/$MODE-hf-cuda" --repeat "$OUT/$MODE-repeat" --native-control "$OUT/$MODE-native" \
    --output "$OUT/$MODE-comparison" || exit $?
done
```

Run one historical failure with the **unchanged** original Generic kernel first and retain failures. Then test predeclared page-boundary/length cases and frozen held-outs without tuning to their output. For a long run, reserve output space: full vocab and raw taps are intentionally expensive. No claim is made here for multi-request execution, >2112 total model inputs, long Native variant, other GPUs/runtime versions, or performance.
