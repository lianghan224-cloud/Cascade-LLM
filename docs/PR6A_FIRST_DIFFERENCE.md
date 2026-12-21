# PR6A: attention failure replay (CPU, off the service path)

**Scope.** This is not a new Attention backend. No production selection, provider,
numerical tolerance or default changes. Replaying old GPU-produced bytes on CPU
does not qualify a GPU. No GPU was queried or initialized. Do not infer a physical
page read, generic-kernel internal rounding, or that the new candidate produced
these archived tensors.

## Equipment and identities

The SHA manifest identifies eight small original files from the private dated
validation-2026-12-04 archive, each verified against its pre-existing archive
inventory. No raw captures are distributed. Capture tensors are from a historical
Torch 2.4.1 / CUDA 12.1 environment; this replay used CPU, NumPy and PyTorch. See
the JSON outputs for exact versions, tensor counts and ordered comparisons.
Current weight file SHA identities are not retroactive cryptographic proof of
which checkpoint bytes a historical process loaded. See the separate checksum
receipt; the historical Llama downloader recorded a moving master revision.

## First differences

* **Llama 3.1 8B,** [128000,9906] + forced [11]. Original producer feeds the
  same post-RoPE Q/K/V to three attention calls. It does not capture two
  independently loaded full-model projection stacks. For both phases, CPU
  reconstructed RoPE equals its capture and concatenated K/V equals captured
  logical readback. Decode: 4096/4096 Generic elements match independent FP64
  rounded once to BF16; 958/4096 of those differ from HF. Prefill has TWO
  differences from rounded FP64 even for the captured Cascade path (8192
  elements); do not generalize the exact decode result to Prefill. Original
  full-model isolation report: decode 212/128256 outside .05/.05, max .125,
  first failed vocab index 277; greedy and ordered Top10 preserved for this
  row. This is a report-only HF gate, not replayed original raw logits. The
  separate intervention tensor is not the original candidate. The captured
  shared-input attention output is divergent; unavailable internal score/prob
  tensors leave the exact first internal kernel instruction UNKNOWN.
* **OLMoE 1B/7B,** [12092] + forced [13]. Independent original HF and candidate
  raw Q/K/V, normalized Q/K, clipped Q/K/V, rotation, append, readback, mask
  visibility and SDPA inputs agree. Table, slot and page-valid metadata agree,
  whole physical pools/tails not saved. Actual Prefill selected reference_paged_exact;
  Decode selected generic_cuda. The original producer did not persist the final
  generic context: its SHA-pinned report witnesses exact agreement with the
  saved same-input FP32 proxy. Independent FP64 rounded once equals that proxy
  2048/2048 but differs from saved HF/Flash in 296/2048 on decode. This is the
  first observed attention output mismatch, not proof of Flash's internal
  rounding order. Original raw full logits (F32 candidate, BF16 HF, both
  losslessly compared in F32): Decode 415/50304 outside gate, max .21875, first
  failed token 6, ordered Top10 failed, greedy unchanged. Prefill 34 unequal,
  0 outside gate, native and stable Top10 both matched on the frozen raw bytes.
  Source report's historical tied ranking must be distinguished from CPU
  recomputation, not silently overwritten. Historical layer-2 route-set mismatch
  resolves on HF layer-0 output reinjection in the final patch report.
* **Qwen3-8B: BLOCKED_FIXTURE** for the ORIGINAL run. Present: real checkpoint
  metadata and source initialization regression. Separate deterministic CPU
  sensitivity witness: index 18, 0x3ca8398b -> 0x3ca8398a, changed BF16
  coefficients at positions 459,850,918,1451,1652,1836,1911. With synthetic
  seed 202 Q/K, 8 Q and 4 K entries changed. This shows upstream sensitivity,
  not an HF numerical qualification or the original model's error count. Need
  frozen original and reference inv_freq/cos/sin, pre/post RoPE Q/K, V, token
  trajectory, absolute positions, selected providers, full logits and checkpoint
  identities. No analogy with Llama/OLMoE establishes Qwen's root cause.

## Evidence and next gate

CPU reference accepts explicit contiguous causal MHA/GQA metadata only. Tests use
nonzero independent heads, permuted physical pages, poisoned unused slots, and
separate prefix/decode. Such synthetic pages are not the original physical pool.
The FP32/FP64 NumPy implementation uses max-subtracted softmax and no production
SDPA implementation. Rounded formula agreement is not strict HF compatibility.

    python -m tools.replay_pr6a_fixtures_cpu --archive /path/to/validation-2026-12-04
    python -m tools.pr6a_qwen_rope_witness_cpu --config /path/to/Qwen3-8B/config.json --config-sha256 f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30
    python -m unittest tests.test_pr6a_attention_reference

The first command intentionally exits 2 for missing fixtures; malformed captures
or SHA mismatch are failures, not skipped tests. Frozen full-logit rule is
abs(candidate-HF)<=.05+.05*abs(HF), greedy and ordered Top10; both CPU native
topk and stable token-ID tie order are shown. Distinguish that convention from
the historical GPU topk implementation when values are tied.

On a later *authorized* card, preserve immutable source, wheel, checkpoint
hashes, exact runtime and frozen prompts. Capture separate actual HF, Native,
Generic snapshots with post-RoPE Q/K/V, scale, logical/physical tables, valid
tails, absolute positions, provider and hardware receipts; evaluate each on those
same inputs against CPU FP32/64. Compare teacher-forced and natural-greedy full
logits separately. Do not infer fused Native from a legacy gather reference or
old Flash leaf, and do not modify a kernel before localizing a correctable
defect. Generic strict HF numerical gate remains **NOT PASSED**.

## Observed order and precision

The frozen Llama full-model report shows the earliest *observed* out-of-gate
operation at layer 31 MLP down-projection INPUT (Prefill 1 and Decode 5
elements). The same-input down projection itself reproduced exactly. The full
Prefill logits in this report have 313 out-of-gate elements (first at [0,1,135]);
Decode has 212. This is not proof of a down-projection kernel defect.
OLMoE Decode's first discrete failure is layer 2: HF selected 60, Cascade
selected 37 for the last expert; the first covered subsequent floating
activation with large violations is the capture named layer_3/input (89
elements), followed by 3 layer_3/router_logits violations. Distinguish this
from the much earlier nonzero layer-0 attention delta. Original raw router,
post-routing and combine witnesses retained in the archive are indexed by name,
shape and digest in PR6A_OLMOE_SUPPLEMENT.json, never overwritten.
Historical report and CPU ranking discrepancies are not attributed to ties
without a same-run sort/order witness.

### Later card qualification (not executed)

For each model use fresh output directories and identical --reference-attn:

    for model in llama qwen3 olmoe; do
      "$PY" -m tools.research_old_model_replay --model "$model" --models-root "$MODELS" --reference-only --reference-gpu --reference-attn sdpa --output "$OUT/$model-hf" || break
      "$PY" -m tools.research_old_model_replay --model "$model" --models-root "$MODELS" --cuda-execute --reference-attn sdpa --reference "$OUT/$model-hf/hf_reference.pt" --output "$OUT/$model-native" || break
    done

The G1 inputs above are new Native qualification trajectories, NOT the historical
Generic failures. The old Llama layer-only producer takes the original IDs:

    "$PY" -m tools.replay_llama_layer0_attention --checkpoint "$MODELS/Llama-3.1-8B-Instruct" --input-ids 128000,9906 --decode-id 11 --attention-backend generic_cuda --prefill-backend reference_paged_exact --output "$OUT/llama-generic.json" --tensors "$OUT/llama-generic.safetensors"

