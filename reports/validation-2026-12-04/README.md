# Numerical replay evidence (2026-12-04)

The checkpoint shards are not included. `weight-sha256.txt` fixes the local
weights used for these reports. All comparisons retain the original inputs and
thresholds described in `docs/NUMERICAL_DIAGNOSIS_2026-12-04.md`.

## Strict production results

- `llama8b-reference-repeat.json`: original Llama production path, 8/198
  failed comparisons, `atol=rtol=0.05`.
- `olmoe-run-after-ordered-final.json` and
  `olmoe-step-after-ordered-final.json`: public OLMoE two-token run and its
  original Top-k `atol=0.05` comparison. Still **FAIL**.
- `olmoe-two-step-after-ordered-final.json`: independent HF versus streamed
  16-layer and full-vocabulary comparison, both original steps. Still **FAIL**.

## Operator and attribution diagnostics

- `olmoe-layer0-capture.safetensors` and
  `olmoe-layer0-replay-after.json`: cloned assignment metadata, expert outputs,
  weights and aggregate, plus original/HF-ordered/FP32 replays. Replay without
  checkpoint loading:

  ```bash
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/replay_olmoe_combine.py \
    --capture reports/validation-2026-12-04/olmoe-layer0-capture.safetensors \
    --output /tmp/olmoe-layer0-replayed.json
  ```

- `llama-layer0-attention-capture.safetensors` and
  `llama-layer0-attention-replay.json`: first-layer RoPE/KV/attention tensors
  and same-input comparisons. `tools/replay_llama_layer0_attention.py` rebuilds
  this fixture from the local checkpoint and fixed token IDs.
- `llama8b-reference-page-local.json`: optional bounded page-local SDPA
  provider; the full model still fails. This provider is not the production
  default.
- `llama8b-reference-layer0-reinject.json` and
  `llama8b-reference-all-attention-reinject-v2.json`: attribution only. The
  all-layer reinjection passes 282/282 diagnostic comparisons, **not** the
  production gate.
- `llama8b-head-prefill.json` and `llama8b-head-decode_0.json`: same-final-norm
  resident/streamed LM Head and vocabulary boundary comparisons.

Large intermediate logits, duplicate runs, stdout, profiler output, CPU test
logs and formal performance measurements are not part of this evidence set.
