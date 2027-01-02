# SM89 Private Native batch acceptance
Research artifacts only. **Do not run these commands on shared/occupied GPUs.** All CUDA commands require one explicitly allocated card; staged plan-only uses CPU and the pinned model metadata. No registry/CLI default changes. For each row, use a fresh output directory. Use identical optional `--samples frozen_ids.json` for the HF and service arms. The reference is bound to the row, frozen shard SHA-256 manifest, model/prompt IDs, actual device UUID/SM, runtime numeric settings and HF per-step Flash operator counts.

| research-profile | model | actual Decode scheduler widths required |
|--|--|--|
| llama-short-b2 | llama | serial B1 and same burst B2 |
| llama-short-b4 | llama | serial B1 and own bursts B2, B4 |
| llama-b2-2k-serial | llama | serial B1 and same burst B2 (2048 and 2047 prompt lengths) |
| qwen3-short-b4 | qwen3 | serial B1 and own bursts B2, B4 |
| olmoe-short-b2-serial | olmoe | serial B1 and same burst B2 |

From a source checkout with pinned Torch 2.4.1+cu121, pinned Transformers and a models root containing official weights:

```sh
# Example only: Llama short B2. Repeat per matrix row above.
model=llama; row=llama-short-b2; root=/path/to/pinned/models
out=/path/to/new/results/$row
mkdir -p "$out"
args=(--model "$model" --research-target-sm sm89 --research-profile "$row" --models-root "$root")
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=-1 python -m tools.research_old_model_replay "${args[@]}" --plan-only --output "$out/plan"
# Only after the card and exact target are authorized and v1.6 work has finished:
CUDA_VISIBLE_DEVICES=0 python -m tools.research_old_model_replay "${args[@]}" --reference-only --reference-gpu --reference-attn sdpa --output "$out/hf"
CUDA_VISIBLE_DEVICES=0 python -m tools.research_old_model_replay "${args[@]}" --cuda-execute --reference "$out/hf/hf_reference.pt" --reference-attn sdpa --output "$out/cascade"
```

Acceptance uses actual localhost HTTP/SSE, per-step scheduler request IDs, phases and absolute positions, requested width in the **same HTTP burst**, actual physical Native leaf/op count, completed CUDA events/no fallback, before/after-shutdown cleanup and post-quiescence zero KV allocations. Each observed selected output row vs independent HF must meet frozen ATOL/RTOL=.05/.05, greedy IDs and native/stable ordered Top-10; serial vs each burst must match the same request's raw FP32 logit bytes. Receipt is only for these cases; not all prompt rows, free-choice widths, MoE expert-route identity, performance, production admission, or direct paged Flash KV. No full longest-sequence KV padding claim.
