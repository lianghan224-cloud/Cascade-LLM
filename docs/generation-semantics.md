# Generation defaults and stopping

The execution manifest routes `cascade run`, `cascade benchmark` and the
loopback HTTP service through the same request parser. These rules apply
to that service and its in-process batch API. The standalone Dense
`--stop-on-eos` option retains its existing opt-in behavior.

## Which tokens end a request?

The first applicable source wins. An explicit list replaces the lower
priority defaults, including when the list is empty.

| Priority | Source | Value |
| --- | --- | --- |
| 1 | Request `eos_token_ids` | JSON array of integer IDs. Pass `[]` for length-only generation. |
| 2 | Local `generation_config.json` | The explicit `eos_token_id` key. |
| 3 | Local `config.json` | The explicit `eos_token_id` key. |
| 4 | Tokenizer and registered family | The tokenizer's EOS and any declared family turn markers that the tokenizer marks special. |

A checkpoint EOS may be one integer or an array. An explicit `null` or
`[]` in either checkpoint file disables EOS stopping at that priority.
A missing key falls through. This distinction uses the original JSON
before a config class can fill in a default. Zero is a valid ID.
Repeated IDs are harmless. Invalid JSON, duplicate keys, booleans,
strings, floats and out-of-vocabulary EOS IDs in the selected source
are rejected. JSON requests do not accept `null` for `eos_token_ids`.

Family markers come from `Family.additional_eos_tokens`. They require
both a declared special-token string and a special ID distinct from
the unknown-token ID. An ordinary vocabulary entry spelled
`<|eot_id|>` cannot end a request on spelling alone. With no EOS
source, generation continues to the requested length unless cancelled
or interrupted by an error.

The legacy two-argument Python helper
`collect_stop_token_ids(config, tokenizer)` cannot inspect raw files.
It combines the caller-provided EOS IDs with tokenizer defaults and
verified family markers. Checkpoint-backed services supply
`checkpoint=` so the full precedence rules apply.

## Sampling and results

By default generation is greedy, with a budget of 64 new tokens.
When `top_k` is omitted the service uses the smaller of the usual 10
candidates, the executor's candidate capacity and the vocabulary size.
Execution manifests configure one candidate, so both of these requests
use `top_k=1`.

```json
[
  {"prompt_tokens": [1, 3, 6]},
  {"prompt_tokens": [1, 3, 6], "sampling": {"max_new_tokens": 3}}
]
```

Use this array as the CLI request file. Send one object per
`POST /v1/generate`. An explicit `top_k` outside the supported range
is rejected before admission. The service also checks context and KV
capacity against the requested token budget. A minimum generation
length that requires masking every available candidate is rejected.
A Python `SamplingConfig(max_new_tokens=3)` keeps track of the omitted
`top_k` until submission. Its unbound value reads as 10. Use
`sampling.as_dict()` to serialize the request with omissions intact.
Assigning `sampling.top_k = 10` explicitly requests ten candidates.
`SamplingConfig.for_executor(executor, max_new_tokens=3)` resolves the
value immediately for a known executor. Direct `run` and `serve`
commands also bound the omitted default by the checkpoint vocabulary.

The standalone Python `GenerationSession` uses the same candidate
limit whenever `top_k` is omitted. A supplied configuration and stop
IDs are validated on construction. Changes to its mutable `top_k` are
checked before prefill and sampling. Batch requests retain their
executor and sampling limits through delivery. Replacing the executor
requires constructing a new scheduler. Python chunk reasons
remain `eos_token`, `stop_token`, `stop_string` and `length`.

The EOS token counts once and remains in the token IDs even if the
decoded text omits special tokens. A successful SSE response emits
one `token` event per output ID and a final `done` event with
`status="finished"`, `finish_reason="eos"` or `"length"`, and
`output_tokens`. EOS wins if both conditions hold on the same token.
Manifest CLI results and HTTP responses requested with
`Accept: application/json` carry the same finish reason.
Explicit cancellation has status `cancelled`. A disconnected client
may not receive a terminal event.

## Offline regression

```sh
CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -B -m unittest -v tests.test_maturity_generation

# Requires loopback sockets
CUDA_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=void HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -B -m unittest -v tests.test_maturity_generation_http
```

The tests use local randomly initialized BF16 weights, an independent
Hugging Face greedy run and a loopback server. They provide CPU
behavioral evidence only.
