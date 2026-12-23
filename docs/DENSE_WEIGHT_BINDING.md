# Dense checkpoint names are not instructions

For standard rotary MHA/GQA, optionally per-head Q/K norm, RMSNorm and a separate
gated MLP, implement the registered adapter's `dense_weight_bindings(config,
policy, geometry, physical_specs, layers)`. Return one WeightBinding per declared
WeightSpec, with the actual source key, canonical target, explicit layer, role,
logical shape, storage dtype, identity axis order, alias and quantization.
For example a physical key `obj_007` can target `self_attn.q_proj.weight` in layer
3, role `attention_q`. The executor's existing v1 logical names stay unchanged.
The convention helper declares exact historical HF keys. It does not parse
arbitrary physical paths or decide a model's task, numerical qualification or
attention provider. Declaration alone is not consent for public serving.

The shared planner validates coverage, semantic geometry, physical shapes and
roles, quant companions and explicit tied-head ownership. Legacy plans serialize
byte-for-byte as v1. Custom binding declarations serialize as v2 even when a
particular config retains identity names. An untrusted snapshot cannot remove
the mapping and downgrade to v1: the loader checks the actual checkpoint adapter.
For v2 the loader reconstructs
the full plan against the checkpoint's actual config and registered adapter
before payload access. An edited same-shape gate/up map is rejected. A trusted
adapter could still declare an incorrect upstream tensor with the same shape:
independent numeric acceptance and pinned checkpoint identity remain essential.

This is not an implementation of fused QKV, sliced expert weights, reordered
axes, novel FFNs, Hybrid/MLA or remapped GPTQ/AWQ packing. A different operator
family needs a separate lowering; no silent conversion or fallback. The
regression reads a real tiny renamed safetensors checkpoint, exercises Prefill
and Decode, and runs a 2-to-3-request continuous scheduler transition on CPU.

### Comparing a repacked checkpoint
The manifest result reports `logical_weight_layout_sha256` for the typed
weight plan (roles, tensor geometry, dtype, aliases, units and placement).
It deliberately excludes physical filenames, model labels, the source-name map
and its serialization policy. It is **not** an admission key or proof that two
models implement the same math. Keep the full plan/content fingerprints.
The registered-model regression also checks the loaded executor, phase
providers, real CPU token results and the independent tiny HF checkpoint after
renaming, relocating and redistributing weights across two reversed shards.
Fused projections, axis permutations and expert slices require an explicit
supported mapping; the standard separate-projection Dense path rejects them.

### Running a single manifest through the public entries
`cascade run`, `cascade benchmark` and `cascade serve` accept the same
`--execution-manifest`. On a manifest server, POST `/v1/generate` defaults to
SSE; send `Accept: application/json` for a collected response from the same
submitted request. The listener's port is a transport option, not an execution
budget. Compare `/healthz` identity and observed execution after the request,
not just launch flags. `tools/benchmark.py` is the legacy offline single-request
tool, not a continuous-batching baseline. CPU reference is not GPU qualification.

Model registration does not authorize all tasks: standard Dense uses the common
execution assembly; specialty single-dense and expert service factories live on
trusted family declarations. No factory module or symbol is accepted from
checkpoint JSON. The old validated paths and their constraints are unchanged.
