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
