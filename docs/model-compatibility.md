# Model compatibility

A checkpoint identifies a registered family through an exact `model_type` and matching
`architectures`. With no model type, all architecture names must uniquely identify
one family. Unknown, mixed, and conflicting identities fail during discovery.
No checkpoint code is imported to register an implementation.

## Entry routes

The table lists assemblies available to a family. Each entry still checks its own
device, precision, shape, topology and resource limits. A route alone grants no
numerical, performance or production qualification.

| Family | Direct run | Direct serve | Direct benchmark | Direct chat | Manifest run, serve and benchmark |
| --- | --- | --- | --- | --- | --- |
| Llama Dense | CPU reference or CUDA | CPU or CUDA dense ranks | CUDA | Llama-specific CUDA | CPU reference or CUDA research |
| Qwen3 Dense | CPU reference or CUDA | Single CUDA profile or explicit phased provider | CUDA | Unavailable | CPU reference or CUDA research |
| Registered equivalent Dense implementation | Unavailable | Explicit phased provider with separate model qualification only | Unavailable | Unavailable | CPU reference or CUDA research after semantic checks |
| OLMoE | CPU reference or CUDA | Dedicated CUDA expert service | Unavailable | Unavailable | Unavailable |
| Other built-in research or metadata families | Unavailable | Structural inspection where declared | Unavailable | Unavailable | Unavailable |

Private research commands have separate admission rules. Direct service recipes
retain their exact model and executor checks, including old fixed-width profiles.
External registration alone grants no legacy recipe. In-process registration must
also be present in each process reading an external checkpoint. For standalone
CLI processes, install a [class factory entry point](PLUGIN_DEVELOPMENT.md#modeladapterplugin)
in their environment. An ordinary factory method allows discovery and inspection.
Dense execution additionally requires the registered implementation contract.

Read the live route table from `inspect_checkpoint(path)["entry_routes"]` or call
`layer_streaming.entry_binding.entry_capabilities(model)`. The `cpu` and `cuda`
keys denote direct execution without an explicit phased provider. A null route
or missing manifest key means the assembly is unavailable. The `manifest_cpu`
and `manifest_cuda` keys identify the shared phased service behind
`--execution-manifest`. All three manifest commands use the same checkpoint
binding, operator roles, executor and scheduler. Manifest benchmarking reports
the submitted workload. A CPU reference run cannot establish a CUDA result.

## Reusing a Dense implementation

The adapter class supplies the implementation contract. A registration must
also state its per-layer semantics and whether it permits independent attention
width. For an equivalent Qwen3 Dense model with standard HF weight names,
register in the trusted application before loading the checkpoint.

```python
from layer_streaming.adapter import register_model_adapter
from layer_streaming.model_contracts import StandardAttentionLayer
from layer_streaming.qwen3 import Qwen3ModelAdapter

register_model_adapter(
    "my_dense", Qwen3ModelAdapter,
    architectures=("MyDenseForCausalLM",),
    layer_semantics=StandardAttentionLayer("dense", "per_head"),
    independent_attention_width=True,
)
```

For equivalent Llama Dense models, use `LlamaModelAdapter`, QK normalization
`"none"`, and the default dependent attention width. Both the original and the
alias use RMS epsilon 1e-6, untied embeddings and one KV head per query head
when those fields are omitted. An explicit null Llama KV head count is
rejected before loading to preserve the adapter's integer contract.
A missing or null Llama head dimension uses
hidden size divided by query heads. Renamed or reordered
weights require a physical specification and corresponding
`dense_weight_bindings`. The mapped plan is rebuilt from the checkpoint and
registered adapter before loading. Every projection and normalizer must match
its role, logical dimensions, layer and storage declaration. See
`tests/test_maturity_models.py` for a working remapping and rejection cases.

The shared Dense research route requires untied BF16 weights, dense SiLU FFNs,
full MHA or GQA, rotary positions, residual addition and paged KV state.
Only Qwen3 Dense uses per-head Q/K RMSNorm. Each registered implementation
rechecks the geometry and layer contract. A different state layout, attention
operator, or FFN needs its own implementation and evidence.

## Qwen3 Dense metadata

The reference is Transformers 4.51.3. Omitted `head_dim` defaults to 128.
An explicit positive even width is used unchanged. Explicit null has no
supported runtime width and fails geometry validation. Omitted
`num_key_value_heads` defaults to 32, while explicit null follows
`num_attention_heads`. Query heads must be divisible by KV heads. These
defaults do not change the private Qwen3 MoE reader or Llama geometry.

With `use_sliding_window=false` or the switch omitted, the Transformers 4.51.3
SDPA mask still uses the model's `sliding_window`. Omission means 4096, explicit
null means the complete causal prefix, and a positive W allows keys at absolute
positions `q - W < k <= q` for query position q. Both dense CPU reference
providers enforce these bounds for whole prompts, suffixes and decode. This
limits visibility without evicting cached pages. Native dynamic plans must fit
within W. The separate `use_sliding_window=true` profile, malformed values
and sliding layer types are rejected before loading weight payloads.
The legacy fixed-width Qwen3 recipe still requires its original null window.
Non-default rotary scaling, projection biases, partial rotary encoding and
unsupported research settings such as disabled caching remain outside the
shared research path.

## Offline checks

Run the standard CPU regressions with locally generated safetensors.

```sh
python -B -m unittest tests.test_dense_config_runtime tests.test_maturity_models tests.test_qwen3_adapter tests.test_phase2_adapter_config_contract tests.test_manifest_model_mapping
```

Run the independent Qwen3 equation and greedy-token controls in the separate
Transformers 4.51.3 CPU environment.

```sh
python -B -m unittest tests.test_maturity_models_hf
```

Both suites use local fixtures. Their results apply only to their specific
weights, shapes, prompts and execution settings.
