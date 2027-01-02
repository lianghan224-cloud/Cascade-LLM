"""Built-in registrations. Each architecture explicitly declares what it implements."""
from functools import partial
from .model_contracts import Family, HeadGeometry, LayerSpec, StandardAttentionLayer, value
from .model_contracts import LLAMA_DENSE, QWEN3_DENSE, TIERED_DENSE_RAGGED_RESEARCH
from .advanced_preflight import deepseek_requirements, qwen35_requirements, qwen4_requirements


def qwen4_layer(config, index, declared):
    if declared == "linear_attention":
        heads = HeadGeometry(key_value_heads=value(config, "linear_num_key_heads"),
                             head_dim=value(config, "linear_key_head_dim"),
                             value_heads=value(config, "linear_num_value_heads"),
                             value_dim=value(config, "linear_value_head_dim"))
        attention, rope, states = "gated_deltanet", "none", ("delta_recurrent", "conv_history")
    elif declared in ("full_attention", "indexed_attention"):
        heads = HeadGeometry(value(config, "num_attention_heads"), value(config, "num_key_value_heads"),
                             value(config, "head_dim"), index_heads=value(config, "indexer_n_heads"),
                             index_kv_heads=value(config, "indexer_kv_heads"), index_dim=value(config, "indexer_head_dim"))
        attention, rope, states = "indexed_qsa", "partial_rotary", ("paged_kv", "sparse_index", "tail")
    else:
        raise ValueError("unknown Qwen4 layer type at {}".format(index))
    if index + 1 in value(config, "ple_layer_ids", ()):
        states += ("ngram_history", "ple_conv")
    return LayerSpec(index, attention, "routed_and_shared_moe", "operator_specific", rope,
                     "hyper_connections", states, heads)


def qwen4_wrapper(config):
    from .model_registry import resolve_model
    text = value(config, "text_config")
    if value(text, "model_type") != "qwen4_moe_text":
        raise ValueError("Qwen4 wrapper requires qwen4_moe_text text_config")
    # Validate any declared nested architecture just as strictly as the outer family.
    resolve_model(text)


def qwen35_owner_layout(config):
    """Caller has already checked the registered family and its layer semantics."""
    text = value(config, "text_config") or config
    kinds = {"linear_attention": "recurrent", "full_attention": "kv"}
    return tuple(kinds[kind] for kind in value(text, "layer_types"))


def family(name, architectures, adapter=None, kind="unsupported", **decl):
    return Family(name, tuple(architectures.split()), adapter, kind, **decl)


Q4 = dict(route="hybrid_cpu_reference", execution_style="research",
          layer_semantics=qwen4_layer, requirements=qwen4_requirements,
          rejection="Qwen4 fused/streaming runtime is not qualified for {}; explicit research only, no production profile")


BUILTIN_FAMILIES = (
    family("llama", "LlamaForCausalLM", ".adapter:LlamaModelAdapter", "dense_llama",
           dense_math=LLAMA_DENSE, additional_eos_tokens=("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"),
           layer_semantics=StandardAttentionLayer("dense", "none"), public_entries=("run","serve","benchmark","chat","reference_compare"),
           config_loader="auto", execution_style="dense", route="llama", metadata_only_serve=False,
           serve_assembly="dense_rank", phased_route="phased", allow_aligned=True,
           dense_research_providers=(TIERED_DENSE_RAGGED_RESEARCH,),
           executor_factory=LLAMA_DENSE.executor),
    family("qwen3", "Qwen3ForCausalLM", ".qwen3:Qwen3ModelAdapter", "dense_qwen3",
           dense_math=QWEN3_DENSE,
           layer_semantics=StandardAttentionLayer("dense", "per_head"), independent_attention_width=True,
           public_entries=("run","serve","benchmark"), config_loader="qwen_dense_metadata", execution_style="dense",
           route="qwen3", metadata_only_serve=False, specialized_service_factory=("tools.qwen_single_cuda_service","from_service_entry"), serve_assembly="single_dense", phased_route="phased",
           dense_research_providers=(TIERED_DENSE_RAGGED_RESEARCH,),
           executor_factory=QWEN3_DENSE.executor),
    family("olmoe", "OlmoeForCausalLM", ".moe.adapters:OlmoeModelAdapter", "moe_olmoe",
           layer_semantics=StandardAttentionLayer("routed_moe", "projection_width"), public_entries=("run","serve"),
           config_loader="auto", execution_style="expert_stream", route="olmoe", metadata_only_serve=False,
           specialized_service_factory=("tools.olmoe_single_cuda_service","from_service_entry"), serve_assembly="single_expert", phased_route="olmoe", executor_factory=("layer_streaming.moe.olmoe_engine","OlmoeStreamingEngine")),
    family("mixtral", "MixtralForCausalLM", ".moe.adapters:MixtralModelAdapter", "moe_research",
           layer_semantics=StandardAttentionLayer("routed_moe", "none"), config_loader="auto", execution_style="research", route="moe_research"),
    family("qwen3_moe", "Qwen3MoeForCausalLM", ".moe.adapters:Qwen3MoeModelAdapter", "moe_research",
           layer_semantics=StandardAttentionLayer("routed_moe", "per_head"), independent_attention_width=True,
           config_loader="qwen_dense_metadata", execution_style="research", route="moe_research",
           private_entry="qwen3_moe_private_b1", inspection_target=(".model_inspection_hooks","QWEN3_MOE")),
    family("qwen4_moe", "Qwen4MoeForConditionalGeneration", kind="hybrid_cpu_reference", **Q4,
           validate_identity=qwen4_wrapper, private_entry="qwen4_private_b1",
           inspection_target=(".model_inspection_hooks","QWEN4")),
    family("qwen4_moe_text", "Qwen4MoeForCausalLM Qwen4MoeTextForCausalLM", kind="hybrid_cpu_reference", **Q4),
    family("qwen3_5", "Qwen3_5ForConditionalGeneration", requirements=partial(qwen35_requirements, moe=False), hybrid_owner_layout=qwen35_owner_layout),
    family("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration", requirements=partial(qwen35_requirements, moe=True), hybrid_owner_layout=qwen35_owner_layout),
    family("deepseek_v2", "DeepseekV2ForCausalLM", requirements=partial(deepseek_requirements, grouped=False)),
    family("deepseek_v3", "DeepseekV3ForCausalLM", requirements=partial(deepseek_requirements, grouped=True)),
)
