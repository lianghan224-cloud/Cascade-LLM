"""Qwen3 Dense metadata adapter; execution uses the generic weight plan."""

from .adapter import (
    ExecutionPolicy, LlamaModelAdapter, ModelGeometry, _config_bool, _config_value,
    _required_int,
)
from .specs import WeightSpec, normalize_dtype
from .llama31 import Llama31DecodeExecutor, _rms_norm


class Qwen3ModelAdapter(LlamaModelAdapter):
    def build_geometry(self, config):
        if _config_value(config, "model_type") != "qwen3":
            raise ValueError("expected a Qwen3 Dense config")
        if _config_value(config, "attention_bias", False):
            raise ValueError("Qwen3 attention bias is not implemented")
        if _config_value(config, "use_sliding_window", False):
            raise ValueError("Qwen3 sliding attention is not implemented")
        layer_types = _config_value(config, "layer_types") or ()
        if any(item != "full_attention" for item in layer_types):
            raise ValueError("Qwen3 layer_types require full attention")
        if _config_value(config, "rope_scaling") is not None:
            raise ValueError("Qwen3 rope_scaling is not implemented")
        hidden = _required_int(config, "hidden_size")
        heads = _required_int(config, "num_attention_heads")
        kv_heads = _required_int(
            config, "num_key_value_heads", default=heads, none_means_default=True
        )
        head_dim = _required_int(
            config, "head_dim", default=hidden // heads, none_means_default=True
        )
        return ModelGeometry(
            model_id=str(_config_value(config, "_name_or_path") or "local-qwen3"),
            model_type="qwen3",
            hidden_size=hidden,
            intermediate_size=_required_int(config, "intermediate_size"),
            num_hidden_layers=_required_int(config, "num_hidden_layers"),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            vocab_size=_required_int(config, "vocab_size"),
            max_position_embeddings=_required_int(config, "max_position_embeddings"),
            rms_norm_eps=float(_config_value(config, "rms_norm_eps", 1e-6)),
            rope_theta=float(_config_value(config, "rope_theta", 1000000.0)),
            tie_word_embeddings=_config_bool(config, "tie_word_embeddings"),
            hidden_act=str(_config_value(config, "hidden_act", "silu")),
        )

    def declare_research_batch_model(self, config):
        from .batch_service_plan import DenseBatchNumerics, research_dense_facts
        return research_dense_facts(config, self.build_geometry(config),
                                    DenseBatchNumerics(Qwen3DecodeExecutor, True, "bf16_linear"))

    def declare_phased_batch_model(self, config):
        from .attention.paged.native_flash_sdpa_b2_2k_serial import NAME as SERIAL
        from .attention.paged.native_flash_sdpa_b4_short import NAME as SHORT4
        from .batch_service_plan import BatchServiceModel, DenseBatchNumerics

        g = self.build_geometry(config)
        if ((g.num_hidden_layers, g.hidden_size, g.intermediate_size, g.vocab_size,
             g.num_attention_heads, g.num_key_value_heads, g.head_dim, g.hidden_act)
                != (36, 4096, 12288, 151936, 32, 8, 128, "silu")
                or normalize_dtype(_config_value(config, "torch_dtype")) != "bfloat16"
                or _config_value(config, "quantization_config") is not None or g.tie_word_embeddings
                or tuple(_config_value(config, "architectures") or ()) != ("Qwen3ForCausalLM",)
                or _config_value(config, "mlp_bias", False) or _config_value(config, "pretraining_tp", 1) != 1
                or _config_value(config, "attention_dropout", 0.0) != 0.0
                or _config_value(config, "sliding_window") is not None
                or _config_value(config, "partial_rotary_factor", 1.0) != 1.0
                or g.max_position_embeddings != 40960
                or g.rope_theta != 1000000.0 or g.rms_norm_eps != 1e-6):
            raise ValueError("phased Qwen3 requires the unquantized untied BF16 Qwen3-8B full-attention profile")
        return BatchServiceModel(
            (g.num_attention_heads, g.num_key_value_heads, g.head_dim), "bf16", (SERIAL, SHORT4),
            DenseBatchNumerics(Qwen3DecodeExecutor, stream_lm_head=True, linear_backend="bf16_linear"),
        )

    def validate_phased_batch_executor(self, config, executor, *, device, kv_runtime):
        vocab = getattr(executor, "vocab_runtime", None)
        if (type(executor) is not Qwen3DecodeExecutor or executor.config is not config
                or executor.kv_cache is not kv_runtime or executor.resident.device != device
                or executor.requestwise_linear is not True
                or getattr(vocab, "stream_lm_head", None) is not True
                or getattr(vocab, "requestwise_projection", None) is not False):
            raise ValueError("Qwen3 needs its exact requestwise QK-norm executor and original streamed LM-head")

    def enumerate_weights(self, config, index=None, policy=None):
        policy = policy or ExecutionPolicy.from_config(config)
        geometry = self.build_geometry(config)
        specs = list(super().enumerate_weights(config, index=index, policy=policy))
        for layer in range(geometry.num_hidden_layers):
            for name in ("q_norm", "k_norm"):
                specs.append(WeightSpec.dense(
                    f"model.layers.{layer}.self_attn.{name}.weight",
                    (geometry.head_dim,), policy.norm_dtype, "norm",
                    compute_dtype=policy.norm_dtype,
                ))
        return tuple(specs)

    def build_plan(self, config, policy=None):
        return self.build_execution_plan(config, policy)

    def build_transfer_units(self, geometry, policy):
        return self.build_execution_plan(geometry.as_dict(), policy).units


class Qwen3DecodeExecutor(Llama31DecodeExecutor):
    """Apply per-head Q/K RMSNorm before the shared paged attention path."""

    _independent_attention_width = True
    _host_llama3_rope = False

    def __init__(self, config, resident, **kwargs):
        if getattr(config, "model_type", None) != "qwen3":
            raise ValueError("Qwen3 executor requires qwen3 config")
        Qwen3ModelAdapter().build_geometry(config)
        super().__init__(config, resident, **kwargs)

    def _build_rotary_embedding(self, factory, device):
        # Qwen3 supports default RoPE only. Its reference loader forms the
        # non-persistent FP32 frequencies on CPU before moving them to CUDA.
        # Forming them on CUDA instead can round pow/reciprocal differently.
        return self._build_host_rotary_embedding(factory, device)

    def _attention_output(self, layer_index, state):
        values = state.layer_values
        prefix = f"model.layers.{layer_index}.self_attn"
        for name, count in (
            ("q", self.config.num_attention_heads),
            ("k", self.config.num_key_value_heads),
        ):
            tensor = values[name]
            shape = tensor.shape
            values[name] = _rms_norm(
                tensor.reshape(shape[0], shape[1], count, self.head_dim),
                self.resident[f"{prefix}.{name}_norm.weight"],
                self.config.rms_norm_eps,
            ).reshape(shape)
        return super()._attention_output(layer_index, state)
