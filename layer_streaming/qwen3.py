"""Qwen3 Dense metadata adapter; execution uses the generic weight plan."""

import math

from .adapter import (
    ExecutionPolicy, LlamaModelAdapter, ModelGeometry, _config_bool, _config_value,
    _required_int,
)
from .specs import WeightSpec, normalize_dtype
from .model_contracts import QWEN3_DENSE
from .model_registry import check_dense_execution, resolve_model
from .llama31 import Llama31DecodeExecutor
from .dense_compute import packed_mode


# Match Qwen3Config in the tested HF 4.51.3 reference for omitted fields.
# Explicit checkpoint values (including theta=1e6) take precedence.
QWEN3_DEFAULTS = {"rms_norm_eps": 1e-6, "rope_theta": 10000.0}


class Qwen3ModelAdapter(LlamaModelAdapter):
    dense_math = QWEN3_DENSE

    def build_geometry(self, config):
        spec = resolve_model(config)
        if spec.family.dense_math is not QWEN3_DENSE:
            raise ValueError("expected a Qwen3 Dense config")
        config = QWEN3_DENSE.normalize(config)
        if _config_bool(config, "attention_bias") or _config_bool(config, "mlp_bias"):
            raise ValueError("Qwen3 attention or MLP bias is not implemented")
        QWEN3_DENSE.causal_window(config)
        layer_types = _config_value(config, "layer_types") or ()
        if any(item != "full_attention" for item in layer_types):
            raise ValueError("Qwen3 layer_types require full attention")
        if _config_value(config, "rope_scaling") is not None:
            raise ValueError("Qwen3 rope_scaling is not implemented")
        hidden = _required_int(config, "hidden_size")
        heads = _required_int(config, "num_attention_heads")
        normalized = spec.family.dense_math.heads(config)
        kv_heads = _required_int({"num_key_value_heads": normalized.key_value_heads}, "num_key_value_heads")
        head_dim = _required_int(normalized, "head_dim")
        if head_dim % 2 or _config_value(config, "partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("Qwen3 requires full rotary encoding with an even head_dim")
        for key, default in QWEN3_DEFAULTS.items():
            value = _config_value(config, key, default)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Qwen3 {key} must be a finite positive number")
        return ModelGeometry(
            model_id=str(_config_value(config, "_name_or_path") or "local-qwen3"),
            model_type=spec.model_type,
            hidden_size=hidden,
            intermediate_size=_required_int(config, "intermediate_size"),
            num_hidden_layers=_required_int(config, "num_hidden_layers"),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            vocab_size=_required_int(config, "vocab_size"),
            max_position_embeddings=_required_int(config, "max_position_embeddings"),
            rms_norm_eps=float(_config_value(config, "rms_norm_eps", QWEN3_DEFAULTS["rms_norm_eps"])),
            rope_theta=float(_config_value(config, "rope_theta", QWEN3_DEFAULTS["rope_theta"])),
            tie_word_embeddings=_config_bool(config, "tie_word_embeddings"),
            hidden_act=str(_config_value(config, "hidden_act", "silu")),
        )

    def declare_research_batch_model(self, config, *, cpu_pipeline=False):
        from .batch_service_plan import DenseBatchNumerics, research_dense_facts
        return research_dense_facts(config, self.build_geometry(config),
                                    DenseBatchNumerics(Qwen3DecodeExecutor, True, "bf16_linear"),
                                    qk_norm="per_head", cpu_pipeline=cpu_pipeline)

    def declare_phased_batch_model(self, config):
        from .legacy_batch_recipes import qwen3_legacy_recipe
        return qwen3_legacy_recipe(self, config)

    def validate_phased_batch_executor(self, config, executor, *, device, kv_runtime):
        vocab = getattr(executor, "vocab_runtime", None)
        pipeline = getattr(executor, "_pipeline_binding", None)
        non_terminal = False
        if pipeline is not None:
            from .pipeline_rank import PipelineRankEngine
            if (type(pipeline) is not PipelineRankEngine or pipeline.executor is not executor
                    or pipeline.kv_runtime is not kv_runtime or pipeline.spec.config is not config):
                raise ValueError("unbound Qwen3 pipeline executor")
            non_terminal = pipeline.rank.layer_stop != pipeline.plan.geometry.num_hidden_layers
            if non_terminal and (pipeline.plan.vocab.lm_head_name in pipeline.plan.weights
                                 or getattr(vocab, "stream_lm_head", False)):
                raise ValueError("non-terminal Qwen3 rank may not own the LM-head")
        if (type(executor) is not Qwen3DecodeExecutor or executor.config is not config
                or executor.kv_cache is not kv_runtime or executor.resident.device != device
                or (executor.requestwise_linear is not True and
                    not packed_mode(executor.dense_compute_mode, executor.requestwise_linear))
                or (not non_terminal and (getattr(vocab, "stream_lm_head", None) is not True
                                          or getattr(vocab, "requestwise_projection", None) is not False))):
            raise ValueError("Qwen3 needs its exact QK-norm executor and original streamed LM-head")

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
        spec = resolve_model(config)
        geometry = spec.adapter().build_geometry(config)
        check_dense_execution(spec, geometry, Qwen3DecodeExecutor)
        config = QWEN3_DENSE.normalize(config)
        self.causal_window = QWEN3_DENSE.causal_window(config)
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
            values[name] = self._requestwise_rms_norm(
                tensor.reshape(shape[0], shape[1], count, self.head_dim),
                self.resident[f"{prefix}.{name}_norm.weight"],
                self.config.rms_norm_eps,
            ).reshape(shape)
        return super()._attention_output(layer_index, state)
