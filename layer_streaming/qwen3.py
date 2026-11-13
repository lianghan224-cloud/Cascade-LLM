"""Qwen3 Dense metadata adapter; execution uses the generic weight plan."""

from .adapter import (
    ExecutionPolicy, LlamaModelAdapter, ModelGeometry, _config_value,
    _required_int,
)
from .specs import WeightSpec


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
        kv_heads = _config_value(config, "num_key_value_heads") or heads
        head_dim = _config_value(config, "head_dim") or hidden // heads
        return ModelGeometry(
            model_id=str(_config_value(config, "_name_or_path") or "local-qwen3"),
            model_type="qwen3",
            hidden_size=hidden,
            intermediate_size=_required_int(config, "intermediate_size"),
            num_hidden_layers=_required_int(config, "num_hidden_layers"),
            num_attention_heads=heads,
            num_key_value_heads=int(kv_heads),
            head_dim=int(head_dim),
            vocab_size=_required_int(config, "vocab_size"),
            max_position_embeddings=_required_int(config, "max_position_embeddings"),
            rms_norm_eps=float(_config_value(config, "rms_norm_eps", 1e-6)),
            rope_theta=float(_config_value(config, "rope_theta", 1000000.0)),
            tie_word_embeddings=bool(_config_value(config, "tie_word_embeddings", False)),
            hidden_act=str(_config_value(config, "hidden_act", "silu")),
        )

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
