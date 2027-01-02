"""Historical model-specific Native acceptance recipes. Never used to admit a new model.

These exact profiles preserve prior qualification decisions and do not describe the
semantic capability of a standard Dense executor. New target admission uses the
registered adapter and explicit research manifest independently of this file.
"""

from .adapter import _config_value
from .specs import normalize_dtype


def llama_legacy_recipe(self, config):
    """Retain the existing Llama service qualification, outside generic provisioning."""
    from .batch_service_plan import BatchServiceModel, DenseBatchNumerics
    from .llama31 import Llama31DecodeExecutor

    if (_config_value(config, "model_type") != "llama"
            or (_config_value(config, "hidden_size"), _config_value(config, "intermediate_size"),
                _config_value(config, "num_hidden_layers"), _config_value(config, "num_attention_heads"),
                _config_value(config, "num_key_value_heads"), _config_value(config, "vocab_size"))
            != (4096, 14336, 32, 32, 8, 128256)
            or _config_value(config, "head_dim", 128) != 128
            or _config_value(config, "hidden_act") != "silu"
            or _config_value(config, "pretraining_tp", 1) != 1
            or _config_value(config, "attention_bias", False) or _config_value(config, "mlp_bias", False)
            or _config_value(config, "quantization_config") is not None
            or not isinstance(_config_value(config, "rope_scaling"), dict)
            or _config_value(config, "rope_scaling").get("rope_type") != "llama3"):
        raise ValueError("Native B2/B4 requires the unquantized Llama 3.1 8B BF16 geometry")
    import torch

    if _config_value(config, "torch_dtype") != torch.bfloat16 or _config_value(config, "tie_word_embeddings"):
        raise ValueError("Native B2/B4 requires untied BF16 model weights")
    geometry = self.build_geometry(config)
    return BatchServiceModel(
        (geometry.num_attention_heads, geometry.num_key_value_heads, geometry.head_dim), "bf16",
        decode_providers=("native_flash_sdpa_decode_b2", "native_flash_sdpa_decode_b4_short",
                          "native_flash_sdpa_decode_b2_2k", "native_flash_sdpa_decode_b2_2k_serial_attention"),
        dense_numerics=DenseBatchNumerics(Llama31DecodeExecutor, stream_lm_head=False),
    )


def qwen3_legacy_recipe(self, config):
    from .qwen3 import Qwen3DecodeExecutor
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


def olmoe_0924_legacy_recipe(self, config):
    """Bounded OLMoE execution semantics; not a hardware qualification."""
    import torch
    from transformers import OlmoeConfig
    from .batch_service_plan import BatchServiceModel
    from .attention.paged.native_flash_sdpa_b2 import NativeFlashSDPAMHASerialRowsBackend

    g = self.build_geometry(config)
    m = self.build_moe_config(config)
    if (getattr(config, "model_type", None) != "olmoe"
            or (g.hidden_size, g.intermediate_size, g.num_hidden_layers, g.vocab_size,
                g.num_attention_heads, g.num_key_value_heads, g.head_dim, m.num_experts, m.experts_per_token)
            != (2048, 1024, 16, 50304, 16, 16, 128, 64, 8)
            or g.hidden_act != "silu" or g.tie_word_embeddings or g.rope_scaling is not None
            or config.torch_dtype != torch.bfloat16 or getattr(config, "quantization_config", None) is not None
            or getattr(config, "clip_qkv", None) is not None or m.normalize_topk is not False
            or g.max_position_embeddings != 4096 or g.rope_theta != 10000.0
            or g.rms_norm_eps != OlmoeConfig().rms_norm_eps
            or getattr(config, "partial_rotary_factor", None) is not None
            or getattr(config, "use_sliding_window", False)
            or getattr(config, "architectures", None) not in (None, ["OlmoeForCausalLM"])
            or getattr(config, "sliding_window", None) is not None or getattr(config, "attention_bias", False)
            or getattr(config, "attention_dropout", 0.0) != 0.0 or getattr(config, "mlp_bias", False)
            or getattr(config, "use_cache", True) is not True):
        raise ValueError("phased OLMoE requires the unquantized BF16 0924 MHA / 64-expert top-8 profile")
    return BatchServiceModel((g.num_attention_heads, g.num_key_value_heads, g.head_dim), "bf16",
                             (NativeFlashSDPAMHASerialRowsBackend.name,))
