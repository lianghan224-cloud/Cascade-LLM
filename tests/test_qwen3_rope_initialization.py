"""Default Qwen RoPE must reproduce the ordinary CPU initialization."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.qwen3 import Qwen3DecodeExecutor
from tests.test_qwen3_adapter import tiny_config


class QwenRoPEInitializationTest(unittest.TestCase):
    def _capture_init(self, executor_type):
        seen = []
        dest = torch.device("meta")  # Real device transfer without touching CUDA.
        resident = SimpleNamespace(device=dest)

        def build_rotary(*, config, device):
            seen.append(device)
            return LlamaRotaryEmbedding(config=config, device=device)

        with patch(
            "transformers.models.llama.modeling_llama.LlamaRotaryEmbedding",
            side_effect=build_rotary,
        ):
            with executor_type(
                SimpleNamespace(**tiny_config(
                    model_type=("qwen3" if executor_type is Qwen3DecodeExecutor else "llama"),
                    rope_scaling=None,
                )),
                resident,
                kv_cache=SimpleNamespace(sequence_length=lambda: 0),
            ) as executor:
                self.assertEqual(executor.rotary.inv_freq.device, dest)
                self.assertEqual(executor.rotary.inv_freq.dtype, torch.float32)
                self.assertIs(executor.rotary.original_inv_freq, executor.rotary.inv_freq)
        return seen

    def test_qwen_constructs_cpu_even_when_execution_is_on_another_device(self):
        self.assertEqual(self._capture_init(Qwen3DecodeExecutor), [torch.device("cpu")])

    def test_shared_llama_executor_still_initializes_on_its_execution_device(self):
        self.assertEqual(
            self._capture_init(Llama31DecodeExecutor), [torch.device("meta")]
        )

    def test_host_qwen_rotary_keeps_default_fp32_frequency_and_bf16_application(self):
        config = SimpleNamespace(**tiny_config(
            hidden_size=4096, num_attention_heads=32, num_key_value_heads=8,
            head_dim=128, max_position_embeddings=40960, rope_theta=1000000.0,
            rope_scaling=None,
        ))
        with Qwen3DecodeExecutor(
            config,
            SimpleNamespace(device=torch.device("cpu")),
            kv_cache=SimpleNamespace(sequence_length=lambda: 0),
        ) as executor:
            positions = torch.arange(2048, dtype=torch.int64).reshape(1, -1)
            inv = 1.0 / (config.rope_theta ** (torch.arange(
                0, config.head_dim, 2, dtype=torch.int64
            ).float() / config.head_dim))
            self.assertTrue(torch.equal(executor.rotary.inv_freq, inv))
            freqs = (positions.float().unsqueeze(-1) * inv)
            phase = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
            cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
            gen = torch.Generator(device="cpu").manual_seed(202)
            q = torch.randn(1, 4, 2048, config.head_dim, generator=gen).bfloat16()
            k = torch.randn(1, 2, 2048, config.head_dim, generator=gen).bfloat16()

            def apply(x):
                front, back = x.chunk(2, dim=-1)
                return x * cos + torch.cat((-back, front), dim=-1) * sin

            q_out, k_out = executor._rotate(SimpleNamespace(position_ids=positions), q, k, k)
            self.assertTrue(torch.equal(q_out, apply(q)))
            self.assertTrue(torch.equal(k_out, apply(k)))
