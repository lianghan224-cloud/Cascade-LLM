"""Pin Llama-3.1 static RoPE initialization to HF without exercising CUDA."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

from layer_streaming.llama31 import Llama31DecodeExecutor


def config_with(scaling):
    return LlamaConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
        max_position_embeddings=512, rope_theta=500000.0, rope_scaling=scaling,
    )


def llama3_scaling():
    return dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0,
                high_freq_factor=4.0, original_max_position_embeddings=256)


def open_executor(config, device):
    return Llama31DecodeExecutor(
        config, SimpleNamespace(device=device),
        kv_cache=SimpleNamespace(sequence_length=lambda: 0),
    )


class Llama3RoPEInitializationTest(unittest.TestCase):
    def test_llama3_static_initializes_fp32_on_cpu_then_transfers(self):
        config = config_with(llama3_scaling())
        reference = LlamaForCausalLM(config).model.rotary_emb
        moved = []

        def build(*, config, device):
            self.assertEqual(device, torch.device("cpu"))
            rotary = LlamaRotaryEmbedding(config=config, device=device)
            self.assertEqual(rotary.inv_freq.dtype, torch.float32)
            self.assertTrue(torch.equal(rotary.inv_freq, reference.inv_freq))
            moved.append(rotary)
            return rotary

        with patch("transformers.models.llama.modeling_llama.LlamaRotaryEmbedding",
                   side_effect=build):
            with open_executor(config, torch.device("meta")) as executor:
                self.assertEqual(moved, [executor.rotary])
                self.assertEqual(executor.rotary.inv_freq.device, torch.device("meta"))
                self.assertIs(executor.rotary.original_inv_freq, executor.rotary.inv_freq)
                self.assertEqual(executor.rotary.inv_freq.dtype, torch.float32)
                self.assertEqual(executor.rotary.attention_scaling, reference.attention_scaling)

    def test_other_rope_modes_keep_device_local_construction(self):
        for scaling in (None, {"rope_type": "dynamic", "factor": 2.0},
                        {"rope_type": "linear", "factor": 2.0}):
            with self.subTest(scaling=scaling):
                config = config_with(scaling)
                dest = torch.device("meta")
                with patch("transformers.models.llama.modeling_llama.LlamaRotaryEmbedding",
                           wraps=LlamaRotaryEmbedding) as factory:
                    with open_executor(config, dest) as executor:
                        factory.assert_called_once_with(config=config, device=dest)
                        self.assertIs(executor.rotary.original_inv_freq, executor.rotary.inv_freq)

    def test_llama3_cpu_bf16_rotation_matches_reference(self):
        cpu = torch.device("cpu")
        config = config_with(llama3_scaling())
        reference = LlamaForCausalLM(config).model.rotary_emb
        positions = torch.tensor([[0, 42, 43, 44, 256, 511]], dtype=torch.long)
        gen = torch.Generator("cpu").manual_seed(2392)
        q = torch.randn(1, 2, 6, 64, generator=gen, dtype=torch.bfloat16)
        k = torch.randn(1, 1, 6, 64, generator=gen, dtype=torch.bfloat16)
        with torch.inference_mode(), open_executor(config, cpu) as executor:
            cos, sin = reference(k, positions)
            q_ref, k_ref = apply_rotary_pos_emb(q, k, cos, sin)
            q_out, k_out = executor._rotate(SimpleNamespace(position_ids=positions), q, k, k)
        self.assertTrue(torch.equal(q_ref, q_out))
        self.assertTrue(torch.equal(k_ref, k_out))
