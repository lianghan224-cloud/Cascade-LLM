"""Compare the numerical oracle against HF's native RoPE initialization."""
import tempfile
from pathlib import Path
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from layer_streaming.adapter import ExecutionPolicy
from tools.compare_reference import explicit_reference_model


class ReferencePrecisionTests(unittest.TestCase):
    def test_reference_preserves_fp32_rotary_frequencies(self):
        config = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                             num_hidden_layers=1, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=256)
        model = LlamaForCausalLM(config)
        frequencies = model.model.rotary_emb.inv_freq.detach().clone()
        self.assertTrue(torch.any(frequencies != frequencies.bfloat16().float()))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            model.save_pretrained(path, safe_serialization=True)
            stored_config = LlamaConfig.from_pretrained(path, local_files_only=True)
            stored_config.torch_dtype = torch.bfloat16
            reference = explicit_reference_model(
                path, stored_config, ExecutionPolicy.from_config(stored_config),
            )
        self.assertEqual(next(reference.parameters()).dtype, torch.bfloat16)
        self.assertEqual(reference.model.rotary_emb.inv_freq.dtype, torch.float32)
        self.assertTrue(torch.equal(reference.model.rotary_emb.inv_freq, frequencies))


if __name__ == "__main__":
    unittest.main(verbosity=2)
