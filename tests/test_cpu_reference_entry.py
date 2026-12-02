"""Public CPU reference generation covers Llama and OLMoE tiny checkpoints."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (LlamaConfig, LlamaForCausalLM, OlmoeConfig,
                          OlmoeForCausalLM, PreTrainedTokenizerFast)

from tools import run_llama31


class CPUReferenceEntryTest(unittest.TestCase):
    def test_public_run_generates_llama_and_olmoe_on_cpu(self):
        for family in ("llama", "olmoe"):
            with self.subTest(family=family), TemporaryDirectory() as directory:
                checkpoint = Path(directory)
                common = dict(
                    vocab_size=32, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=64,
                    tie_word_embeddings=False, torch_dtype="bfloat16",
                )
                if family == "olmoe":
                    config = OlmoeConfig(**common, num_experts=4,
                                         num_experts_per_tok=2, attention_bias=False)
                    model = OlmoeForCausalLM(config)
                else:
                    config = LlamaConfig(**common)
                    model = LlamaForCausalLM(config)
                model.to(torch.bfloat16).save_pretrained(checkpoint, safe_serialization=True)
                backend = Tokenizer(WordLevel({"<unk>": 0, "hello": 1},
                                              unk_token="<unk>"))
                backend.pre_tokenizer = Whitespace()
                PreTrainedTokenizerFast(tokenizer_object=backend,
                                        unk_token="<unk>").save_pretrained(checkpoint)
                output = checkpoint / "report.json"
                args = ["run", "--checkpoint", str(checkpoint), "--device", "cpu",
                        "--prompt", "hello", "--max-new-tokens", "2",
                        "--top-k", "2", "--output", str(output)]
                with patch("sys.argv", args), redirect_stdout(StringIO()):
                    run_llama31.main()
                report = json.loads(output.read_text())
                self.assertEqual(report["backend"], "cpu_reference_hf")
                self.assertEqual(report["model_type"], family)
                self.assertEqual(len(report["generated_token_ids"]), 2)
                self.assertEqual(len(report["topk_per_step"]), 2)
                self.assertGreater(report["plan"]["transfer_units"], 0)
                with torch.inference_mode():
                    first = model(torch.tensor([[1]])).logits[0, -1].float()
                expected_values, expected_indices = torch.topk(first, 2)
                torch.testing.assert_close(
                    torch.tensor(report["topk_per_step"][0]["values"]),
                    expected_values, rtol=3e-2, atol=3e-2,
                )
                self.assertEqual(report["topk_per_step"][0]["indices"],
                                 expected_indices.tolist())


if __name__ == "__main__":
    unittest.main()
