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
                # Direct immutable HF fixture serialization (avoid unwrap_model importing
                # torch._dynamo while the independent CPU guard blocks CUDA Event classes).
                from safetensors.torch import save_file
                model.to(torch.bfloat16)
                config.architectures = [type(model).__name__]
                config.save_pretrained(checkpoint)
                save_file(model.state_dict(), str(checkpoint / "model.safetensors"),
                          metadata={"format":"pt"})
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
                # The public greedy contract breaks equal scores by lower token ID.
                expected_indices = torch.argsort(first, descending=True, stable=True)[:2]
                expected_values = first[expected_indices]
                torch.testing.assert_close(
                    torch.tensor(report["topk_per_step"][0]["values"]),
                    expected_values, rtol=3e-2, atol=3e-2,
                )
                self.assertEqual(report["topk_per_step"][0]["indices"],
                                 expected_indices.tolist())
                with (patch("sys.argv", args + ["--slots", "3"]),
                      self.assertRaisesRegex(SystemExit, "CPU reference does not support.*slots")):
                    run_llama31.main()
                if family == "olmoe":
                    cuda_args = ["run", "--checkpoint", str(checkpoint),
                                 "--device", "cuda:7", "--prompt", "hello",
                                 "--max-new-tokens", "1", "--top-k", "2"]
                    with (patch("sys.argv", cuda_args + ["--kv-prefill-backend",
                                                   "gather_sdpa_prefill"]),
                          self.assertRaisesRegex(SystemExit,
                                                  "OLMoE streaming does not support.*kv_prefill_backend")):
                        run_llama31.main()
                    with (patch("sys.argv", cuda_args),
                          patch.object(torch.cuda, "is_available", return_value=True),
                          patch.object(torch.cuda, "device_count", return_value=8),
                          patch.object(torch.cuda, "set_device") as select_device,
                          patch.object(torch.cuda, "mem_get_info", return_value=(1 << 30, 1 << 30)),
                          patch("layer_streaming.moe.olmoe_engine.OlmoeStreamingEngine",
                                side_effect=RuntimeError("OLMoE engine entered")) as engine,
                          self.assertRaisesRegex(RuntimeError, "OLMoE engine entered")):
                        run_llama31.main()
                    select_device.assert_called_once_with(torch.device("cuda:7"))
                    engine.assert_called_once()


if __name__ == "__main__":
    unittest.main()
