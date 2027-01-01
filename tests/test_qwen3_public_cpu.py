"""The public run command executes a local Qwen3 tiny checkpoint to tokens."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from layer_streaming import ExecutionPolicy
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tools import run_llama31
from tests.test_qwen3_adapter import tiny_config


class Qwen3PublicCPUTest(unittest.TestCase):
    def test_public_cpu_generation_uses_local_checkpoint(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            config = tiny_config(num_hidden_layers=1)
            (checkpoint / "config.json").write_text(json.dumps(config))
            plan = Qwen3ModelAdapter().build_execution_plan(
                SimpleNamespace(**config, rope_scaling=None, hidden_act="silu"),
                ExecutionPolicy(),
            )
            torch.manual_seed(29)
            weights = {}
            for name, spec in plan.weights.items():
                if spec.alias_of is not None:
                    continue
                weights[name] = (torch.ones(spec.storage_shape, dtype=torch.bfloat16)
                                 if spec.role == "norm" else
                                 torch.randn(spec.storage_shape).bfloat16() / 4)
            save_file(weights, str(checkpoint / "model.safetensors"))
            tokenizer = Tokenizer(WordLevel({"<unk>": 0, "hello": 1},
                                            unk_token="<unk>"))
            tokenizer.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=tokenizer,
                                    unk_token="<unk>").save_pretrained(checkpoint)
            output = checkpoint / "report.json"
            with patch("sys.argv", ["run", "--checkpoint", str(checkpoint),
                                    "--device", "cpu", "--prompt", "hello",
                                    "--max-new-tokens", "2", "--top-k", "2",
                                    "--output", str(output)]), redirect_stdout(StringIO()):
                run_llama31.main()
            report = json.loads(output.read_text())
            self.assertEqual(report["backend"], "cpu_reference_cascade")
            self.assertEqual(report["attention_backend"], "legacy_gather_sdpa_reference")
            self.assertEqual(report["model_type"], "qwen3")
            self.assertEqual(len(report["generated_token_ids"]), 2)
            self.assertEqual(report["generated_token_ids"][0],
                             report["topk_per_step"][0]["indices"][0])
            self.assertEqual(report["plan"]["transfer_units"], len(plan.units))


if __name__ == "__main__":
    unittest.main()
