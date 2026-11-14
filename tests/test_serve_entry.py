"""Public CPU service plans and unsupported topology are explicit."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from tools.serve_gloo_pp_cpu import main


class ServeEntryTest(unittest.TestCase):
    def test_plan_reports_effective_scheduler_and_rank_budget(self):
        config = LlamaConfig(
            hidden_size=16, intermediate_size=32, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, vocab_size=32,
            max_position_embeddings=64, torch_dtype="bfloat16",
        )
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(
                checkpoint, safe_serialization=True,
            )
            out = StringIO()
            with redirect_stdout(out):
                main(["--checkpoint", str(checkpoint), "--mode", "single",
                      "--plan-only", "--max-queued", "2", "--max-batch-size", "3"])
            report = json.loads(out.getvalue())
            self.assertEqual(report["topology"], {"dp": 1, "pp": 1, "ep": 1, "tp": 1})
            self.assertEqual(report["scheduler"]["max_queued"], 2)
            self.assertEqual(report["scheduler"]["max_batch_size"], 3)
            self.assertEqual(report["ranks"][0]["layers"], [0, 2])
            self.assertGreater(report["ranks"][0]["host_weight_bytes"], 0)
            self.assertEqual(report["capability"], "cpu_reference")
            self.assertEqual(report["ranks"][0]["kv_capacity_bytes"],
                             2 * 32 * 16 * 2 * 4 * 2 * 2)
            self.assertEqual(report["ranks"][0]["total_planned_bytes"],
                             report["ranks"][0]["host_weight_bytes"]
                             + report["ranks"][0]["kv_capacity_bytes"])
            with redirect_stderr(StringIO()), redirect_stdout(StringIO()), self.assertRaises(SystemExit):
                main(["--checkpoint", str(checkpoint), "--plan-only",
                      "--page-count", "300000"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--checkpoint", str(checkpoint), "--plan-only", "--ep", "2"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--checkpoint", str(checkpoint), "--plan-only", "--device", "cuda"])
            next(checkpoint.glob("*.safetensors")).unlink()
            with self.assertRaises(FileNotFoundError):
                main(["--checkpoint", str(checkpoint), "--plan-only"])


if __name__ == "__main__":
    unittest.main()
