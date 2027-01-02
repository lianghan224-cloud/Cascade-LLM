"""Public CPU service plans and unsupported topology are explicit."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
            # Write the actual tiny HF model state without importing Dynamo's
            # CUDA device interface through accelerate.unwrap_model just to save.
            from safetensors.torch import save_file
            model = LlamaForCausalLM(config).to(torch.bfloat16)
            config.architectures = [type(model).__name__]
            config.save_pretrained(checkpoint)
            save_file(model.state_dict(), str(checkpoint / "model.safetensors"), metadata={"format":"pt"})
            out = StringIO()
            with redirect_stdout(out):
                main(["--checkpoint", str(checkpoint), "--mode", "single",
                      "--plan-only", "--max-queued", "2", "--max-batch-size", "3"])
            report = json.loads(out.getvalue())
            self.assertEqual(report["topology"], {"dp": 1, "pp": 1, "ep": 1, "tp": 1})
            self.assertEqual(report["scheduler"]["max_queued"], 2)
            self.assertEqual(report["scheduler"]["max_batch_size"], 3)
            self.assertEqual(report["scheduler"]["top_k"], 10)
            self.assertEqual(report["ranks"][0]["layers"], [0, 2])
            self.assertGreater(report["ranks"][0]["host_weight_bytes"], 0)
            self.assertEqual(report["capability"], "cpu_reference")
            self.assertIsNone(report["safety_margin_mib"])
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
            with (redirect_stderr(StringIO()),
                  self.assertRaises(SystemExit)):
                main(["--checkpoint", str(checkpoint), "--plan-only",
                      "--device", "cuda", "--host-arena", "pinned"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--checkpoint", str(checkpoint), "--plan-only",
                      "--safety-margin-mib", "64"])
            with (patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "1",
                                       "LOCAL_RANK": "0"}),
                  redirect_stderr(StringIO()), self.assertRaises(SystemExit)):
                main(["--checkpoint", str(checkpoint), "--mode", "pp2"])
            out = StringIO()
            with patch.object(torch.cuda, "set_device", side_effect=AssertionError("GPU used")), redirect_stdout(out):
                main(["--checkpoint", str(checkpoint), "--mode", "pp2",
                      "--plan-only", "--device", "cuda"])
            self.assertEqual(json.loads(out.getvalue())["capability"],
                             "cuda_nccl_pending_device_validation")
            self.assertEqual(json.loads(out.getvalue())["weight_mode"], "pinned_staging")
            self.assertGreater(json.loads(out.getvalue())["ranks"][0]["streaming_budget"]["host_pinned_bytes"], 0)
            with (patch.object(torch.cuda, "device_count", return_value=1),
                  patch.object(torch.cuda, "set_device") as select_device,
                  patch.object(torch.cuda, "mem_get_info", return_value=(0, 1024)),
                  self.assertRaisesRegex(RuntimeError, "CUDA free bytes")):
                main(["--checkpoint", str(checkpoint), "--mode", "single",
                      "--device", "cuda"])
            class FakeManager:
                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

            with (patch.object(torch.cuda, "device_count", return_value=1),
                  patch.object(torch.cuda, "set_device") as select_device,
                  patch.object(torch.cuda, "mem_get_info", return_value=(1 << 35, 1 << 35)),
                  patch.object(torch.cuda, "empty_cache"),
                  patch("tools.serve_gloo_pp_cpu.PagedKVRuntime", return_value=FakeManager()),
                  patch("tools.serve_gloo_pp_cpu.DenseRankStreamingEngine",
                        side_effect=RuntimeError("streaming engine entered")) as engine,
                  self.assertRaisesRegex(RuntimeError, "streaming engine entered")):
                main(["--checkpoint", str(checkpoint), "--mode", "single",
                      "--device", "cuda"])
            select_device.assert_called_once_with(torch.device("cuda:0"))
            engine.assert_called_once()
            next(checkpoint.glob("*.safetensors")).unlink()
            with self.assertRaises(FileNotFoundError):
                main(["--checkpoint", str(checkpoint), "--plan-only"])


if __name__ == "__main__":
    unittest.main()
