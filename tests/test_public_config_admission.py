"""CPU-only public entry tests. Never select a device or open a service socket."""

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tools import chat_llama31_70b_int8 as chat, run_llama31 as run, serve_gloo_pp_cpu as serve


class PublicConfigAdmissionTest(unittest.TestCase):
    def parse(self, *args, tool=run):
        with patch("sys.argv", ["cascade", "--checkpoint", "/unused", *args]):
            return tool.parse_args()

    def rejected(self, call, message):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            call()
        self.assertNotEqual(caught.exception.code, 0)
        self.assertIn(message, stderr.getvalue() + str(caught.exception))

    def test_cli_device_round_trip(self):
        with patch.object(torch.cuda, "device_count", side_effect=AssertionError("probe at parse")):
            for tool in (run, chat):
                for raw in ("cuda:256", "cuda:257", "cuda:255", "cuda:128", "cuda:01",
                            "cuda:-1", "cuda:1e3", "cuda:65536", "cuda", "meta", "cpu:0"):
                    with self.subTest(tool=tool.__name__, raw=raw):
                        self.rejected(lambda: self.parse("--device", raw, tool=tool), "--device")
                for raw in ("cuda:0", "cuda:7"):
                    self.assertEqual(self.parse("--device=" + raw, tool=tool).device, raw)
            self.assertEqual(self.parse("--device", "cpu").device, "cpu")
            self.assertEqual(self.parse().device, "cuda:0")

    def test_flash2_conflicting_prefill(self):
        flags = ["--kv-attention-backend", "flash2_paged_bf16", "--allow-kv-reference"]
        for backend in ("gather_sdpa_prefill", "reference_paged_exact"):
            with self.subTest(backend=backend):
                self.rejected(lambda: self.parse(*flags, "--kv-prefill-backend=" + backend),
                              "--kv-prefill-backend")
        self.assertEqual(self.parse(*flags).kv_attention_backend, "flash2_paged_bf16")
        self.assertEqual(self.parse("--kv-prefill-backend", "gather_sdpa_prefill").kv_prefill_backend,
                         "gather_sdpa_prefill")

    def test_json_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "opts.json"
            flags = ["--config", str(path)]
            path.write_text(json.dumps({"device": "cuda:256"}))
            self.rejected(lambda: self.parse(*flags), "--device")
            self.assertEqual(self.parse(*flags, "--device", "cuda:1").device, "cuda:1")
            path.write_text(json.dumps({"kv_prefill_backend": "gather_sdpa_prefill"}))
            self.rejected(lambda: self.parse(*flags, "--kv-attention-backend", "flash2_paged_bf16"),
                          "--kv-prefill-backend")

    def dispatch(self, *args):
        with patch.dict(os.environ, {"WORLD_SIZE": "1"}), \
             patch.object(Path, "read_text", side_effect=RuntimeError("metadata reached")):
            serve.main(["--checkpoint", "/unused", "--device", "cuda", *args])

    def test_serve_topology_must_match_explicit_pp(self):
        for mode, count in (("single", 8), ("single", 2), ("pp2", 3), ("pp2", 0), ("pp", 1)):
            with self.subTest(mode=mode, count=count):
                self.rejected(lambda: self.dispatch("--mode", mode, "--pp=" + str(count),
                                                    "--plan-only"), "PP")
        for mode, options in (("single", []), ("single", ["--pp", "1"]), ("pp2", []),
                              ("pp2", ["--pp", "2"]), ("pp", []), ("pp", ["--pp", "3"])):
            with self.subTest(mode=mode, options=options), self.assertRaisesRegex(
                    RuntimeError, "metadata reached"):
                self.dispatch("--mode", mode, *options, "--plan-only")

    def test_serve_invalid_ordinal_and_duplicate_rejected_before_planning(self):
        with patch.object(torch.cuda, "device_count", side_effect=AssertionError("probe at plan")):
            for devices in ("cuda:0,cuda:256", "cuda:255,cuda:1", "cuda:0,cuda:0", "cuda:1",
                            "cuda:01,cuda:0", "cuda:0,cuda:-1", "cuda:0,meta", ""):
                with self.subTest(devices=devices):
                    self.rejected(lambda: self.dispatch("--mode", "pp2", "--devices", devices,
                                                        "--plan-only"), "--devices")
            with self.assertRaisesRegex(RuntimeError, "metadata reached"):
                self.dispatch("--mode", "pp2", "--devices", "cuda:7,cuda:2", "--plan-only")

    def test_implicit_cuda_ordinals_are_validated_before_io_or_allocation(self):
        # An unrepresentable inferred rank count must not create a tuple or even read a checkpoint.
        with patch.object(torch.cuda, "device_count", side_effect=AssertionError("probe at plan")):
            self.rejected(lambda: self.dispatch("--mode", "pp", "--pp", str(1 << 65),
                                                "--plan-only"), "implicit CUDA devices")
            with self.assertRaisesRegex(RuntimeError, "metadata reached"):
                self.dispatch("--mode", "pp", "--pp", "3", "--plan-only")
            self.assertFalse(torch.cuda.is_initialized())

        with patch.dict(os.environ, {"WORLD_SIZE": "3"}), \
             patch.object(Path, "read_text", side_effect=AssertionError("metadata reached")), \
             patch.object(torch.cuda, "device_count", return_value=2), \
             patch.object(torch.cuda, "set_device", side_effect=AssertionError("selected GPU")):
            self.rejected(lambda: serve.main(["--checkpoint", "/unused", "--device", "cuda",
                                               "--mode", "pp", "--pp", "3"]),
                          "cuda:2 is not visible")
        with patch.object(torch.cuda, "device_count", return_value=1), \
             patch.object(torch.cuda, "set_device", side_effect=AssertionError("selected GPU")), \
             self.assertRaisesRegex(RuntimeError, "metadata reached"):
            self.dispatch("--mode", "single")

    def test_live_ordinal_must_be_visible(self):
        with patch.object(torch.cuda, "device_count", return_value=1), \
             patch.object(torch.cuda, "set_device", side_effect=AssertionError("selected GPU")), \
             patch.object(torch.cuda, "is_available", return_value=True):
            self.rejected(lambda: self.dispatch("--mode", "single", "--devices", "cuda:1"), "visible")
            with patch("sys.argv", ["cascade", "--checkpoint", "/unused", "--device", "cuda:1"]), \
                 patch.object(run, "load_local_model_config", return_value=object()):
                self.rejected(run.main, "visible")
            with self.assertRaisesRegex(RuntimeError, "metadata reached"):
                self.dispatch("--mode", "single", "--devices", "cuda:0")
