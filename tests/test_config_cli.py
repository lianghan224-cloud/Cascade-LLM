"""JSON defaults and explicit CLI precedence."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from layer_streaming.config_cli import parse_with_config
from tools import benchmark, chat_llama31_70b_int8, run_llama31


class ConfigCLITest(unittest.TestCase):
    def parser(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--slots", type=int, default=2)
        parser.add_argument("--prefetch-depth", type=int)
        parser.add_argument("--no-profile", action="store_false", dest="profile", default=True)
        parser.add_argument("--checkpoint", required=True)
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--gpu-pages", type=int, default=0)
        group.add_argument("--gpu-budget", type=int, default=0)
        return parser

    def test_config_then_cli_preserves_zero_and_false(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({
                "checkpoint": "/model", "slots": 3,
                "prefetch_depth": 0, "profile": False,
                "gpu_pages": 4,
            }))
            args = parse_with_config(self.parser(), ["--config", str(path)])
            self.assertEqual(args.prefetch_depth, 0)
            self.assertFalse(args.profile)
            self.assertEqual(args.gpu_pages, 4)
            self.assertEqual(args._option_sources["prefetch_depth"], "config")
            self.assertEqual(args._option_sources["profile"], "config")
            args = parse_with_config(self.parser(), [
                "--config", str(path), "--slots", "1",
                "--gpu-budget", "8", "--prefetch-depth", "2",
            ])
            self.assertEqual((args.slots, args.prefetch_depth), (1, 2))
            self.assertEqual(args.gpu_budget, 8)
            self.assertEqual(args._option_sources["slots"], "cli")
            self.assertEqual(args._option_sources["gpu_pages"], "default")
            self.assertEqual(args._option_sources["gpu_budget"], "cli")

    def test_unknown_and_invalid_config_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for payload in ({"unknown": 1}, {"profile": "false"}):
                path.write_text(json.dumps(payload))
                with self.assertRaises(SystemExit):
                    parse_with_config(self.parser(), ["--config", str(path)])
        with self.assertRaises(SystemExit):
            parse_with_config(self.parser(), ["--checkpoint", "/model", "--sl", "3"])

    def test_chat_and_benchmark_accept_config_without_running_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"prefetch_depth": 1}))
            with mock.patch("sys.argv", ["chat", "--config", str(path)]):
                self.assertEqual(chat_llama31_70b_int8.parse_args().prefetch_depth, 1)
            path.write_text(json.dumps({
                "checkpoint": ["/models/tiny"], "output": "/tmp/benchmark.json",
                "prefetch_depth": 1,
            }))
            with mock.patch("sys.argv", ["benchmark", "--config", str(path)]):
                args = benchmark.parse_args()
            self.assertEqual(args.checkpoint, [Path("/models/tiny")])
            self.assertEqual(args.prefetch_depth, 1)

    def test_chat_zero_prefetch_uses_common_runtime_sync_mode(self):
        with mock.patch("sys.argv", ["chat", "--prefetch-depth", "0"]):
            self.assertEqual(chat_llama31_70b_int8.parse_args().prefetch_depth, 0)

    def test_old_and_new_host_store_names_share_destination(self):
        with mock.patch("sys.argv", [
            "run", "--checkpoint", "/not-loaded", "--host-store", "pinned_staging"
        ]):
            args = run_llama31.parse_args()
        self.assertEqual(args.weight_store, "pinned_staging")
        self.assertEqual(args._option_sources["weight_store"], "cli")
        with mock.patch("sys.argv", [
            "benchmark", "--checkpoint", "/not-loaded", "--output", "/tmp/out.json",
            "--host-store", "full_pinned",
        ]):
            self.assertEqual(benchmark.parse_args().weight_store, "full_pinned")

    def test_budget_and_unconnected_option_reject_before_checkpoint_loading(self):
        with mock.patch("sys.argv", [
            "run", "--checkpoint", "/not-loaded",
            "--gpu-resident-weight-budget", "-1MiB",
        ]), self.assertRaises(SystemExit):
            run_llama31.parse_args()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"matrix_tile_rows": 64}))
            with mock.patch("sys.argv", [
                "run", "--checkpoint", "/not-loaded", "--config", str(path)
            ]), self.assertRaises(SystemExit):
                run_llama31.parse_args()


if __name__ == "__main__":
    unittest.main()
