"""JSON defaults and explicit CLI precedence."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest

from layer_streaming.config_cli import parse_with_config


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
            args = parse_with_config(self.parser(), [
                "--config", str(path), "--slots", "1",
                "--gpu-budget", "8", "--prefetch-depth", "2",
            ])
            self.assertEqual((args.slots, args.prefetch_depth), (1, 2))
            self.assertEqual(args.gpu_budget, 8)

    def test_unknown_and_invalid_config_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for payload in ({"unknown": 1}, {"profile": "false"}):
                path.write_text(json.dumps(payload))
                with self.assertRaises(SystemExit):
                    parse_with_config(self.parser(), ["--config", str(path)])


if __name__ == "__main__":
    unittest.main()
