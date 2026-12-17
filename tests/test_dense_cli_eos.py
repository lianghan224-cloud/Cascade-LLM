import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from layer_streaming import GenerationSession, SamplingConfig
from tests.test_generation_session import FakeExecutor, FakeModelRuntime
from tools.run_llama31 import checkpoint_eos_ids, dense_stop_reason, parse_args, remaining_decode_steps


class DenseCliEosTests(unittest.TestCase):
    def test_opt_in(self):
        args = ["run", "--checkpoint", "."]
        for suffix in ([], ["--stop-on-eos"]):
            with patch.object(sys, "argv", args + suffix):
                self.assertEqual(parse_args().stop_on_eos, bool(suffix))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                checkpoint_eos_ids(root, 10)
            for value in (None, True, [], -1, 10, 1.5, "2", [5, False], 0, [5, 6, 5]):
                (root / "generation_config.json").write_text(
                    json.dumps({"eos_token_id": value}), encoding="utf-8")
                if value == [5, 6, 5]:
                    self.assertEqual(checkpoint_eos_ids(root, 10), (5, 6))
                elif type(value) is int and value == 0:
                    self.assertEqual(checkpoint_eos_ids(root, 10), (0,))
                else:
                    with self.assertRaises(SystemExit):
                        checkpoint_eos_ids(root, 10)

    def test_terminal_token_counted_once(self):
        for ids, expected in [((5,), [5]), ((9, 6), [5, 6]), ((7,), [5, 6, 7]),
                              ((), [5, 6, 7]), ((8,), [5, 6, 7])]:
            runtime = FakeModelRuntime()
            session = GenerationSession(
                FakeExecutor(), runtime, SamplingConfig(top_k=1, max_new_tokens=3),
                eos_token_ids=ids,
            )
            session.prefill(torch.tensor([[1, 3]]))
            output = [session.decode_one().item()]
            for _ in remaining_decode_steps(session, 3):
                output.append(session.decode_one().item())
            self.assertEqual(output, expected)
            self.assertEqual(runtime.run_calls, len(output))
            self.assertEqual(session.finish_reason,
                             "eos_token" if output[-1] in ids else None)
            reason = dense_stop_reason(session)
            session.close()
            self.assertEqual(reason, "eos" if output[-1] in ids else "length")
            with self.assertRaises(RuntimeError):
                dense_stop_reason(session)
