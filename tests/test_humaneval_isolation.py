"""HumanEval execution requires a bounded container command."""

import unittest
from unittest.mock import patch

from tools.score_humaneval_isolated import container_command, score_one


class HumanEvalIsolationTest(unittest.TestCase):
    def test_missing_runtime_never_executes_host_code(self):
        sample = {"prompt": "def f():\n", "test": "def check(f): assert f() == 1",
                  "entry_point": "f"}
        with patch("tools.score_humaneval_isolated.shutil.which", return_value=None), \
             patch("tools.score_humaneval_isolated.subprocess.run") as run:
            self.assertEqual(score_one(sample, "    return 1\n", runtime="podman",
                                       image="python-local", timeout=3)["status"],
                             "blocked_isolation_runtime_missing")
            run.assert_not_called()

    def test_container_limits_are_explicit(self):
        command = container_command("podman", "python-local", "/tmp/case.py",
                                    "/tmp/container.cid")
        for option in ("--pull=never", "--network=none", "--memory=256m",
                       "--pids-limit=64", "--read-only", "--cap-drop=ALL",
                       "--security-opt=no-new-privileges"):
            self.assertIn(option, command)
        self.assertEqual(command[-4:], ["python", "-I", "-S", "/case.py"])


if __name__ == "__main__":
    unittest.main()
