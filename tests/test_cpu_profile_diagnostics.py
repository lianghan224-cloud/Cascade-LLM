"""The guard launcher reports useful failure detail without changing isolation."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from tools.run_cpu_profile import _report_failure


class CPUProfileDiagnosticsTest(unittest.TestCase):
    def test_unit_and_guard_failure_names_are_visible_with_bounded_log(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / "test_example").mkdir()
            (root / "test_example/result.json").write_text(json.dumps({
                "per_test": [{"status": "PASS", "id": "silent_success"},
                             {"status": "FAIL", "id": "Example.test_fails"}],
                "guard_violations": [{"test_id": "Example.test_fails", "boundary": "fixture"}],
            }))
            (root / "test_example.stderr").write_bytes(b"OLD_LOG_PAYLOAD" + b"x" * 13000 + b"trace-end\n")
            output = StringIO()
            with redirect_stderr(output):
                _report_failure(root, "test_example", 1, False)
            rendered = output.getvalue()
        self.assertIn("FAIL: Example.test_fails", rendered)
        self.assertIn("guard: fixture", rendered)
        self.assertIn("trace-end", rendered)
        self.assertNotIn("silent_success", rendered)
        self.assertNotIn("OLD_LOG_PAYLOAD", rendered)

    def test_timeout_without_receipt_still_names_module(self):
        with tempfile.TemporaryDirectory() as path:
            output = StringIO()
            with redirect_stderr(output):
                _report_failure(Path(path), "test_lost", 124, True)
        self.assertIn("test_lost: exit 124 (timeout)", output.getvalue())
