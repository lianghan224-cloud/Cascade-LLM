"""Failure diagnostics must not alter process supervision or publish local logs."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import run_cpu_profile as runner


class CPUProfileDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "test_example"
        self.folder.mkdir()
        self.receipt = self.folder / "result.json"
        self.stderr = self.root / "test_example.stderr"

    def render(self, code=1, timeout=False):
        stream = StringIO()
        with redirect_stderr(stream):
            runner._report_failure(self.root, "test_example", code, timeout, pid=21)
        return stream.getvalue()

    def test_unit_and_guard_failure_names_are_visible_with_bounded_log(self):
        self.receipt.write_text(json.dumps({
            "per_test": [{"status": "PASS", "id": "silent_success"},
                         {"status": "FAIL", "id": "Example.test_fails", "traceback": "restricted"}],
            "guard_violations": [{"test_id": "Example.test_fails", "boundary": "getaddrinfo"}],
        }))
        self.stderr.write_bytes(b"ValueError: too old\n" + b"x" * 13000 +
                                b"\nAuthorization: restricted\nAssertionError: restricted\n")
        rendered = self.render()
        self.assertIn("FAIL: Example.test_fails", rendered)
        self.assertIn("guard: getaddrinfo [Example.test_fails]", rendered)
        self.assertIn("stderr: AssertionError", rendered)
        self.assertNotIn("silent_success", rendered)
        self.assertNotIn("ValueError", rendered)
        self.assertNotIn("restricted", rendered)

    def test_timeout_without_receipt_still_names_module(self):
        self.stderr.write_bytes(b"test_last (tests.test_example.Case) ... ")
        rendered = self.render(124, True)
        self.assertIn("test_example: exit 124 (timeout)", rendered)
        self.assertIn("missing or unreadable result.json", rendered)
        self.assertIn("tests.test_example.Case.test_last", rendered)

    def test_foreign_or_incomplete_output_does_not_break_reporting(self):
        self.stderr.write_bytes(b"RuntimeError: /restricted/path\n" * 2000)
        for data in (b"\xff", b"[", b"[]", b'{"module":"other","per_test":[{"id":"restricted"}]}',
                     b'{"pid":12,"per_test":[{"id":"restricted"}]}',
                     b'{"per_test":[null,{"status":[],"id":"restricted!"}],'
                     b'"guard_violations":[2,{"boundary":"ctypes.dlopen/restricted"}]}'):
            with self.subTest(length=len(data)):
                self.receipt.write_bytes(data)
                text = self.render(-15)
                self.assertIn("test_example: exit -15", text)
                self.assertIn("RuntimeError", text)
                self.assertNotIn("restricted", text)
                self.assertLess(len(text), 1024)

    def test_supervision_retains_exit_and_skips_only_after_timeout(self):
        class Child:
            def __init__(self, argv, **kwargs):
                self.pid = 21
                self.module = argv[2]
                self.killed = False

            def wait(self, timeout=None):
                if self.module == "test_blocked" and not self.killed:
                    raise subprocess.TimeoutExpired(self.module, timeout)
                return {"test_ok": 0, "test_bad": 7, "test_blocked": -9}[self.module]

            def kill(self):
                self.killed = True

        for bad in (False, True):
            with self.subTest(failure=bad):
                names = ["test_ok"] + (["test_bad", "test_blocked", "test_never"] if bad else [])
                out = self.root / ("bad" if bad else "clean")
                stream = StringIO()
                with redirect_stderr(stream), patch.object(subprocess, "Popen", Child):
                    self.assertEqual(runner.run_modules(self.root, out, names, {}), int(bad))
                logs = json.loads((out / "commands.json").read_bytes())
                self.assertEqual([row["exit_code"] for row in logs], [0, 7, 124] if bad else [0])
                self.assertNotIn("test_ok", stream.getvalue())
                if bad:
                    self.assertTrue(logs[-1]["timeout"])
                    self.assertEqual(logs[-1]["termination_exit_code"], -9)
                    self.assertIn("test_bad: exit 7", stream.getvalue())
                    self.assertIn("test_blocked: exit 124 (timeout)", stream.getvalue())
                else:
                    self.assertEqual(stream.getvalue(), "")
