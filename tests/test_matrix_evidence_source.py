"""Report provenance must not promote historical evidence or alter schema v1."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import generate_kv_capability_matrix as matrix


class MatrixEvidenceSourceTest(unittest.TestCase):
    def test_missing_present_and_test_source_are_not_run_receipts(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            (base / "reports").mkdir()
            (base / "tests").mkdir()
            (base / "reports" / "existing.json").write_text("{}")
            (base / "tests" / "test_example.py").write_text("# fixture")
            report = {"git_revision": "source-head-example", "entries": [{
                "capability": "fixture", "state": "CUDA_SMOKE", "blockers": [],
                "evidence": ["reports/missing.json", "reports/existing.json",
                             "tests/test_example.py"],
            }]}
            original = json.dumps(report, sort_keys=True)
            md = matrix.render_markdown(report, evidence_root=base)
            self.assertIn("`reports/missing.json`: ABSENT_FROM_CHECKOUT", md)
            self.assertIn("`reports/existing.json`: FILE_PRESENT_NOT_VERIFIED", md)
            self.assertIn("`tests/test_example.py`: TEST_SOURCE_PRESENT_NOT_RUN", md)
            self.assertIn("Generator Git HEAD: `source-head-example`", md)
            self.assertIn("| UNKNOWN |", md)
            self.assertEqual(json.dumps(report, sort_keys=True), original)

    def test_legacy_report_keys_and_serialized_entries_are_unchanged(self):
        with patch.object(matrix, "_git_revision", return_value="generation-only"):
            report = matrix.build_report()
        self.assertEqual(set(report), {"schema_version", "generated_at", "git_revision",
                                      "vocabulary", "qualification_ready_is_qualified", "entries"})
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["entries"], [i.as_dict() for i in matrix.dense_kv_capability_matrix()])
        self.assertIn("QUALIFIED", report["vocabulary"])


if __name__ == "__main__":
    unittest.main()
