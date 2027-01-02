"""Module ownership and declaration controls for the default CPU matrix."""
from copy import deepcopy
from unittest import TestCase, main

from tools.run_cpu_matrix import CONFIG, DAILY, ROOT, daily_inventory, declared_ids, load, plan


class DailyCoverage(TestCase):
    def test_ordinary_matrix_registers_complete_modules(self):
        data = load(CONFIG)
        rows = list(plan(data, "cpu", "reference"))
        group, = [row for row in rows if row[0] == DAILY]
        manifest = daily_inventory(data)
        self.assertEqual(group, (DAILY, "reference", list(manifest)))
        self.assertTrue(all(item["ids"] for item in manifest.values()))
        self.assertIn("test_t08_session_phase", manifest)
        self.assertIn("test_t08_regression", manifest)
        for flow in ("tests.yml", "docker-contracts.yml"):
            text = (ROOT / ".github/workflows" / flow).read_text()
            self.assertIn("tools/run_cpu_matrix.py --inventory-only", text)

    def test_omissions_duplicates_and_filtered_methods_block(self):
        config = load(CONFIG)
        for condition in ("omit", "duplicate", "narrow", "environment"):
            with self.subTest(condition=condition):
                bad = deepcopy(config)
                group = bad["profiles"][DAILY]
                if condition == "omit":
                    group.remove("test_t08_session_phase")
                elif condition == "duplicate":
                    bad["profiles"]["basic"].append(group[0])
                elif condition == "narrow":
                    bad["method_allowlists"][DAILY] = {}
                else:
                    bad["hf_reference_profiles"].remove(DAILY)
                with self.assertRaises(ValueError):
                    list(plan(bad, "cpu", "reference"))

    def test_empty_or_shadowed_test_methods_block(self):
        method = "    def test_one(self): pass\n"
        self.assertEqual(declared_ids("test_unit", "class Owner:\n"+method, "source"),
                         ["tests.test_unit.Owner.test_one"])
        for body in ("", "class Owner: pass", "class Owner:\n"+2*method):
            with self.subTest(body=body), self.assertRaises(ValueError):
                declared_ids("test_unit", body, "source")


if __name__ == "__main__":
    main()
