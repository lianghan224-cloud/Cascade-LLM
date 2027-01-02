"""Run every selected module once, including the independent HF environment."""
import ast
from collections import Counter
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.run_cpu_matrix import CONFIG, ROOT, load, plan, sha, verify_environments, verify_profile, verify_record
from tools.run_cpu_loopback import expected_ids
from tests.run_isolated_cpu import boundary, profile_ids


class CPUProfileMatrix(unittest.TestCase):
    def test_dense_cpu_inventory_covers_frozen_ids_and_new_declarations_exactly_once(self):
        frozen = ROOT / "tests/fixtures/t06_cpu_ids.txt"
        self.assertEqual(sha(frozen), "8e287a8a361512a4fff1e41858133c6baefb796b7802c3df709f0fbfc2eb29d0")
        ids = frozen.read_text().splitlines()
        self.assertEqual(len(ids), 523)
        self.assertEqual(len(set(ids)), 523)
        modules = {item.split(".")[1] for item in ids}
        modules.update(p.stem for p in (ROOT / "tests").glob("test_t07*.py"))
        modules.add("test_cpu_matrix")
        required = []
        declared = {}
        for module in sorted(modules):
            tree = ast.parse((ROOT / "tests" / (module + ".py")).read_bytes())
            names = [f"{cls.name}.{method.name}" for cls in tree.body if isinstance(cls, ast.ClassDef)
                     for method in cls.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and method.name.startswith("test")]
            self.assertTrue(names, module)
            self.assertEqual(len(set(names)), len(names), module)
            declared[module] = names
            required.extend(f"tests.{module}.{name}" for name in names)
        self.assertTrue(set(ids) <= set(required), sorted(set(ids) - set(required)))
        config = load(CONFIG)
        selected = []
        for profile, interpreter, group in plan(config, "ordinary", "reference"):
            if profile == "dense_controls":
                self.assertEqual(interpreter, "reference")
            for module in group:
                if module in modules:
                    methods = config["method_allowlists"].get(profile, {}).get(module, declared[module])
                    selected.extend(f"tests.{module}.{name}" for name in methods)
        selected.extend(ident for ident in expected_ids(config) if ident.split(".")[1] in modules)
        self.assertEqual(set(config["isolated_cpu"]), {"mixed_loopback", "mocked_loader"})
        for profile in config["isolated_cpu"]:
            selected.extend(profile_ids(config, profile))
        self.assertEqual(Counter(required), Counter(selected))
        workflow = (ROOT / ".github/workflows/tests.yml").read_text()
        self.assertIn("for profile in mixed_loopback mocked_loader", workflow)
        self.assertIn('tests/run_isolated_cpu.py --profile "$profile"', workflow)

    def test_isolated_boundaries_reject_extra_methods_external_hosts_and_real_loader(self):
        config = load(CONFIG)
        for profile, size in (("mixed_loopback", 6), ("mocked_loader", 1)):
            self.assertEqual(len(profile_ids(config, profile)), size)
            for change in ("missing", "extra", "repeated", "unreviewed"):
                modified = copy.deepcopy(config)
                scope = modified["isolated_cpu"][profile]
                methods = next(iter(scope["methods"].values()))
                if change == "missing":
                    methods.pop()
                elif change == "extra":
                    methods.append("Unknown.test_new")
                elif change == "repeated":
                    methods.append(methods[0])
                else:
                    scope["reason"] = ""
                with self.subTest(profile=profile, change=change), self.assertRaises(ValueError):
                    profile_ids(modified, profile)
            for event, args in (("socket.bind", (None, ("0.0.0.0", 0))),
                                ("socket.connect", (None, ("192.0.2.1", 1))),
                                ("socket.getaddrinfo", ("example.invalid",)),
                                ("subprocess.Popen", ()), ("ctypes.dlopen", ("libnvrtc.so.12",)),
                                ("ctypes.dlopen", ("libcuda.so.1",)), ("open", ("/dev/nvidia0",))):
                self.assertTrue(boundary(profile, event, args))
            permitted = boundary(profile, "socket.connect", (None, ("127.0.0.1", 1))) is None
            self.assertEqual(permitted, profile == "mixed_loopback")

    def test_loopback_is_separate_and_includes_every_declared_test(self):
        config = load(CONFIG)
        ids = expected_ids(config)
        declared = config["loopback"]
        self.assertEqual(len(ids), sum(len(methods) for methods in declared.values()))
        for source in (ROOT / "tests").glob("test_*_loopback.py"):
            self.assertIn(source.stem, declared)
            bad = copy.deepcopy(config)
            del bad["loopback"][source.stem]
            with self.subTest(omitted=source.stem), self.assertRaisesRegex(ValueError, source.stem):
                expected_ids(bad)
        self.assertIn("tools/run_cpu_loopback.py --output",
                      (ROOT / ".github/workflows/tests.yml").read_text())
        module = next(iter(config["loopback"]))
        for change in ("overlap", "duplicate", "empty"):
            bad = copy.deepcopy(config)
            if change == "overlap":
                bad["profiles"]["basic"].append(module)
            elif change == "duplicate":
                bad["loopback"][module] *= 2
            else:
                bad["loopback"][module] = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                expected_ids(bad)

    def test_loopback_full_discovery_requires_complete_success_and_guard(self):
        methods = load(CONFIG)["loopback"]
        module = next(name for name, items in methods.items() if len(items) > 1)
        ids = [f"tests.{module}.{method}" for method in methods[module]]
        source = ROOT / "tests" / (module + ".py")
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / module
            path.mkdir()
            trace = path / "production-calls.json"
            trace.write_text("{}")
            argv = ["python", str(ROOT / "tools/run_cpu_file.py"), module, "--out", str(path), "--loopback"]
            cmd = dict(module=module, cwd=str(ROOT), pid=34, exit_code=0, timeout=False, argv=argv)
            row = dict(module=module, test_sha256=sha(source), pid=34, cwd=str(ROOT), argv=argv[1:],
                       python="python", module_file=str(source), test_file=str(source),
                       source_file=str(ROOT / "layer_streaming/__init__.py"), status="PASS",
                       test_ids=ids, tests_run=len(ids), per_test=[dict(id=x, status="PASS") for x in ids],
                       guard_violations=[], loopback_only=True, failures=0, errors=0, skipped=0,
                       expected_failures=0, unexpected_successes=0,
                       production_call_trace=dict(sha256=sha(trace), truncated=False))

            def check(commands, result):
                (path / "result.json").write_text(json.dumps(result))
                (root / "commands.json").write_text(json.dumps(commands))
                return verify_profile(root, [module], methods, "python", loopback=True)

            self.assertEqual(check([cmd], row), ids)
            for bad in ([], [cmd, cmd], [dict(cmd, timeout=True)], [dict(cmd, exit_code=1)],
                        [dict(cmd, argv=argv[:-1])]):
                with self.subTest(commands=bad), self.assertRaises(ValueError):
                    check(bad, row)
            for change in (dict(test_ids=ids[:1], tests_run=1, per_test=row["per_test"][:1]),
                           dict(test_ids=ids[:1]*2), dict(test_ids=ids[::-1]), dict(skipped=1),
                           dict(primary_error={}), dict(errors=1), dict(guard_violations=[{}]),
                           dict(loopback_only=False), dict(per_test=[])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    check([cmd], dict(row, **change))

    def test_plan_follows_profile_table_and_resolves_oracle_interpreter(self):
        config = load(CONFIG)
        selected = {name: (exe, modules) for name, exe, modules in plan(config, "cpu", "reference")}
        self.assertEqual({k: v[1] for k, v in selected.items()}, config["profiles"])
        self.assertEqual({name for name, (exe, _) in selected.items() if exe == "reference"},
                         set(config["hf_reference_profiles"]))
        self.assertIn("test_hf_prefill_partition_probe", selected["backend_plan"][1])
        self.assertEqual(selected["backend_plan"][0], "reference")
        self.assertEqual(selected["hf_reference"][0], "reference")
        self.assertIn("test_native_trace", selected["native_runtime"][1])
        self.assertEqual(selected["native_runtime"][0], "reference")
        self.assertEqual(selected["practical_native"][0], "cpu")
        for name in ("native_runtime", "practical_native"):
            self.assertEqual(set(selected[name][1]), set(config["method_allowlists"][name]))
        flow = (ROOT / ".github/workflows/tests.yml").read_text()
        self.assertIn("tools/run_cpu_matrix.py --reference-python", flow)
        self.assertIn("requirements/cpu-hf-reference.lock", flow)
        self.assertNotIn("tools/run_cpu_profile.py --profile", flow)

    def test_invalid_selection_cannot_silently_omit_or_repeat_files(self):
        config = load(CONFIG)
        bad = copy.deepcopy(config)
        bad["profiles"]["another"] = config["profiles"]["basic"][:1]
        with self.assertRaises(ValueError):
            list(plan(bad, "python", "other"))
        for value in ([], ["unknown"], ["backend_plan", "backend_plan"]):
            with self.subTest(profiles=value), self.assertRaises(ValueError):
                list(plan(dict(config, hf_reference_profiles=value), "python", "other"))
        bad = copy.deepcopy(config)
        bad["method_allowlists"]["practical_native"].popitem()
        with self.assertRaises(ValueError):
            list(plan(bad, "python", "other"))

    def test_command_and_guard_must_agree_with_exact_profile_selection(self):
        name = "test_cpu_matrix"
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / name
            output.mkdir()
            trace = output / "production-calls.json"
            trace.write_text("{}")
            source = ROOT / "tests" / (name + ".py")
            method = "CPUProfileMatrix.test_missing_guard_result_or_changed_selector_fails"
            token = "tests." + name + "." + method
            argv = ["python", str(ROOT / "tools/run_cpu_file.py"), name,
                    "--out", str(output), "--method", method]
            command = dict(module=name, cwd=str(ROOT), pid=842, exit_code=0, timeout=False, argv=argv)
            row = dict(module=name, test_sha256=sha(source), pid=842, cwd=str(ROOT), argv=argv[1:],
                       python="python", module_file=str(source), test_file=str(source),
                       source_file=str(ROOT / "layer_streaming/__init__.py"), status="PASS",
                       test_ids=[token], tests_run=1, per_test=[dict(id=token, status="PASS")],
                       guard_violations=[], failures=0, errors=0, skipped=0, expected_failures=0,
                       unexpected_successes=0, production_call_trace=dict(sha256=sha(trace), truncated=False))
            (output / "result.json").write_text(json.dumps(row))
            path = root / "commands.json"
            path.write_text(json.dumps([command]))
            self.assertEqual(verify_profile(root,[name],{name:[method]},"python"), [token])
            with self.assertRaisesRegex(ValueError, "method filter"):
                verify_profile(root, [name], {}, "python")
            path.write_text(json.dumps([dict(command, argv=argv[:-2])]))
            with self.assertRaisesRegex(ValueError, "method filter"):
                verify_profile(root, [name], {}, "python")

    def test_environment_identity_and_package_pins(self):
        with self.assertRaisesRegex(ValueError, "reference interpreter"):
            list(plan(load(CONFIG), "python", "python"))
        default = dict(prefix="/tmp/ordinary", packages={"transformers":"4.45.2","torch":"2.4.1+cpu"})
        reference = dict(prefix="/tmp/oracle", packages={"transformers":"4.51.3","torch":"2.4.1+cpu",
                         "huggingface-hub":"0.30.2","tokenizers":"0.21.4","numpy":"1.26.4"})
        verify_environments(default, reference)
        with self.assertRaisesRegex(ValueError, "own environment"):
            verify_environments(default, dict(reference, prefix=default["prefix"]))
        for key in reference["packages"]:
            altered = dict(reference["packages"], **{key:"wrong"})
            with self.subTest(package=key), self.assertRaises(ValueError):
                verify_environments(default, dict(reference, packages=altered))

    def test_missing_guard_result_or_changed_selector_fails(self):
        with TemporaryDirectory() as root:
            f = Path(root) / "fixture"
            f.write_bytes(b"test")
            name = "tests.test_one.Example.test_a"
            good = dict(module="test_one", test_sha256=sha(f), status="PASS", test_ids=[name],
                        tests_run=1, per_test=[dict(id=name, status="PASS")], guard_violations=[],
                        failures=0, errors=0, skipped=0, expected_failures=0, unexpected_successes=0,
                        production_call_trace=dict(sha256=sha(f), truncated=False))
            def check(row, methods=None):
                return verify_record(row, "test_one", methods, f, f)
            self.assertEqual(check(good, ["Example.test_a"]), [name])
            for changes in (dict(test_ids=[name]*2, tests_run=2), dict(per_test=[]),
                            dict(skipped=1), dict(guard_violations=[{}]), dict(tests_run=0),
                            dict(test_ids=["tests.test_other.Example.test_a"]),
                            dict(production_call_trace=dict(sha256=sha(f), truncated=True)),
                            dict(test_sha256="f"*64)):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    check(dict(good, **changes))
            with self.assertRaises(ValueError):
                check(good, ["Example.test_different"])
            f.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check(good)
