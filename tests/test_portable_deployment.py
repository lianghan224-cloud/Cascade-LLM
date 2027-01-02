"""CPU/static deployment contracts; no image build, GPU probe or model launch."""
import ast
import json
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]


class PortableDeploymentTest(unittest.TestCase):
    def test_default_paths_have_one_canonical_definition(self):
        for alias, actual in [
            ("compose.yaml", "deployment/docker/docker-compose.yml"),
            ("docker/Dockerfile", "deployment/docker/Dockerfile"),
            ("requirements.lock", "deployment/docker/requirements.lock"),
        ]:
            self.assertEqual((ROOT / alias).resolve(), (ROOT / actual).resolve())

    def test_compose_has_single_uuid_and_offline_readonly_assets(self):
        service = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["cascade"]
        gpu = service["deploy"]["resources"]["reservations"]["devices"]
        self.assertEqual(len(gpu), 1)
        self.assertEqual(gpu[0]["device_ids"], ["${GPU_UUID:?Set authorized physical UUID}"])
        self.assertEqual(service["environment"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(service["network_mode"], "none")
        self.assertTrue(service["read_only"])
        self.assertEqual(service["tmpfs"], ["/tmp:size=2g,mode=1777"])
        self.assertTrue(any(x.endswith(":/datasets:ro") for x in service["volumes"]))

    def test_local_evidence_cannot_enter_the_image(self):
        patterns = (ROOT / ".dockerignore").read_text().splitlines()
        for required in [".git", ".venv", "reports", "real_results", "models", "datasets", ".codex"]:
            self.assertIn(required, patterns)

    def test_lock_has_concrete_versions_and_no_editable_source_url(self):
        lock = (ROOT / "requirements.lock").read_text()
        self.assertNotIn("${", lock)
        self.assertNotIn("-e ", lock)
        self.assertIn("torch==2.4.1+cu121", lock)
        self.assertIn("transformers==4.45.2", lock)

    def test_python_metadata_rejects_unsupported_interpreters(self):
        import re
        from packaging.specifiers import SpecifierSet
        metadata = (ROOT / "pyproject.toml").read_text()
        requirement = re.search(r'requires-python\s*=\s*"([^\"]+)"', metadata)[1]
        supported = SpecifierSet(requirement)
        self.assertNotIn("3.8", supported)
        self.assertNotIn("3.9", supported)
        self.assertIn("3.10", supported)

    def test_smoke_rejects_missing_nonfinite_and_mismatched_evidence(self):
        import copy
        from deployment.docker.smoke_contract import validate_smoke_report
        valid = {"generation": {"input_ids": [1], "generated_token_ids": [2, 3, 4, 5]},
                 "diagnostic_step_topk": [{"indices": [token], "values": [1.0]}
                                          for token in [2, 3, 4, 5]]}
        self.assertEqual(validate_smoke_report(valid), "BASE_MODEL_SMOKE_PASS_ONLY")
        bad = copy.deepcopy(valid)
        del bad["diagnostic_step_topk"]
        with self.assertRaises(ValueError):
            validate_smoke_report(bad)
        for value in [float("nan"), float("inf"), True]:
            bad = copy.deepcopy(valid)
            bad["diagnostic_step_topk"][0]["values"] = [value]
            with self.assertRaises(ValueError):
                validate_smoke_report(bad)
        bad = copy.deepcopy(valid)
        bad["generation"]["generated_token_ids"][0] = 1
        bad["diagnostic_step_topk"][0]["indices"] = [True]
        with self.assertRaises(ValueError):
            validate_smoke_report(bad)
        bad = copy.deepcopy(valid)
        bad["diagnostic_step_topk"][0]["indices"] = [99]
        with self.assertRaises(ValueError):
            validate_smoke_report(bad)

    def test_smoke_config_parses_without_model_or_device_access(self):
        import sys
        from unittest import mock
        from tools.run_llama31 import parse_args
        argv = ["run_llama31", "--config", str(ROOT / "configs/llama8b-smoke.json"),
                "--output", "/tmp/NOT_WRITTEN-smoke.json"]
        with mock.patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertEqual(args.kv_storage, "gpu")
        self.assertIs(args.experimental_dense_decode, False)
        self.assertEqual(args.top_k, 1)
        self.assertEqual(args.max_new_tokens, 4)
        self.assertEqual(args.weight_store, "pinned_staging")
        self.assertTrue(args.allow_kv_reference)

    def test_profile_modules_exist_and_have_no_duplicate_names(self):
        profiles = json.loads((ROOT / "tests/cpu_profiles.json").read_text())["profiles"]
        for modules in profiles.values():
            self.assertEqual(len(modules), len(set(modules)))
            for module in modules:
                self.assertTrue((ROOT / "tests" / (module + ".py")).is_file())

    def test_exact_cpu_retirement_profile_has_no_implicit_module_discovery(self):
        config = json.loads((ROOT / "tests/cpu_profiles.json").read_text())
        self.assertEqual(set(config["method_allowlists"]), {"kv_retirement", "alpha_service", "no_gpu_research", "backend_plan", "tiered_research", "native_runtime", "practical_native"})
        native = config["method_allowlists"]["native_runtime"]
        self.assertEqual(set(native), set(config["profiles"]["native_runtime"]))
        self.assertEqual({name: len(methods) for name, methods in native.items()}, {
            "test_native_kv_writer": 19, "test_native_dense_steps": 5,
            "test_native_dense_visibility": 5, "test_native_dense_widths": 3,
            "test_native_dense_head": 3, "test_native_trace": 5, "test_native_evidence": 7,
        })
        practical = config["method_allowlists"]["practical_native"]
        self.assertEqual(set(practical), set(config["profiles"]["practical_native"]))
        self.assertEqual({name: len(methods) for name, methods in practical.items()}, {
            "test_practical_bench": 7, "test_practical_campaign": 2,
            "test_practical_compute": 7, "test_practical_integration": 1,
            "test_practical_schedule": 4, "test_practical_score": 11,
            "test_ordinary_independent": 6,
            "test_paired_timings": 6,
            "test_practical_long_inputs": 5,
            "test_practical_slurm": 9,
            "test_service_quality": 6,
            "test_practical_resume": 9,
            "test_practical_launch": 20,
            "test_portable_identity": 9,
        })
        self.assertTrue(set(native).isdisjoint(practical))
        for name, methods in {**native, **practical}.items():
            # Verify the exact selectors without importing any test modules.
            syntax = ast.parse((ROOT / "tests" / f"{name}.py").read_text(encoding="utf-8"))
            actual = [f"{cls.name}.{fn.name}" for cls in syntax.body if isinstance(cls, ast.ClassDef)
                      for fn in cls.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and fn.name.startswith("test_")]
            self.assertCountEqual(actual, methods)
            self.assertEqual(len(set(methods)), len(methods))
            self.assertFalse(any("CUDATest." in method for method in methods))
        research = config["method_allowlists"]["no_gpu_research"]
        self.assertEqual(set(research), set(config["profiles"]["no_gpu_research"]))
        for methods in research.values():
            self.assertTrue(methods)
            self.assertEqual(len(methods), len(set(methods)))
            for method in methods:
                self.assertRegex(method, r"^[A-Za-z_][A-Za-z_0-9]*\.test_[A-Za-z_0-9]+$")
                self.assertNotIn("CUDATest.", method)
        alpha = config["method_allowlists"]["alpha_service"]
        self.assertEqual(set(alpha), set(config["profiles"]["alpha_service"]))
        self.assertNotIn("test_alpha_service_http", alpha)
        for methods in alpha.values():
            self.assertTrue(methods)
            self.assertEqual(len(methods), len(set(methods)))
            for method in methods:
                self.assertRegex(method, r"^[A-Za-z_][A-Za-z_0-9]*\.test_[A-Za-z_0-9]+$")
                self.assertNotIn("CUDATest.", method)
        selectors = config["method_allowlists"]["kv_retirement"]
        self.assertEqual(set(selectors), set(config["profiles"]["kv_retirement"]))
        all_methods = []
        for methods in selectors.values():
            self.assertTrue(methods)
            for method in methods:
                self.assertRegex(method, r"^[A-Za-z_][A-Za-z_0-9]*\.test_[A-Za-z_0-9]+$")
                self.assertNotIn("CUDATest.", method)
            all_methods.extend(methods)
        self.assertEqual(len(all_methods), 17)
        self.assertEqual(len(set(all_methods)), 17)
        # This CPU-only module is explicitly selected even though its profile
        # also contains mixed host and device modules.
        gather = "test_gather_sdpa_absolute_positions"
        source = (ROOT / "tests" / (gather + ".py")).read_bytes()
        declared = [f"{cls.name}.{method.name}"
                    for cls in ast.parse(source).body if isinstance(cls, ast.ClassDef)
                    for method in cls.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and method.name.startswith("test")]
        self.assertIn("GatherAbsolutePositionsTest.test_attention_metadata_does_not_coerce_scalars", declared)
        self.assertCountEqual(selectors[gather], declared)
        tiered = config["method_allowlists"]["tiered_research"]
        self.assertEqual(set(tiered), set(config["profiles"]["tiered_research"]))
        self.assertEqual({module: len(methods) for module, methods in tiered.items()},
                         {"test_tiered_dense_ragged_research": 9,
                          "test_tiered_group_independent": 8,
                          "test_kv_metrics": 14})
        all_tiered = []
        for methods in tiered.values():
            self.assertEqual(len(methods), len(set(methods)))
            for method in methods:
                self.assertRegex(method, r"^[A-Za-z_][A-Za-z_0-9]*\.test_[A-Za-z_0-9]+$")
                self.assertNotIn("CUDATest.", method)
                self.assertNotIn("test_real_cuda_completion_event", method)
            all_tiered.extend(methods)
        self.assertEqual(len(set(all_tiered)), 31)


if __name__ == "__main__":
    unittest.main()
