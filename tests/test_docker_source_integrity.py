"""Local artifact guard checks: no Docker service, model, network or GPU required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from deployment.docker import source_integrity as integrity

ROOT = Path(__file__).resolve().parents[1]


class DockerSourceIntegrityTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.home = Path(scratch.name)
        self.root = self.home / "context"
        self.root.mkdir()
        self.put("README.md", "source\n")
        self.put("deployment/docker/Dockerfile", "FROM scratch\n")
        self.put("deployment/docker/build.sh", "#!/usr/bin/env bash\n").chmod(0o755)
        self.put("layer_streaming/attention/paged/native_flash_sdpa.py", "FLAG = 1\n")
        self.put("tests/test_native_flash_sdpa_decode.py", "EXPECTED = 1\n")
        alias = self.root / "docker/Dockerfile"
        alias.parent.mkdir()
        alias.symlink_to("../deployment/docker/Dockerfile")
        self.generate()

    def put(self, name, value):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
        return p

    def generate(self):
        for name, data in integrity.state(self.root).items():
            (self.root / name).write_bytes(data)

    def rejected(self, text, **kwargs):
        with self.assertRaisesRegex(integrity.ContractError, text):
            integrity.verify(self.root, **kwargs)

    def test_internal_alias_and_reproducible_manifests(self):
        frozen = integrity.verify(self.root, strict="context")
        self.assertIn(b"docker/Dockerfile", frozen["SOURCE_SHA256SUMS"])
        self.assertIn(b"../deployment/docker/Dockerfile", frozen[integrity.LAYOUT])
        self.assertEqual(frozen, integrity.state(self.root))

    def test_changed_existing_source_is_rejected(self):
        self.put("layer_streaming/attention/paged/native_flash_sdpa.py", "FLAG = 2\n")
        self.rejected("digest mismatch.*native_flash_sdpa.py")

    def test_unlisted_source_and_test_are_rejected(self):
        self.put("tools/qwen_single_cuda_service.py", "FLAG = 2\n")
        self.put("tests/test_native_profile_admission.py", "FLAG = 2\n")
        self.rejected("unlisted file: tools/qwen")
        self.rejected("unlisted file: tests/test_native_profile")

    def test_old_manifest_omitting_existing_path_is_rejected(self):
        p = self.root / "SOURCE_SHA256SUMS"
        p.write_text("".join(l + "\n" for l in p.read_text().splitlines() if "native_flash" not in l))
        self.rejected("unlisted file: layer_streaming/.*native_flash")

    def test_missing_file_and_missing_layout_are_rejected(self):
        (self.root / "tests/test_native_flash_sdpa_decode.py").unlink()
        self.put("tests/test_other.py", "FLAG = 0\n")
        self.rejected("listed file missing: tests/test_native_flash")
        (self.root / integrity.LAYOUT).unlink()
        self.rejected("invalid source manifest: DOCKER_SOURCE_LAYOUT")

    def test_cross_scope_and_duplicate_paths_rejected(self):
        p = self.root / "SOURCE_SHA256SUMS"
        frozen = p.read_text()
        p.write_text(frozen + frozen)
        self.rejected("duplicate or wrong inventory owner")
        p.write_text(frozen + (self.root / "TEST_SHA256SUMS").read_text())
        self.rejected("duplicate or wrong inventory owner")

    def test_link_escape_and_symlink_directory_are_rejected(self):
        alias = self.root / "docker/Dockerfile"
        outside = self.home / "other"
        outside.write_text("outside\n")
        alias.unlink()
        alias.symlink_to("../../other")
        self.rejected("escapes source root")
        alias.unlink()
        alias.symlink_to("../deployment/docker")
        self.rejected("directory symlink is not allowed")

    def test_source_mode_and_alias_target_are_integrity_data(self):
        (self.root / "deployment/docker/build.sh").chmod(0o644)
        self.rejected("path type/target/mode mismatch")
        (self.root / "deployment/docker/build.sh").chmod(0o755)
        alias = self.root / "docker/Dockerfile"
        alias.unlink()
        self.put("deployment/docker/alternate", "FROM scratch\n")
        alias.symlink_to("../deployment/docker/alternate")
        self.rejected("path type/target/mode mismatch")

    def test_strict_context_rejects_non_source_and_cache(self):
        outside = self.put("task-notes.txt", "never shipped\n")
        self.rejected("unexpected entry.*task-notes", strict="context")
        outside.unlink()
        self.put("tests/__pycache__/temp.pyc", "never shipped\n")
        self.rejected("unexpected build/cache path", strict="context")

    def test_runtime_attestation_rejects_reseal_even_when_hashes_agree(self):
        stamp = self.home / "stamp.json"
        stamp.write_bytes(integrity._attestation(integrity.verify(self.root, strict="context")))
        self.put("venv/installed-output", "generated runtime tree\n")
        integrity.verify(self.root, strict="runtime", stamp=stamp)
        self.put("README.md", "changed but rehashed\n")
        self.generate()
        integrity.verify(self.root)
        self.rejected("do not match build attestation", strict="runtime", stamp=stamp)

    def test_product_inventory_has_native_and_qwen_sources_and_regressions(self):
        sealed = integrity.verify(ROOT)
        for path in (b"layer_streaming/attention/paged/native_flash_sdpa.py",
                     b"tools/qwen_single_cuda_service.py"):
            self.assertIn(path, sealed["SOURCE_SHA256SUMS"])
        for path in (b"tests/test_native_profile_admission.py",
                     b"tests/test_qwen_single_cuda_service.py"):
            self.assertIn(path, sealed["TEST_SHA256SUMS"])

    @unittest.skipUnless(os.name == "posix", "POSIX Docker shell wrapper")
    def test_invalid_checkout_fails_before_docker_call(self):
        original = (ROOT / "deployment/docker/build.sh").read_text()
        wrapper = self.put("deployment/docker/build.sh", original)
        self.put("deployment/docker/source_integrity.py",
                 (ROOT / "deployment/docker/source_integrity.py").read_text())
        self.generate()
        marker = self.home / "docker-invoked"
        docker = self.home / "docker"
        docker.write_text("#!/bin/sh\n: > \"$DOCKER_MARKER\"\n")
        docker.chmod(0o755)
        (self.home / "python3").symlink_to(sys.executable)
        self.put("README.md", "changed\n")
        env = dict(os.environ, PATH=str(self.home) + os.pathsep + os.environ["PATH"],
                   DOCKER_MARKER=str(marker), CUDA_VISIBLE_DEVICES="-1")
        proc = subprocess.run(["bash", str(wrapper)], env=env, text=True, capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("digest mismatch: README.md", proc.stderr)
        self.assertFalse(marker.exists())

    def test_optimized_python_rejected_before_gpu_preflight(self):
        proc = subprocess.run([sys.executable, "-O", str(ROOT / "deployment/docker/target_preflight.py")],
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"),
                              text=True, capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("optimized Python disables required GPU preflight checks", proc.stderr)

    def test_raw_builder_and_all_entrypoints_share_guards(self):
        dockerfile = (ROOT / "deployment/docker/Dockerfile").read_text()
        self.assertLess(dockerfile.index("attest \\"), dockerfile.index("pip install"))
        self.assertIn("--strict context --out", dockerfile)
        self.assertIn("--strict runtime --stamp", dockerfile)
        runtime = dockerfile.split(" AS runtime\n", 1)[1]
        self.assertLess(runtime.index("chmod -R a+rX,a-w /opt/cascade"), runtime.index("USER cascade"))
        self.assertIn("install -m 0555 deployment/docker/source_integrity.py", dockerfile)
        entry = (ROOT / "deployment/docker/entrypoint.sh").read_text()
        self.assertLess(entry.index("--strict runtime --stamp"), entry.index("case "))
        health = (ROOT / "docker/healthcheck.sh").read_text()
        self.assertIn("/usr/local/bin/cascade-entrypoint doctor", health)
        self.assertIn("--require-cuda", health)


if __name__ == "__main__":
    unittest.main()
