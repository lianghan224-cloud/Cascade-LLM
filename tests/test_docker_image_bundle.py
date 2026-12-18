"""Offline image transport receipts; Docker calls are test doubles, not a daemon."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
IMPORT = ROOT / "deployment/docker/import_image.sh"
REVISION = "a" * 40
TAG = "cascade-llm:offline-fixture"


class DockerImageBundleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "image.tar"
        self.config = json.dumps(
            {"config": {"Labels": {"org.opencontainers.image.revision": REVISION}}}
        ).encode()
        self.image_id = "sha256:" + hashlib.sha256(self.config).hexdigest()
        self.create_archive()
        (self.root / "image.tar.inspect.json").write_text(json.dumps([{
            "Id": self.image_id, "RepoTags": [TAG],
            "Config": {"Labels": {"org.opencontainers.image.revision": REVISION}},
        }]))
        (self.root / "cascade_quick.py").write_text("print('fixture')\n")
        (self.root / "import_image.sh").write_bytes(IMPORT.read_bytes())
        self.seal()

    def create_archive(self, duplicate=False):
        manifest = json.dumps([{"Config": "config.json", "RepoTags": [TAG]}]).encode()
        entries = [("manifest.json", manifest), ("config.json", self.config)]
        if duplicate:
            entries.append(("config.json", self.config))
        with tarfile.open(self.archive, "w") as bundle:
            for name, data in entries:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                bundle.addfile(info, BytesIO(data))

    def seal(self):
        names = ("image.tar", "image.tar.inspect.json", "cascade_quick.py", "import_image.sh")
        (self.root / "image.tar.sha256").write_text("".join(
            hashlib.sha256((self.root / name).read_bytes()).hexdigest() + "  " + name + "\n"
            for name in names))

    def run_import(self, *args, revision=REVISION, env=None):
        command = ["bash", str(IMPORT), *args, str(self.archive)]
        return subprocess.run(command, cwd=self.root, text=True, capture_output=True,
                              env={**os.environ, "CASCADE_EXPECT_REVISION": revision, **(env or {})},
                              timeout=10)

    def test_verify_only_accepts_sealed_bundle_without_docker(self):
        run = self.run_import("--verify-only")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.strip(), f"BUNDLE_OK {TAG} {self.image_id} {REVISION}")

    def test_refuses_missing_or_changed_files(self):
        (self.root / "cascade_quick.py").write_text("wrong bytes")
        run = self.run_import("--verify-only")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("checksum mismatch: cascade_quick.py", run.stderr)
        (self.root / "cascade_quick.py").unlink()
        self.assertNotEqual(self.run_import("--verify-only").returncode, 0)

    def test_resealed_metadata_still_rejects_wrong_revision_and_duplicate_config(self):
        run = self.run_import("--verify-only", revision="b" * 40)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("revision mismatch", run.stderr)
        self.create_archive(duplicate=True)
        self.seal()
        run = self.run_import("--verify-only")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("duplicate archive metadata", run.stderr)

    def test_destination_tag_conflict_never_reaches_load(self):
        fake = self.root / "docker"
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$DOCKER_RECORD"\n'
                        'test "$1 $2" = "image ls" || exit 99\n'
                        'printf "%s\\n" "sha256:conflicting"\n')
        fake.chmod(0o755)
        log = self.root / "calls"
        run = self.run_import(env={"PATH": str(self.root) + os.pathsep + os.environ["PATH"],
                                   "DOCKER_RECORD": str(log)})
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("Refusing to replace existing", run.stderr)
        self.assertEqual(log.read_text().splitlines(), [
            f"image ls --no-trunc --quiet {TAG}",
        ])
