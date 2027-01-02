"""Offline transport tests. Only local command doubles are on the child PATH."""
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


HERE = Path(__file__).resolve().parents[1] / "deployment/docker"
REVISION = "a" * 40
TAG = "cascade-llm:offline-fixture"
REV = "org.opencontainers.image.revision"
VER = "org.opencontainers.image.version"
LABELS = {REV: REVISION, VER: "0.1.0"}
FILES = ("image.tar", "image.tar.inspect.json", "cascade_quick.py", "import_image.sh")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj).encode()


def pack(entries):
    stream = BytesIO()
    with tarfile.open(mode="w", fileobj=stream) as output:
        for name, data in entries:
            item = tarfile.TarInfo(name)
            item.size = len(data)
            output.addfile(item, BytesIO(data))
    return stream.getvalue()


def fake_command():
    root = Path(os.environ["FIXTURE"])
    state = root / "tag"
    fail = os.environ.get("FAIL")
    tool, *args = sys.argv[1:]
    if tool == "git":
        assert args.pop(0) == "--no-optional-locks"
        if args == ["rev-parse", "--show-toplevel"]:
            print(Path.cwd())
        elif args == ["rev-parse", "--verify", "HEAD"]:
            print(REVISION)
        elif args[0] == "status":
            if fail == "dirty":
                print("?? local")
        elif args[0] == "archive":
            assert args[-1] == REVISION
            with tarfile.open(args[2].split("=", 1)[1], "w") as dst:
                for child in Path.cwd().iterdir():
                    dst.add(child, child.name)
        else:
            raise ValueError(args)
        return

    with (root / "log").open("a") as log:
        print(json.dumps(args), file=log)
    fixture = root / "bundle"
    meta = json.loads((fixture / "image.tar.inspect.json").read_bytes())[0]
    ident = meta["Id"]
    if args[:2] == ["context", "inspect"]:
        print("tcp://invalid")
    elif args[0] == "info":
        print("test")
    elif args[:2] == ["image", "ls"]:
        if fail == "ls":
            sys.exit(3)
        print(state.read_text() if state.exists() else "")
    elif args[:2] == ["image", "load"]:
        # No untrusted archive tag ever reaches the importer, even for OCI input.
        with tarfile.open(fileobj=BytesIO(sys.stdin.buffer.read())) as stream:
            entry, = json.load(stream.extractfile("manifest.json"))
            assert entry["RepoTags"] == []
            assert set(stream.getnames()) == {"manifest.json", entry["Config"], *entry["Layers"]}
            assert "sha256:" + sha(stream.extractfile(entry["Config"]).read()) == ident
            assert entry["Layers"] and all(stream.getmember(k).size for k in entry["Layers"])
        if fail == "race":
            state.write_text("sha256:other")
        if fail == "load":
            sys.exit(33)
    elif args[:2] == ["image", "inspect"]:
        if "--format" in args:
            assert args[-1] == ident or (args[-1] == TAG and state.read_text() == ident)
            print(ident, "bad" if fail == "identity" else REVISION)
        else:
            print(json.dumps([meta]))
    elif args[:2] == ["image", "tag"]:
        assert args[2:] == [ident, TAG]
        with state.open("x") as output:
            output.write(ident)
    elif args[0] == "run":
        assert all(k in args for k in ("--pull=never", "--network=none", "--read-only", ident))
        assert "--strict runtime --stamp" in args[-3]
        name = Path(args[-1]).name
        if name == "image-manifest.json":
            print(json.dumps(dict(cascade_version=LABELS[VER], provider_bundle="generic",
                                  git_commit="bad" if fail == "runtime" else REVISION, image_type="runtime")))
        else:
            sys.stdout.buffer.write((fixture / name).read_bytes())
    elif args[:2] == ["image", "save"]:
        target = Path(args[args.index("--output") + 1])
        if fail == "save":
            target.write_bytes(b"partial")
            sys.exit(1)
        shutil.copyfile(fixture / "image.tar", target)
    elif args[0] == "build":
        assert Path.cwd() != root / "checkout" and "GIT_COMMIT=" + REVISION in args
        assert "--pull=false" in args and "-t" not in args and "--tag" not in args
        Path(args[args.index("--iidfile") + 1]).write_text(ident)
    else:
        raise ValueError(args)


class DockerImageBundleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        self.archive = self.bundle / "image.tar"
        self.state = self.root / "tag"
        self.log = self.root / "log"
        self.log.touch()
        for name in ("bash", "dirname", "tar"):
            (self.root / name).symlink_to(shutil.which(name))
        (self.root / "python3").symlink_to(sys.executable)
        for name in ("docker", "git"):
            tool = self.root / name
            tool.write_text('#!/bin/sh\nexec python3 -IB "$TEST_FILE" ' + name + ' "$@"\n')
            tool.chmod(0o755)
        self.env = dict(PATH=str(self.root), FIXTURE=str(self.root), TEST_FILE=str(Path(__file__).resolve()),
                        TMPDIR=str(self.root), DOCKER_HOST="unix:///dummy", CASCADE_IMAGE=TAG,
                        CASCADE_EXPECT_REVISION=REVISION)
        (self.bundle / "cascade_quick.py").write_text("raise AssertionError('never executed')\n")
        (self.bundle / "import_image.sh").write_bytes((HERE / "import_image.sh").read_bytes())
        self.make_archive()

    def make_archive(self, *, oci=False, damage=None):
        raw = pack([("data", b"example")])
        layer = gzip.compress(raw, mtime=0) if oci else raw
        diff = "sha256:" + sha(raw)
        config = encode(dict(os="linux", architecture="amd64", config=dict(Labels=LABELS),
                             rootfs=dict(type="layers", diff_ids=[diff])))
        self.ident = "sha256:" + sha(config)
        meta = dict(Id=self.ident, RepoTags=[TAG], Os="linux", Architecture="amd64",
                    Config=dict(Labels=LABELS), RootFS=dict(Type="layers", Layers=[diff]))
        files = []

        def blob(data):
            files.append(("blobs/sha256/" + sha(data), data))
            return dict(digest="sha256:" + sha(data), size=len(data))

        if oci:
            descriptor = blob(encode(dict(schemaVersion=2, config=blob(config), layers=[blob(layer)])))
            cfg, payload = files[0][0], files[1][0]
            descriptor["annotations"] = {"io.containerd.image.name": "docker.io/library/" + TAG,
                                         "org.opencontainers.image.ref.name": TAG.split(":")[1]}
            if damage == "size":
                descriptor["size"] += 1
            files += [("index.json", encode(dict(schemaVersion=2, manifests=[descriptor]))),
                      ("oci-layout", encode(dict(imageLayoutVersion="1.0.0")))]
        else:
            cfg = sha(config) + ".json"
            payload = sha(raw) + "/layer.tar"
            repo, suffix = TAG.split(":")
            files = [(cfg, config), (payload, layer),
                     ("repositories", encode({repo: {suffix: sha(raw)}}))]
        if damage == "layer":
            files[1] = (payload, b"wrong")
        elif damage == "rootfs":
            meta["RootFS"]["Layers"] = []
        elif damage == "duplicate":
            files.append((cfg, config))
        elif damage == "tags":
            meta["RepoTags"].append("other:tag")
        elif damage == "missing":
            del files[1]
        elif damage == "repo":
            files[-1] = ("repositories", encode({"other": {"tag": sha(raw)}}))
        entry = dict(Config=cfg, Layers=[payload], RepoTags=[TAG])
        self.archive.write_bytes(pack(files + [("manifest.json", encode([entry]))]))
        (self.bundle / "image.tar.inspect.json").write_bytes(encode([meta]))
        check = self.bundle / "image.tar.sha256"
        check.write_text("".join(sha((self.bundle / k).read_bytes()) + "  " + k + "\n" for k in FILES))
        self.env["CASCADE_EXPECT_SHA256"] = sha(check.read_bytes())

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def invoke(self, *cmd, **env):
        return subprocess.run(["bash", *cmd], cwd=self.root, text=True, capture_output=True,
                              timeout=20, env={**self.env, **env})

    def importing(self, *args, **env):
        return self.invoke(self.bundle / "import_image.sh", *args, self.archive, **env)

    def test_verify_only_accepts_sealed_bundle_without_docker(self):
        result = self.importing("--verify-only", DOCKER_CONTEXT="remote")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"BUNDLE_OK {TAG} {self.ident} {REVISION}")
        self.assertEqual(self.calls(), [])

    def test_refuses_missing_or_changed_files(self):
        exe = self.bundle / "cascade_quick.py"
        exe.write_text("changed")
        self.assertIn("checksum mismatch: cascade_quick.py", self.importing().stderr)
        exe.unlink()
        self.assertNotEqual(self.importing().returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_resealed_metadata_still_rejects_wrong_revision_and_duplicate_config(self):
        self.assertIn("revision mismatch", self.importing(CASCADE_EXPECT_REVISION="b" * 40).stderr)
        self.assertNotEqual(self.importing(CASCADE_EXPECT_SHA256="0" * 64).returncode, 0)
        self.make_archive(damage="duplicate")
        self.assertIn("duplicate archive metadata", self.importing().stderr)
        self.assertEqual(self.calls(), [])

    def test_destination_tag_conflict_never_reaches_load(self):
        self.state.write_text("sha256:other")
        self.assertIn("Refusing to replace existing", self.importing().stderr)
        self.assertEqual(self.calls(), [["image", "ls", "--no-trunc", "--quiet", TAG]])

    def test_oci_and_legacy_content(self):
        for oci in (False, True):
            for error in ("layer", "missing", "rootfs", "tags", "size" if oci else "repo"):
                with self.subTest(oci=oci, error=error):
                    self.make_archive(oci=oci, damage=error)
                    self.assertNotEqual(self.importing().returncode, 0)
            self.make_archive(oci=oci)
            result = self.importing("--verify-only")
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls(), [])

    def test_load_recheck_repeat_and_tag_change(self):
        for fail in ("ls", "load", "identity", "race"):
            with self.subTest(fail=fail):
                self.assertNotEqual(self.importing(FAIL=fail).returncode, 0)
                self.assertFalse(any(c[:2] == ["image", "tag"] for c in self.calls()))
                if fail == "race":
                    self.assertEqual(self.state.read_text(), "sha256:other")
                    self.state.unlink()
        self.log.write_text("")
        self.make_archive(oci=True)
        for _ in range(2):
            result = self.importing()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("IMAGE_READY", result.stdout)
        self.assertEqual(sum(c[:2] == ["image", "load"] for c in self.calls()), 1)
        self.assertEqual(self.state.read_text(), self.ident)

    def test_local_context_failure_never_calls_daemon(self):
        self.assertNotEqual(self.importing(DOCKER_HOST="tcp://invalid").returncode, 0)
        self.assertEqual(self.calls(), [])
        self.assertNotEqual(self.importing(DOCKER_CONTEXT="remote").returncode, 0)
        self.assertEqual([c[:2] for c in self.calls()], [["context", "inspect"]])

    def test_export_atomic_five_files_and_no_partial(self):
        stage = self.root / "tools"
        stage.mkdir()
        for name in ("export_image.sh", "import_image.sh", "image_build.py"):
            shutil.copyfile(HERE / name, stage / name)
        out = self.root / "relocated"
        export = (stage / "export_image.sh", out / "image.tar")
        self.assertIn("launcher", self.invoke(*export).stderr)
        self.assertEqual(self.calls(), [])
        shutil.copyfile(self.bundle / "cascade_quick.py", stage / "cascade_quick.py")
        for fail in ("runtime", "save"):
            self.assertNotEqual(self.invoke(*export, FAIL=fail).returncode, 0)
            self.assertFalse(out.exists())
            self.assertEqual(list(self.root.glob(".cascade-*")), [])
        result = self.invoke(*export)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual({k.name for k in out.iterdir()}, {*FILES, "image.tar.sha256"})
        record = json.loads(result.stdout.split("BUNDLE_RECORD ")[1])
        self.assertEqual(record["image_id"], self.ident)
        self.assertEqual(record["files"], {k: sha((out / k).read_bytes())
                                          for k in (*FILES[2:], "image.tar.sha256")})
        self.assertNotEqual(self.invoke(*export).returncode, 0)
        result = self.invoke(out / "import_image.sh", "--verify-only", out / "image.tar",
                             CASCADE_EXPECT_SHA256=record["files"]["image.tar.sha256"])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_build_clean_checkout_and_identity_before_tagging(self):
        from deployment.docker import source_integrity
        checkout = self.root / "checkout"
        stage = checkout / "deployment/docker"
        stage.mkdir(parents=True)
        for name in ("build.sh", "Dockerfile", "image_build.py", "source_integrity.py", "versions.env"):
            shutil.copyfile(HERE / name, stage / name)
        (checkout / "docker").mkdir()
        (checkout / "docker/versions.env").symlink_to("../deployment/docker/versions.env")
        (checkout / "tests").mkdir()
        (checkout / "tests/test.py").write_text("x = 1\n")
        for name, contents in source_integrity.state(checkout).items():
            (checkout / name).write_bytes(contents)
        cmd = stage / "build.sh"
        self.assertIn("dirty", self.invoke(cmd, FAIL="dirty").stderr)
        self.assertIn("revision mismatch", self.invoke(cmd, GIT_COMMIT="bad").stderr)
        self.assertEqual(self.calls(), [])
        self.assertIn("runtime provenance", self.invoke(cmd, FAIL="runtime").stderr)
        self.assertFalse(self.state.exists())
        result = self.invoke(cmd)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.state.read_text(), self.ident)
        self.assertIn("build tag already exists", self.invoke(cmd).stderr)
        self.assertEqual(sum(c[0] == "build" for c in self.calls()), 2)


if __name__ == "__main__":
    if sys.argv[1:2] in (["docker"], ["git"]):
        fake_command()
    else:
        unittest.main()
