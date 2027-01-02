"""Synthetic membership and provenance boundaries. Fixtures are never installable."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from deployment.l40s import kit as bootstrap
from tools import t08_deployment as deploy, t08_deploy_check as check
from tools.practical_launch import digest


class Deployment(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.kit = kit = root/"kit"
        suite = kit/"suite-sm89"
        suite.mkdir(parents=True)
        wheel = "cascade_llm_runtime-0.1.0-py3-none-any.whl"
        pins = {}
        names = list(deploy.LOCKS | deploy.BOOTSTRAP | {"source.bundle", wheel})
        names.extend("suite-sm89/"+name for name in ["inputs.json"]+[str(i) for i in range(109)])
        for name in names:
            path = kit/name
            path.write_bytes(("invalid test member "+name).encode())
            pins[name] = dict(bytes=path.stat().st_size, sha256=digest(path))
        self.release = dict(schema="cascade.rental.kit.v1", target="sm89", wheel=wheel, files=pins,
                            suite_sha256=digest(suite/"inputs.json"), src=["a"*40, "b"*40], c8=["c"*40, "d"*40])
        self.save(self.release)

    def save(self, release):
        (self.kit/"release.json").write_text(json.dumps(release))

    def both(self):
        with patch.object(bootstrap, "KIT", self.kit):
            for f in (bootstrap.release, lambda: deploy.release_members(self.kit)):
                with self.assertRaises((FileNotFoundError, ValueError)):
                    f()

    def test_real_bootstrap_and_attestation_require_the_same_members(self):
        with patch.object(bootstrap, "KIT", self.kit):
            self.assertEqual(bootstrap.release(), deploy.release_members(self.kit))
        for key in deploy.LOCKS | deploy.BOOTSTRAP | {"source.bundle", self.release["wheel"], "suite-sm89/15"}:
            changed = deepcopy(self.release)
            del changed["files"][key]
            self.save(changed)
            self.both()
        for change in (dict(target="sm86"), dict(wheel="../wheel.whl"), dict(suite_sha256="0"*64)):
            self.save(dict(self.release, **change))
            self.both()
        self.save(self.release)
        (self.kit/"suite-sm89"/"15").unlink()
        self.both()

    def test_reject_other_distributions_even_with_consistent_member_hashes(self):
        old = self.release["wheel"]
        for name in ("cascade_llm-0.1.0-py3-none-any.whl", "cascade_llm_runtime_fork-0.1.0-py3-none-any.whl",
                     "cascade_llm_runtime-0.1.0-cp310-none-any.whl", "cascade_llm_runtime-0.1.0.whl"):
            with self.subTest(name=name):
                changed = deepcopy(self.release)
                changed["wheel"] = name
                changed["files"][name] = changed["files"].pop(old)
                (self.kit/old).rename(self.kit/name)
                try:
                    self.save(changed)
                    self.both()
                finally:
                    (self.kit/name).rename(self.kit/old)
                    self.save(self.release)

    def test_missing_file_wrong_digest_or_changed_stamp(self):
        source = self.kit/"source.bundle"
        value = source.read_bytes()
        source.write_bytes(b"a"*len(value))
        self.both()
        source.unlink()
        self.both()
        source.write_bytes(value)
        with self.assertRaisesRegex(ValueError, "untrusted"):
            check.offline(self.root, self.kit, "c"*64)
        with self.assertRaises(FileNotFoundError):
            deploy.attest(self.root, self.kit, None, live=False)
        stamp = self.root/"installed.json"
        stamp.write_text(json.dumps(dict(release="0"*64)))
        with self.assertRaisesRegex(ValueError, "unknown installation"):
            deploy.attest(self.root, self.kit, None, live=False)

    def test_wrong_checkout_and_ignored_files(self):
        for name in ("src", "c8"):
            path = self.root/name
            (path/".git").mkdir(parents=True)
            rev = "\n".join(self.release[name])
            for state in (["0"*40+"\n"+"1"*40], [rev, "!! ignored"], [rev, "?? extra"]):
                with patch.object(deploy.subprocess, "check_output", side_effect=state), \
                        self.assertRaisesRegex(ValueError, "unbound tree"):
                    deploy.clean_checkout(path, self.release[name])

    def test_dependency_lock_and_bytes(self):
        pin = dict(version="1.0", url="https://invalid.invalid/test", bytes=1, sha256="a"*64,
                   filename="tiny-1.0-py3-none-any.whl")
        deps = self.kit/"dependencies.json"
        deps.write_text(json.dumps(dict(tiny=pin)))
        lock = self.kit/"requirements.lock"
        valid = "tiny==1.0 --hash=sha256:"+"a"*64+"\n"
        lock.write_text(valid)
        self.assertEqual(check.dependencies(self.kit), dict(tiny=pin))
        for wrong in ("", valid*2, valid.replace("1.0", "2.0"), valid[:-4]+"bbb"):
            lock.write_text(wrong)
            with self.assertRaises(ValueError):
                check.dependencies(self.kit)
        lock.write_text(valid)
        for change in (dict(bytes=1.0), dict(url="http://invalid.invalid/test"),
                       dict(filename="tiny-0.9-py3-none-any.whl")):
            deps.write_text(json.dumps(dict(tiny=dict(pin, **change))))
            with self.assertRaises(ValueError):
                check.dependencies(self.kit)
