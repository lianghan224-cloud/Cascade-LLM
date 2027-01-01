"""Offline capacity checks. Real mounts and file identities, synthetic byte availability."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_t08_reservation
from tools import t08_cold, t08_reservation


class Cold(unittest.TestCase):
    def test_exclusive_peaks(self):
        v = {"d": dict(free=17, reserve=2, used=80)}
        rows = [dict(name=k, first=i, last=j, volume="d", bytes=n)
                for k, i, j, n in [("deps", "a", "c", 4), ("tmp", "a", "a", 11),
                                   ("first", "b", "c", 5), ("second", "c", "c", 6)]]
        floors = [dict(volume="d", phase="b", bytes=8)]
        p = t08_cold.peak(v, list("abc"), rows, floors)
        self.assertEqual(p["volumes"]["d"]["required"], 17)
        v["d"]["free"] -= 1
        with self.assertRaisesRegex(ValueError, "short by 1"):
            t08_cold.peak(v, list("abc"), rows, floors)
        v["d"]["free"] += 1
        for change in (dict(bytes=True), dict(bytes=-1), dict(bytes=None), dict(volume="x"),
                       dict(first="b"), dict(last="x"), dict(name="deps")):
            with self.assertRaises(ValueError):
                t08_cold.peak(v, list("abc"), [rows[0], dict(rows[1], **change)])

    def test_cache_is_not_a_second_install(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            pin = dict(bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())

            def lock(name, content):
                file = root / name
                file.write_text(json.dumps(content))
                return dict(path=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest())

            deps = lock("deps", {"d": dict(pin, filename="a.whl")})
            models = lock("pins", {"qwen": dict(name="m", files={"b": pin})})
            bounds = dict(basis="fixture", models=models["sha256"], dependencies=deps["sha256"],
                          kit=1, source=1, c8=1, audit_tmp=1, checkout_tmp=1, venv=1, pip_tmp=1, suite=1, cleanup=1,
                          metadata_per_volume=1, runs={"qwen": dict(planned_raw_bytes=1, export_bytes=1,
                                                                  run_start_bytes=1, incident_bytes=2)})
            plan = dict(root=str(root/"install"), cache=str(root/"cache"), reserve=0,
                        models=models, dependencies=deps, families=["qwen"], kit=str(root/"kit"),
                        tmp=str(root), bounds=lock("bounds", bounds),
                        runs={"qwen": dict(raw=str(root), export=str(root))})
            with patch("shutil.disk_usage", return_value=SimpleNamespace(used=123, free=100 << 30)):
                def size():
                    report = t08_cold.assess(plan)
                    self.assertEqual(len(report["volumes"]), 1)
                    volume, = report["volumes"].values()
                    self.assertEqual(volume["stages"]["models"]["reserve"], (65 << 30)+1)
                    return volume["required"]
                original = size()
                for ix, directory in enumerate(("cache", "install"), 1):
                    path = root/directory/"models/m/b"
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b"abc")
                    self.assertEqual(size(), original-ix*t08_cold.os.statvfs(root).f_frsize)
                path.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "cached"):
                    size()
                path.write_bytes(b"abc")
                bounds["audit_tmp"] = 70 << 30
                plan["bounds"] = lock("bounds", bounds)
                volume, = t08_cold.assess(plan)["volumes"].values()
                self.assertEqual(volume["required"], volume["stages"]["audit"]["required"])
                self.assertGreater(volume["required"], volume["stages"]["models"]["required"])
                bounds["pip_tmp"] = None
                plan["bounds"] = lock("bounds", bounds)
                with self.assertRaisesRegex(ValueError, "unknown"):
                    size()

    def _media(self, root):
        pin = dict(bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())
        deps = self._pin(root / "deps", {"d": dict(pin, filename="a.whl")})
        models = self._pin(root / "pins", {k: dict(name=k, files={"config": pin}) for k in ("llama", "qwen")})
        return dict(root=str(root / "media"), dependencies=deps, models=models, families=["qwen"]), pin

    def _pin(self, path, data):
        path.write_text(json.dumps(data))
        return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def test_offline_separate_stages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data, _ = self._media(root)
            install = {k: data[k] for k in ("root", "dependencies")}
            with self.assertRaisesRegex(ValueError, "missing offline"):
                t08_cold.materials(install, "install")
            wh = root / "media/wheelhouse/a.whl"
            wh.parent.mkdir(parents=True)
            wh.write_bytes(b"abc")
            self.assertEqual(t08_cold.materials(install, "install")["verified_bytes"], 3)
            with self.assertRaisesRegex(ValueError, "missing offline"):
                t08_cold.materials(data, "prepare")
            q = root / "media/models/qwen/config"
            q.parent.mkdir(parents=True)
            q.write_bytes(b"abc")
            both = dict(data, families=["llama", "qwen"])
            with self.assertRaisesRegex(ValueError, "missing offline"):
                t08_cold.materials(both, "prepare")
            other = root / "media/models/llama/config"
            other.parent.mkdir()
            other.write_bytes(b"bad")
            self.assertEqual(t08_cold.materials(data, "prepare")["verified_bytes"], 6)
            with self.assertRaisesRegex(ValueError, "cached"):
                t08_cold.materials(both, "prepare")
            other.write_bytes(b"abc")
            self.assertEqual(t08_cold.materials(both, "prepare")["verified_bytes"], 9)
            wh.with_name("extra.whl").write_bytes(b"abc")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                t08_cold.materials(install, "install")

    def test_split_materials(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            data, _ = self._media(base)
            models = base / "model-cache"
            wheel = Path(data["root"]) / "wheelhouse/a.whl"
            wheel.parent.mkdir(parents=True)
            wheel.write_bytes(b"abc")
            q = models / "models/qwen/config"
            q.parent.mkdir(parents=True)
            q.write_bytes(b"abc")
            split = dict(data, model_cache=str(models))
            both = dict(split, families=["llama", "qwen"])
            other = models / "models/llama/config"
            stat, read = Path.stat, Path.open

            def scoped(fn):
                def guarded(path, *args, **kwargs):
                    if path.is_relative_to(other.parent):
                        raise AssertionError("unselected model access")
                    return fn(path, *args, **kwargs)
                return guarded

            with patch.object(Path, "stat", scoped(stat)), patch.object(Path, "open", scoped(read)):
                self.assertEqual(t08_cold.materials(split, "prepare")["verified_bytes"], 6)
                with self.assertRaisesRegex(ValueError, "missing offline"):
                    t08_cold.materials(data, "prepare")
            with self.assertRaisesRegex(ValueError, "missing offline"):
                t08_cold.materials(both, "prepare")
            other.parent.mkdir()
            other.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "wrong cached"):
                t08_cold.materials(both, "prepare")
            other.write_bytes(b"abc")
            self.assertEqual(t08_cold.materials(both, "prepare")["verified_bytes"], 9)
            wheel.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "wrong cached"):
                t08_cold.materials(split, "prepare")
            wheel.write_bytes(b"abc")
            # A different source must never mask a missing part at the declared source.
            same = Path(data["root"]) / "models/qwen/config"
            same.parent.mkdir(parents=True)
            q.rename(same)
            explicit = dict(data, model_cache=data["root"])
            self.assertEqual(t08_cold.materials(explicit, "prepare"), t08_cold.materials(data, "prepare"))
            with self.assertRaisesRegex(ValueError, "missing offline"):
                t08_cold.materials(split, "prepare")

    def test_split_increment(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            spec, _ = self._media(base)
            cache, media, dst = base / "model-cache", Path(spec["root"]), base / "installed"
            row = dict(planned_raw_bytes=1, run_start_bytes=2, export_bytes=1, incident_bytes=2)
            bounds = dict(basis="split", dependencies=spec["dependencies"]["sha256"],
                          models=spec["models"]["sha256"], kit=1, source=3, c8=3, venv=3,
                          checkout_tmp=1, pip_tmp=1, audit_tmp=1, suite=1, cleanup=1,
                          metadata_per_volume=1, runs={"qwen": row})
            args = dict(spec, root=str(dst), kit=str(base / "kit"), cache=str(media), tmp=str(base),
                        model_cache=str(cache), bounds=self._pin(base / "bounds", bounds), reserve=1,
                        runs={"qwen": dict(raw=str(base), export=str(base))})

            def bill(plan):
                with patch("shutil.disk_usage", return_value=SimpleNamespace(used=100, free=100 << 30)):
                    report = t08_cold.assess(plan)
                items = report["schedule"]["items"]
                return ({i["name"]: i["first"] for i in items if i["name"].startswith(("install/", "media/"))},
                        report["unavailable_offline"])

            wh, mo = Path("wheelhouse/a.whl"), Path("models/qwen/config")
            expected = {"install/"+str(wh): "import", "install/"+str(mo): "models",
                        "media/"+str(wh): "stage", "media/"+str(mo): "stage"}
            self.assertEqual(bill(args), (expected, [str(wh), str(mo)]))
            for folder, rel, prefix in ((media, wh, "media/"), (cache, mo, "media/"),
                                        (dst, wh, "install/"), (dst, mo, "install/")):
                target = folder / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"abc")
                del expected[prefix + str(rel)]
                missing = [str(mo)] if folder == media else []
                self.assertEqual(bill(args), (expected, missing))
            for conflict in (dst, dst / "inside", dst.parent, media / "inside"):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    bill(dict(args, model_cache=str(conflict)))

    def test_split_rejects_conflicts(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            spec, _ = self._media(base)
            models = base / "models-in"
            split = dict(spec, model_cache=str(models))
            for conflict in (Path(spec["root"]) / "other", base):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    t08_cold.materials(dict(split, model_cache=str(conflict)), "prepare")
            for key in ("qwen", "llama"):
                pins = {key: dict(name="same", files={"config": {}}),
                        "other": dict(name="same", files={})}
                row = dict(split, models=self._pin(base / "aliases", pins), families=[key])
                with self.assertRaisesRegex(ValueError, "aliased family"):
                    t08_cold.materials(row, "prepare")
            linked = models / "models"
            real = Path.is_symlink
            with patch.object(Path, "is_symlink", lambda p: p == linked or real(p)), \
                    patch.object(t08_cold, "_digest", side_effect=AssertionError("unexpected read")):
                with self.assertRaisesRegex(ValueError, "linked"):
                    t08_cold.materials(split, "prepare")

    def test_existing_zero_cost(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            spec, pin = self._media(root)
            kit = root / "kit"
            kit.mkdir()
            (kit / "index").write_bytes(b"abc")
            row = dict(planned_raw_bytes=1, run_start_bytes=2, export_bytes=1, incident_bytes=2)
            bounds = dict(basis="sealed fixture", dependencies=spec["dependencies"]["sha256"],
                          models=spec["models"]["sha256"], kit=0, source=3, c8=3, venv=3, checkout_tmp=1,
                          pip_tmp=1, audit_tmp=1, suite=1, cleanup=1, metadata_per_volume=1, runs={"qwen": row})
            def run():
                args = dict(spec, root=str(root/"install"), kit=str(kit), cache=spec["root"], tmp=str(root),
                            reserve=1, runs={"qwen": dict(raw=str(root), export=str(root))},
                            bounds=self._pin(root/"bounds", bounds))
                with patch("shutil.disk_usage", return_value=SimpleNamespace(used=5000, free=100 << 30)):
                    return t08_cold.assess(args)

            with self.assertRaises(ValueError):
                run()
            proof = dict(action="reuse", files={"index": pin})
            bounds["existing"] = {"kit": proof}
            self.assertEqual(run()["settled"], {"kit": 1})
            self.assertEqual(len(run()["unavailable_offline"]), 2)
            for key in ("source", "checkout_tmp", "suite", "cleanup"):
                before = bounds[key]
                bounds[key] = 0
                with self.assertRaises(ValueError):
                    run()
                bounds[key] = before
            proof["action"] = "copy"
            with self.assertRaises(ValueError):
                run()
            proof["action"] = "reuse"
            proof["files"]["missing"] = pin
            with self.assertRaises(ValueError):
                run()
            proof["files"].pop("missing")
            (kit / "index").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                run()


    def test_second_volume_shortfall_zero_launches(self):
        fixture = test_t08_reservation.Reservation()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        report = fixture.check()
        first, second = report["stages"]
        prior = first["planned_raw_bytes"] + first["export_bytes"]
        fixture.disk.free = prior + second["run_start_bytes"]
        fixture.check()
        fixture.disk.free -= 1
        fixture.check(groups=fixture.groups[1:])
        with patch.object(t08_reservation, "_pending", side_effect=fixture.groups), \
                patch.object(t08_reservation, "_check_files"), \
                patch.object(t08_reservation.time, "time", return_value=100), \
                patch.object(t08_reservation.practical_launch, "sample") as sample, \
                patch.object(t08_reservation.t08_campaign, "study") as launch:
            with self.assertRaisesRegex(ValueError, "whole-host"):
                t08_reservation.gate(dict(cleanup_seconds=90, deadline=10000), [(), ()], execute=True)
            self.assertEqual((sample.call_count, launch.call_count), (0, 0))
