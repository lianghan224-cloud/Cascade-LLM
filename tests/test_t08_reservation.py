"""Pure arithmetic and synthetic refusal tests. No device sample, permit file or worker."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_r1_rank_lease, test_t08_preflight
from tools import t08_lease, t08_reservation
from tools.t07_selection import digest as pin
from tools.t08_plan import GIB
from tools.t08_preflight import check_sequence
from tools.t08_protocol import load


class PermitBoundary(unittest.TestCase):
    def test_incomplete_scope_before_panel_or_device(self):
        # The permit-only CLI reaches scope validation before authorize().
        sample = load(Path(__file__).resolve().parents[1]/"docs"/"t08-rental.empty.json")
        cases = [None, [], {}, dict(sample, mode=[])]
        for key in ("schema", "mode", "devices", "ranks"):
            cases.append({k: v for k, v in sample.items() if k != key})
        for value in cases:
            with self.subTest(value=value), patch.object(t08_reservation, "load", side_effect=[value]) as reader:
                with self.assertRaises(ValueError):
                    t08_reservation.permit(Path("unused"), Path("panel"), "invalid")
                reader.assert_called_once_with(Path("unused"))

    def test_empty_and_missing(self):
        sample = load(Path(__file__).resolve().parents[1]/"docs"/"t08-rental.empty.json")
        f = test_r1_rank_lease.Lease()
        f.setUp()
        self.addCleanup(f.doCleanups)
        def denied(value):
            with self.assertRaises(ValueError):
                t08_lease.authorize(value, f.path, {}, 100, pin(f.plan))
        denied(sample)
        for key in sample:
            row = deepcopy(f.lease)
            row.pop(key)
            denied(row)
        for key in sample["authorization"]:
            row = deepcopy(f.lease)
            row["authorization"].pop(key)
            denied(row)
        denied(dict(f.lease, limits={}))
        denied(dict(f.lease, plan_sha256="0"*64))
        denied(dict(f.lease, authorization=dict(f.lease["authorization"], expires_at=100)))
        denied(dict(f.lease, devices=f.lease["devices"][::-1]))

    def test_one_worker_does_not_hide_a_second_physical_device(self):
        f = test_r1_rank_lease.Lease()
        f.setUp()
        self.addCleanup(f.doCleanups)
        grant = dict(f.lease, devices=f.lease["devices"][:1], ranks=f.ids[:1])
        dev = {i:f.dev[i] for i in ("0", "1")}
        obs = {i:f.obs[i] for i in dev}
        with self.assertRaisesRegex(ValueError, "extra physical"):
            t08_lease.check_sample(grant, dev, obs)
        with self.assertRaises(ValueError):
            t08_lease.check_sample(grant, {"0":dev["0"]}, {"0":dict(obs["0"], free=43007)})


class Reservation(unittest.TestCase):
    def setUp(self):
        f = test_t08_preflight.Preflight()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.obs = f.obs
        self.disk = SimpleNamespace(free=f.free)
        self.groups = []
        for family in ("llama", "qwen"):
            out = f.root/family
            out.mkdir()
            args = SimpleNamespace(out=out, permit=f.root/"input", destination=f.root/(family+".zip"), action="run")
            g = deepcopy(f.g)
            g.update(node="test", devices=[g["devices"][-1]], ranks=g["ranks"][:1])
            g["authorization"].update(starts_at=1, expires_at=10000)
            jobs = deepcopy(f.jobs[:2]+[f.jobs[1]])
            for j in jobs:
                j["topology"]["devices"] = g["devices"]
            jobs[0]["role"] = jobs[1]["role"] = "teacher-ordinary"
            self.groups.append((args, dict(f.profile, performance=False, model=family), [jobs], g))
        for mocker in (patch("tools.l40s_rental.host_resources", return_value=f.obs),
                       patch("shutil.disk_usage", return_value=self.disk)):
            mocker.start()
            self.addCleanup(mocker.stop)

    def check(self, *, groups=None, deadline=10000):
        return check_sequence(self.groups if groups is None else groups, cleanup_seconds=90,
                              now=100, deadline=deadline)

    def test_single_and_sequential_costs(self):
        first = self.check(groups=self.groups[:1])
        self.assertEqual(first["total_seconds"], 3*900+90+600)
        row = first["stages"][0]
        disk = row["planned_raw_bytes"] + row["export_bytes"]
        self.assertEqual(sum(first["cumulative_disk_bytes"].values()), disk)
        both = self.check()
        self.assertEqual(sum(both["cumulative_disk_bytes"].values()), 2*disk)
        self.assertEqual(both["total_seconds"], 2*(3*900+90)+600)
        self.assertEqual(both["stages"][1]["prior_retained_host_bytes"], 2*row["planned_raw_bytes"])
        self.assertEqual(both["peak_available_bytes"], 60*GIB+2*row["planned_raw_bytes"])
        self.check(groups=self.groups[1:])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check(groups=self.groups[:1]*2)

    def test_second_costs_include_first_family_retention(self):
        first = self.check(groups=self.groups[:1])
        disk = sum(first["cumulative_disk_bytes"].values())
        raw = first["stages"][0]["planned_raw_bytes"]
        self.obs["available"] = 60*GIB+2*raw-1
        self.check(groups=self.groups[1:])
        with self.assertRaisesRegex(ValueError, "whole-host"):
            self.check()
        self.obs["available"] += 1
        self.check()
        self.disk.free = 64*GIB+disk
        self.check(groups=self.groups[1:])
        with self.assertRaisesRegex(ValueError, "whole-host"):
            self.check()

    def test_cleanup_deadline_and_lease_order(self):
        exact = 100+6*900+2*90+600
        self.check(deadline=exact+1)
        with self.assertRaisesRegex(ValueError, "cleanup"):
            self.check(deadline=exact)
        self.groups[1][3]["authorization"]["expires_at"] = exact-1
        with self.assertRaisesRegex(ValueError, "reservation"):
            self.check()
        self.groups[1][3]["node"] = "changed"
        with self.assertRaisesRegex(ValueError, "one physical"):
            self.check()

    def test_second_failure_blocks_first_before_discovery(self):
        self.groups[1][2][0][-1]["resources"]["device_bytes"][0] = 40*GIB+1
        with patch.object(t08_reservation, "_pending", side_effect=self.groups), \
                patch.object(t08_reservation, "_check_files"), \
                patch.object(t08_reservation.time, "time", return_value=100), \
                patch.object(t08_reservation.practical_launch, "sample") as sample, \
                patch.object(t08_reservation.t08_campaign, "study") as study:
            with self.assertRaisesRegex(ValueError, "rank-local"):
                t08_reservation.gate(dict(cleanup_seconds=90, deadline=10000), [(), ()], execute=True)
            sample.assert_not_called()
            study.assert_not_called()

    def test_no_second_family_needed_or_dispatched(self):
        with patch.object(t08_reservation, "_pending", side_effect=self.groups[:1]), \
                patch.object(t08_reservation, "_check_files"), \
                patch.object(t08_reservation.time, "time", return_value=100), \
                patch.object(t08_reservation.practical_launch, "sample", return_value=({}, {})) as sample, \
                patch.object(t08_reservation.t08_campaign, "study") as study:
            with self.assertRaisesRegex(ValueError, "physical"):
                t08_reservation.gate(dict(cleanup_seconds=90, deadline=10000), [()], execute=True)
            sample.assert_called_once_with()
            study.assert_not_called()


class Storage(unittest.TestCase):
    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for directory in ("grants", "exports", "campaign"):
            (self.root/directory).mkdir()
        self.a = SimpleNamespace(permit=self.root/"grants"/"input",
                                 destination=self.root/"exports"/"new.zip",
                                 out=self.root/"campaign")
        self.a.permit.write_bytes(b"unchanged")

    def test_probes_leave_no_files_and_lock_conflicts_stop(self):
        from tools.t08_campaign import lock
        before = set(self.root.rglob("*"))
        report = t08_reservation.probe_storage(self.a)
        self.assertEqual(report["work_volume"], self.a.out.stat().st_dev)
        self.assertEqual(set(self.root.rglob("*")), before)
        self.assertEqual(self.a.permit.read_bytes(), b"unchanged")
        with lock(self.a.out), self.assertRaises(BlockingIOError), lock(self.a.out):
            self.fail("simultaneous lock")
        with patch("fcntl.flock"), self.assertRaisesRegex(ValueError, "concurrent"):
            t08_reservation.probe_storage(self.a)

    def test_read_only_and_broken_links_prevent_discovery(self):
        import errno
        before = set(self.root.rglob("*"))
        for target, error in (("os.open", errno.EROFS), ("os.link", errno.EOPNOTSUPP)):
            with self.subTest(target=target), patch(target, side_effect=OSError(error, target)), \
                    patch.object(t08_reservation, "_pending", return_value=(self.a, {}, [], {})), \
                    patch.object(t08_reservation, "_check_files"), \
                    patch.object(t08_reservation, "check_sequence", return_value={}), \
                    patch.object(t08_reservation.practical_launch, "sample") as sample, \
                    patch.object(t08_reservation, "_dispatch") as launch:
                with self.assertRaises(OSError) as caught:
                    t08_reservation.gate(dict(cleanup_seconds=1, deadline=1), [()], execute=True)
                self.assertEqual(caught.exception.errno, error)
                sample.assert_not_called()
                launch.assert_not_called()
            self.assertEqual(set(self.root.rglob("*")), before)

    def test_existing_outputs_and_narrow_scope_are_preserved(self):
        from tools.t08_actors import narrowed_file
        from uuid import uuid4
        identifier = uuid4()
        path = self.a.permit.parent/(".narrow-" + identifier.hex + ".json")
        path.write_bytes(b"owner")
        with patch("tools.t08_actors.uuid4", return_value=identifier), self.assertRaises(FileExistsError):
            with narrowed_file(self.a.permit.parent, {}):
                self.fail("entered with another owner's file")
        self.assertEqual(path.read_bytes(), b"owner")
        for output in (self.a.destination.with_name("new.zip.incident.zip"), self.a.destination):
            output.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "existing export"):
                t08_reservation.probe_storage(self.a)
            self.assertEqual(output.read_bytes(), b"other")
            output.unlink()
        self.a.destination.symlink_to(self.root/"absent")
        with self.assertRaises(ValueError):
            t08_reservation.probe_storage(self.a)

    def test_scope_never_writes_on_permissive_mount(self):
        import os
        with patch("os.fstat", return_value=SimpleNamespace(st_mode=0o777, st_uid=os.geteuid())), \
                patch("json.dump") as writer, self.assertRaisesRegex(ValueError, "private"):
            t08_reservation.probe_storage(self.a)
        writer.assert_not_called()
        self.assertEqual(list(self.a.permit.parent.iterdir()), [self.a.permit])

    def test_cleanup_errors_propagate(self):
        with patch.object(Path, "unlink", side_effect=PermissionError("cleanup")), \
                self.assertRaisesRegex(PermissionError, "cleanup"):
            t08_reservation.probe_storage(self.a)
        self.assertEqual(self.a.permit.read_bytes(), b"unchanged")

    def test_different_parents_only_link_locally(self):
        import os
        link = os.link
        destinations = []
        def local(src, dst):
            self.assertEqual(src.parent, dst.parent)
            destinations.append(dst.parent)
            return link(src, dst)
        with patch("os.link", side_effect=local):
            t08_reservation.probe_storage(self.a)
        self.assertEqual(set(destinations), {self.a.out, self.a.destination.parent})
