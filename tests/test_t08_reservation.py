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
            args = SimpleNamespace(out=out, destination=f.root/(family+".zip"), action="run")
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
