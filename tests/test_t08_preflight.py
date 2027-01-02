"""Offline allocation tests. No worker or device may be opened."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_r1_rank_lease import topology
from tools.t08_campaign import resume
from tools.t08_plan import GIB, check_host, residency
from tools.t08_preflight import check_export, check_group
from tools.t08_profiles import long_case
from tools.t08_protocol import IDENTITY
from tools.t08_study import validate


class PlacementPolicy(unittest.TestCase):
    def test_aliases_and_formal_archives(self):
        prefix = residency(32, 12)
        self.assertEqual(prefix, residency(32, 0, list(reversed(range(12)))))
        self.assertEqual(prefix[1], dict(resident_prefix_layers=12))
        self.assertEqual(residency(32, 0, [9, 0])[1],
                         dict(resident_prefix_layers=0, resident_layer_ids=[0, 9]))
        for p, ids in ((1, [0]), (False, []), (33, None), (0, [True]), (0, [0, 0]), (0, [32])):
            with self.assertRaises(ValueError):
                residency(32, p, ids)
        for archive in ("T07", "shortlist"):
            for model, count in (("llama", 32), ("qwen", 36)):
                cfg = dict(num_hidden_layers=count, vocab_size=4096)
                case = long_case([list(range(128))])
                p = dict(schema="cascade.t08.study.v1", device="cuda", layer_counts=[count],
                         topology=dict(topology(1), layer_counts=[count]), cases=[case], archive=archive,
                         model=model, arm="D", fusions=[], depth=2, max_inflight=1, joint=False,
                         scope="formal" if archive == "T07" else "diagnostic")
                self.assertTrue(validate(p, cfg))
                for option in (dict(resident_prefix_layers=12), dict(resident_layer_ids=list(range(12)))):
                    with self.assertRaisesRegex(ValueError, "zero transformer residency"):
                        validate(dict(p, **option), cfg)


class Preflight(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.args = SimpleNamespace(out=self.root, action="run", destination=None)
        cfg = dict(num_hidden_layers=2, hidden_size=64, vocab_size=512)
        (self.root / "config.json").write_text(json.dumps(cfg))
        top = dict(topology(2), layer_counts=[1, 1])
        self.g = dict(mode="pipeline", seconds=900, ranks=top["ranks"], devices=top["devices"],
                      limits=dict(min_start_free_mib=43008), authorization=dict(host_memory_mib=128 * 1024))
        self.profile = dict(scope="diagnostic", device="cuda", roles=["free-ordinary"], performance=True,
                            cases=[dict(case_id="work")])
        self.obs = dict(available=80*GIB, capacity=128*GIB, memlock=4*GIB, cpu=4)
        self.free = 100*GIB
        self.jobs = []
        for actor in ("hf", "single", "cut", "pp"):
            local = actor == "cut"
            counts = [1, 1] if actor in ("cut", "pp") else [2]
            ranks = top["ranks"] if actor == "pp" else top["ranks"][:1]
            topology_info = dict(top, layer_counts=counts, local=local, ranks=ranks)
            need = dict(capacity=100*GIB, available=60*GIB, cpu=4, memlock=2*GIB,
                        private_bytes=20*GIB, shared_bytes=0, control_bytes=1024,
                        device_bytes=[20*GIB] * len(ranks), disk_exclusive=64*GIB)
            rows = [dict(rank=i, begin=sum(counts[:i]), end=sum(counts[:i+1]),
                         budget=dict(gpu_total_bytes=10*GIB)) for i in range(len(counts))]
            work = dict(local=local, checkpoint=str(self.root), layer_counts=counts,
                        requests=[dict(prompt=[1]*128, max_new_tokens=64)], diagnostic=False)
            self.jobs.append(dict(actor=actor, role="free-ordinary", scene="work", work=work,
                                  seconds=900, mode="pipeline", topology=topology_info, ranks=rows,
                                  expected=dict(widths=[1]*64), resources=need))
        self.jobs[0].update(reference_case={}, reference_manifest=dict(config=cfg), reference_sha256="test")

    def check(self, panel=None):
        with patch("tools.l40s_rental.host_resources", return_value=self.obs), \
                patch("shutil.disk_usage", return_value=SimpleNamespace(free=self.free)):
            return check_group(self.args, self.profile, panel or [self.jobs], self.g)

    def test_sequential_max_and_shared_device_sum(self):
        result = self.check()
        self.assertEqual([x["actor"] for x in result["actors"]], ["hf", "single", "cut", "pp", "service"])
        self.assertGreater(result["export_bytes"], result["planned_raw_bytes"])
        self.jobs[-1]["resources"]["device_bytes"][1] = 40*GIB
        self.check()
        self.jobs[-1]["resources"]["device_bytes"][1] += 1
        with self.assertRaisesRegex(ValueError, "rank-local"):
            self.check()
        self.jobs[-1]["resources"]["device_bytes"][1] -= 1
        self.jobs[2]["ranks"][1]["budget"]["gpu_total_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "aggregate"):
            self.check()

    def test_ledger_and_export(self):
        # Every actor fits individually. A pending group pays for the entire
        # cumulative output plus a second copy on the destination filesystem.
        result = self.check()
        self.free = result["planned_raw_bytes"] + result["export_bytes"]
        for job in self.jobs:
            job["resources"]["disk_exclusive"] = 0
        with self.assertRaisesRegex(ValueError, "export"):
            self.check()
        self.free += 1
        self.check()
        with self.assertRaises(ValueError):
            self.check([self.jobs, self.jobs])
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(ValueError, "export"):
                check_export(self.root, {"config.json"}, self.root / "test.zip")

    def test_host_grant_and_live_pressure(self):
        for key in ("capacity", "available", "cpu", "memlock"):
            with patch.dict(self.obs, {key: self.jobs[0]["resources"][key] - 1}):
                with self.assertRaisesRegex(ValueError, "whole-host"):
                    self.check()
        self.g["authorization"]["host_memory_mib"] = 99 * 1024
        with self.assertRaisesRegex(ValueError, "whole-host"):
            self.check()

    def test_service_absolute_floor_and_fresh_check(self):
        self.jobs = self.jobs[:2]
        self.obs.update(capacity=48*GIB, available=36*GIB)
        self.g["authorization"]["host_memory_mib"] = 48*1024
        self.jobs[0]["reference_manifest"]["config"].update(num_hidden_layers=32, hidden_size=4096,
                                                           vocab_size=128256)
        for job in self.jobs:
            job["resources"].update(capacity=48*GIB, available=36*GIB)
            job["work"]["requests"] = [dict(prompt=list(range(i, i+128)), max_new_tokens=64) for i in range(4)]
        logits = 4 * 64 * 128256 * 4
        floor = 36 * GIB
        for available in (floor, floor+logits-1):
            self.obs["available"] = available
            with self.assertRaisesRegex(ValueError, "service/free-ordinary: whole-host"):
                self.check()
        identity = dict.fromkeys(IDENTITY, "fixture")
        identity["input_order"] = ["work"]
        with patch("tools.l40s_rental.host_resources", return_value=self.obs), \
                patch("shutil.disk_usage", return_value=SimpleNamespace(free=self.free)), \
                patch("tools.t08_campaign.launch") as launch:
            with self.assertRaisesRegex(ValueError, "service/free-ordinary: whole-host"):
                resume(self.args, self.profile, {}, self.g, identity, [self.jobs])
            launch.assert_not_called()
            self.assertEqual(list(self.root.glob("attempt-*")), [])
        for available in (floor+logits, floor+logits+1):
            self.obs["available"] = available
            self.assertEqual([r["unreclaimed_logits_bytes"] for r in self.check()["actors"]], [0, 0, logits])
        # The live check sees actual free RAM after release or additional contention.
        with patch("tools.l40s_rental.host_resources", side_effect=[dict(self.obs, available=n)
                for n in (floor+logits, floor, floor-1)]) as sample, \
                patch("shutil.disk_usage", return_value=SimpleNamespace(free=self.free)):
            for _ in range(2):
                check_host(self.jobs[-1], self.g, self.root)
            with self.assertRaisesRegex(ValueError, "whole-host"):
                check_host(self.jobs[-1], self.g, self.root)
            self.assertEqual(sample.call_count, 3)

    def test_all_candidate_roles_charged_only_for_timed_scene(self):
        self.jobs[1]["work"]["diagnostic"] = True
        held = (191 + 64 + 64) * 512 * 4
        self.assertEqual(self.check()["actors"][-1]["unreclaimed_logits_bytes"], held)
        self.profile.update(performance=False)
        self.assertTrue(all(x["unreclaimed_logits_bytes"] == 0 for x in self.check()["actors"]))
        self.profile.update(performance=True, timing_case="work")
        self.assertEqual(self.check()["actors"][-1]["unreclaimed_logits_bytes"], held)
        for name in ("", "unknown", None):
            self.profile.update(timing_case=name)
            with self.assertRaisesRegex(ValueError, "timed workload"):
                self.check()
        self.profile.pop("timing_case")
        self.profile["cases"].append(dict(case_id="other"))
        with self.assertRaisesRegex(ValueError, "timed workload"):
            self.check()

    def test_service_and_resumed_export_reservations(self):
        total = self.check()
        # Enough for the final numerical actor, not the subsequent service.
        spent = sum(r["raw_bytes"] for r in total["actors"][:-1])
        self.free = 64*GIB + spent
        with self.assertRaisesRegex(ValueError, "service/free-ordinary"):
            self.check()
        self.free = 100*GIB
        with patch.dict(self.jobs[-1]["resources"], private_bytes=68*GIB):
            with self.assertRaisesRegex(ValueError, "service with numerical"):
                self.check()
        (self.root / "closed.log").write_bytes(b"x" * 1000)
        (self.root / "000000.certificate.json").write_text(json.dumps(dict(files={"closed.log":"test"})))
        self.assertGreater(self.check()["export_bytes"], total["export_bytes"] + 1000)

    def test_third_actor_cannot_launch_first_two(self):
        self.jobs[2]["resources"]["device_bytes"][0] = 40*GIB + 1
        identity = dict.fromkeys(IDENTITY, "test")
        identity["input_order"] = ["work"]
        with patch("tools.l40s_rental.host_resources", return_value=self.obs), \
                patch("shutil.disk_usage", return_value=SimpleNamespace(free=self.free)), \
                patch("tools.t08_campaign.launch") as launch:
            with self.assertRaisesRegex(ValueError, "cut/free-ordinary: rank-local"):
                resume(self.args, self.profile, {}, self.g, identity, [self.jobs])
            launch.assert_not_called()
            self.assertEqual(list(self.root.glob("attempt-*")), [])
