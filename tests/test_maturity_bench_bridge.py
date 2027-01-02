"""Offline parser checks for the D3 release join. No device or timing runs."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests import test_maturity_release_bridge as bridge
from tests.test_d3_score import fixtures
from tools import d3_benchmark, practical_launch as launch
from tools.d3_observe import digest
from tools.d3_score import validate_trial
from tools.practical_bench import read, save, sha
from tools.practical_monitor import supervised


def ordered_cpu_arms():
    """The existing CPU fixture in the launcher's diagnostic then AB/BA/AB order."""
    source = {(r["mode"], int(r["repeat_id"]), r["arm"]): r for r in fixtures()}
    for mode,n in (("diagnostic",1),("timing",3)):
        for i in range(n):
            for arm in (("batch","sequential") if i%2 else ("sequential","batch")):
                yield f"{mode}-{i}-{arm}",source[mode,i,arm]


class MeasuredRows(unittest.TestCase):
    def test_published_counts_and_rate_must_agree_with_request_rows(self):
        _,raw = next(ordered_cpu_arms())
        requests = raw["workload"]["requests"]
        t = dict(raw["trial"],requested=1,completed=1,completion_rate=1.0,
                 output_tokens_from_completed_requests=2,output_tokens_per_second_if_all_completed=2.0)
        validate_trial(t,requests)
        for field in ("requested","completed","completion_rate","output_tokens_from_completed_requests",
                      "output_tokens_per_second_if_all_completed"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trial(dict(t,**{field:0}),requests)


class ReleaseBridge(unittest.TestCase):
    def setUp(self):
        base = bridge.LaunchJoin()
        base.setUp()
        self.addCleanup(base.doCleanups)
        self.suite,cfg,gate = base.prepare("llama")
        self.binding = dict(base.binding,policy_sha256="test-policy",mode="direct",node="test",pci="test-pci")
        self.root = base.root/"d3"
        self.stage = base.root/"stage"
        gate_path = self.stage/"llama"/"new"/"gate.json"
        gate_path.parent.mkdir(parents=True)
        save(gate_path,gate)
        command = launch.release_command("d3","llama",self.suite,self.root,self.binding,now=1)
        self.folder = Path(command[command.index("--output")+1])
        self.folder.mkdir()
        workload = self.root/"workload.json"
        self.record = self.folder/"assessment.json"
        # Deliberately untrusted summary using an invalid device ID. The old
        # launcher trusted these labels by themselves. Never write a link.
        self.summary = dict(fixture="PARSER_ONLY",observation_scope="SHARED",
            matched_measurement="real_card",hardware_speedup_claim=False,
            scheduled_multi_request_decode=True,physical_multi_request_decode=False,
            workload_file_sha256=sha(workload),workload_sha256=digest(read(workload)),
            identity=dict(device_authorization=dict(self.binding),manifest_sha256=digest(cfg),
                          card=dict(uuid=self.binding["uuid"]),
                          entry_identity=dict(checkpoint_sha256=gate["checkpoint_sha256"])),
            by_arm=dict(batch=dict(throughput_median=1)),
            diagnostic=dict(batch=dict(physical_decode_widths=[1,1,1])))

    def finish(self,summary):
        save(self.record,summary)
        with patch.object(launch,"save") as links:
            launch.finish_release("d3",self.root,self.stage,"llama",self.binding)
        return links

    def test_matching_verified_summary_is_consumed(self):
        # Isolate the launcher's join. The actual verifier is exercised by
        # the rejection cases below, never mocked on missing-evidence tests.
        with patch.object(d3_benchmark,"verify_suite",create=True,return_value=self.summary) as verify:
            links = self.finish(self.summary)
        verify.assert_called_once_with(self.folder,self.suite,self.binding)
        self.assertEqual(links.call_args.args[0],self.root/"links.json")
        self.assertEqual(links.call_args.args[1]["report_sha256"],sha(self.record))
        self.assertFalse(links.call_args.args[1]["deployment_authorized"])

    def test_summary_without_any_arms_cannot_be_linked(self):
        with self.assertRaises((ValueError, OSError)):
            self.finish(self.summary)

    def test_eight_filenames_without_execution_record_cannot_be_linked(self):
        for stem,arm in ordered_cpu_arms():
            save(self.folder/(stem+".json"),arm)
            (self.folder/(stem+".log")).touch()
        with self.assertRaises((ValueError, OSError)):
            self.finish(self.summary)

    def test_edited_aggregate_or_physical_width_cannot_be_linked(self):
        for key in ("by_arm","diagnostic"):
            data = deepcopy(self.summary)
            if key == "by_arm":
                data[key]["batch"]["throughput_median"] += 1
            else:
                data[key]["batch"]["physical_decode_widths"] = [3]
            with self.subTest(changed=key), patch.object(d3_benchmark,"verify_suite",create=True,
                    return_value=self.summary), self.assertRaises(ValueError):
                self.finish(data)
            self.record.unlink()


class MonitorWindows(unittest.TestCase):
    """Synthetic launch records exercise the verifier only, including a scan across exit."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binding = dict(session_id="offline",issued_at=1,authorization=dict(expires_at=25),
                            minor="6",uuid="synthetic",sm="sm86",limits=dict(min_free_mib=2048))
        self.card = dict(nvidia_smi_mib=8192)
        self.actors = [dict(pid=10,start=3,end=7),dict(pid=11,start=8,end=13)]
        (self.root/"d3.log").write_bytes(b"offline")
        save(self.root/"binding.json",self.binding)
        save(self.root/"d3-launch.json",dict(label="d3",completed=True,pid=9,start=2,end=14,exit_code=0,
             session_id="offline",log_sha256=sha(self.root/"d3.log")))
        self.samples = [dict(root=9,sample_start=when-.25,at=when,uuid="synthetic",minor="6",
                        reading=dict(sm="sm86",util=15,free=4000,total=8192,pids=pids,compute_mode="Default"))
                        for when,pids in [(2.5,[]),(4,[10]),(7.1,[10]),(10,[11]),(13.5,[])]]

    def replay(self,samples=None,actors=None):
        if samples is None:
            samples = self.samples
        (self.root/"live.jsonl").write_text("".join(json.dumps(r)+"\n" for r in samples))
        return supervised(self.root,"d3",self.binding,self.card,actors=self.actors if actors is None else actors)

    def test_sequential_actors_have_non_overlapping_witnesses(self):
        launch_row,obs = self.replay()
        self.assertEqual(9,launch_row["pid"])
        self.assertEqual([(10,2),(11,1)],[(r["pid"],r["active_samples"]) for r in obs])
        for edit in (dict(pid=10),dict(start=6),dict(end=15)):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                self.replay(actors=[self.actors[0],dict(self.actors[1],**edit)])

    def test_wrong_actor_or_device_fails_even_if_tokens_match(self):
        for change in (dict(pids=[10]), dict(pids=[12]), dict(pids=[]),dict(pids=[11,11]),
                       dict(free=2047),dict(total=16384),dict(sm="sm89"),dict(compute_mode="Prohibited")):
            rows = deepcopy(self.samples)
            rows[3]["reading"].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.replay(rows)
        for change in (dict(root=8),dict(minor="4"),dict(uuid="other"),dict(at=15),dict(sample_start=11)):
            rows = deepcopy(self.samples)
            rows[3].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.replay(rows)
        empty = deepcopy(self.samples)
        for row in empty:
            row["reading"]["pids"] = []
        with self.assertRaises(ValueError):
            self.replay(empty,actors=[])
