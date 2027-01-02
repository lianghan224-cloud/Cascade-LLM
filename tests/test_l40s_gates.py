"""Offline contract fixtures for check_artifacts. No launcher, Torch or CUDA.

Temporary files use an invalid device identifier and inert marker bytes. The
tests exercise parsing and cross-file integrity only, never hardware admission.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tests.test_l40s_device import lifecycle_rows
from tests.test_l40s_large import contract_rows
from tools.l40s_rental import check_artifacts
from tools.l40s_large import _verify_steps


def write(path, data):
    if not isinstance(data, bytes):
        data = json.dumps(data, allow_nan=False).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def device(root):
    events, steps = lifecycle_rows()
    deps = dict(events=events, steps=steps, streams=dict(writer=1, attention=2, query=3))
    native = dict(writer=dict(target="sm89", ptx_sha256=write(root/"writer.ptx", b"offline fixture")),
                  routing=dict(total_calls=8, fallback_calls=0, configured_prefill_calls=4),
                  checks=[dict(layer=i % 2) for i in range(8)],
                  dependencies_sha256=write(root/"dependencies.json", deps),
                  dependencies=dict(cross_stream_waits=4, completed_operations=16, reused_pages=2))
    write(root/"pcie.csv", b"fixture, 00000000:10:00.0, NVIDIA L40S, 4, 4, 16, 16, 46068\n")
    pcie = dict(uuid="fixture", pci="00000000:10:00.0", generation=4,
                max_generation=4, width=16, max_width=16, memory_mib=46068)
    h2d = dict(samples_ms=[1., 2., 3., 2., 2.], bytes_per_copy=16777216, warmup_copies=1,
               pinned=True, aggregate_GB_s=8.388608)
    activity = dict(trace_sha256=write(root/"kineto.json", {"fixture": True}),
                    attention=[dict(layer=i % 2, owner=i//4 + 1) for i in range(8)],
                    pinned_h2d=[dict(nbytes=16777216, correlation=10+i) for i in range(6)],
                    writer_kernels=[dict(name="append_kv_u16", correlation=i+1) for i in range(8)])
    from tests.test_t07_runtime import chrome
    from tools.t07_device import activity as replay, LIMITS
    trace=chrome()
    for e in trace["traceEvents"]:
        e["pid"]=42
    (root/"dense").mkdir()
    probe=dict(trace_sha256=write(root/"dense/kineto.json",trace),launches=replay(trace,42),
               limits=LIMITS,max_errors=dict.fromkeys(LIMITS,0.),qualification=False)
    return dict(name="NVIDIA L40S", mode="rental", bf16=True, nvml_pid=42, driver="525.60.13",
                dense_probe=probe,
                libraries=dict(nvrtc=dict(version=[12, 1]), cupti=dict(api_version=18)),
                memory=dict(torch_peak_allocated=1 << 25, final_free_bytes=44 << 30),
                native=native, activity=activity, pcie=pcie, h2d=h2d)


def large(root):
    rows, steps = [], []
    for i in range(3):
        row, _, _, embedding = contract_rows(i)
        rows.append(dict(row, store_generation=1, runtime_instance="fixture"))
        steps.append(dict(phase=row["phase"], token_id=i, elapsed_s=i+1, step_s=1,
                          transformer_h2d_bytes=row["payload_bytes"], embedding_h2d_bytes=embedding,
                          completed_weight_h2d_bytes=row["payload_bytes"]+embedding,
                          transformer_copy_commands=320, physical_pcie_bytes=None))
    run = dict(steps=steps, done=dict(status="finished", finish_reason="length", output_tokens=3),
               writer_completed=240, completed_weight_h2d_bytes=410708377600, physical_pcie_bytes=None,
               attention=dict(total_calls=240, configured_prefill_calls=80, fallback_calls=0,
                              pending_calls=0, unresolved_error_calls=0, failed_calls=0),
               transfers_sha256=write(root/"transfers.json", rows), request_elapsed_s=3.1, ttft_s=1)
    plan = dict(service_plan_sha256=write(root/"service-plan.json", {"fixture": True}),
                planned=dict(total_request_h2d_bytes=410708377600, full_resident_layers=0,
                             prefill_h2d_bytes=136904179712, decode_h2d_bytes=136902098944),
                budget=dict(gpu_total_bytes=8903998748))
    shutdown = dict(event="service_shutdown", rank=0, kv_allocated_pages=0)
    return dict(mode="rental", action="run", weight_content_verified=True, pins_sha256="c"*64,
                plan=plan, run=run, service_log_sha256=write(root/"service.jsonl", shutdown))


def compute(root):
    panels = {}
    modes = ["requestwise", "packed_live_rows"]
    for model in ("llama", "qwen"):
        panel = root/model
        panel.mkdir()
        runs = {}
        for mode in modes:
            logits = write(panel/(mode+".pt"), ("offline marker " + model + mode).encode())
            capture = write(panel/(mode+".json"), dict(mode=mode, logits_sha256=logits))
            runs[mode] = dict(logits_sha256=logits, capture_sha256=capture)
        rows = [dict(request_id=r, output_index=i, phase="decode" if i else "prefill",
                     requestwise=r, packed_live_rows=r) for i in range(4) for r in range(1, 4)]
        comparison = dict(passed=True, rows=rows, top1_differences=[])
        write(panel/"comparison.json", comparison)
        panels[model] = dict(projected_rows=12, runs=runs, comparison=comparison)
    return dict(name="NVIDIA L40S", scene="p128", scope="G4_DIAGNOSTIC_ONLY",
                suite_sha256="d"*64, modes=modes, panels=panels)


class SavedStepReplay(TestCase):
    def replay(self, change=None):
        with TemporaryDirectory() as path:
            root = Path(path)
            run = large(root)["run"]
            rows = json.loads((root/"transfers.json").read_bytes())
        tokens = list(range(128))
        body = dict(request_id=1, prompt_tokens=tokens, eos_token_ids=[], seed=0,
                    sampling=dict(max_new_tokens=3, temperature=0, top_k=1))
        work = dict(calls=[], physical_work=[])
        for i in range(3):
            work["calls"].append(dict(tick=i, owners=[1], request_ids=[1], selected=[i],
                                      phase="decode" if i else "prefill",
                                      ids=[[i-1] if i else list(tokens)],
                                      positions=[[127+i] if i else list(tokens)]))
            work["physical_work"].append(dict(counters=contract_rows(i)[1]))
        if change is not None:
            change(work, rows, run)
        _verify_steps(work, rows, body, run)

    def test_replay_binds_tokens_positions_counter_deltas_and_elapsed_time(self):
        self.replay()
        for change in (lambda w, r, x: w["calls"][1].update(ids=[[999]]),
                       lambda w, r, x: w["calls"][2].update(positions=[[128]]),
                       lambda w, r, x: w["calls"][0].update(selected=[1]),
                       lambda w, r, x: w["physical_work"][1]["counters"].update(capture_errors=1),
                       lambda w, r, x: r[0]["entries"][2].update(events=[]),
                       lambda w, r, x: x["steps"][2].update(step_s=0),
                       lambda w, r, x: x["steps"][1].update(completed_weight_h2d_bytes=1),
                       lambda w, r, x: x.update(ttft_s=0)):
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                self.replay(change)


class ArtifactGates(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.identity = dict(uuid="fixture", sm="sm89", session_id="a"*32, policy_sha256="b"*64)
        self.binding = dict(self.identity, mode="rental", name="NVIDIA L40S", pci="0000:10:00.0",
                            limits=dict(min_free_mib=2048), diagnostic=dict(run_large=True, compute_compare=True))
        self.config = dict(pins_sha256="c"*64, suite_sha256="d"*64)
        # The controller must call each deeper replay exactly once on admission.
        # The fixtures here deliberately contain no real traces, weights or logits.
        self.replays = {}
        for stage, target in (("device", "tools.l40s_rental.check_native"),
                              ("large", "tools.l40s_large.verify_saved"),
                              ("compute", "tools.l40s_compute.verify_saved")):
            stub = patch(target, return_value=None)
            self.replays[stage] = stub.start()
            self.addCleanup(stub.stop)

    def check(self):
        check_artifacts(self.folder, self.stage, self.binding, self.config)

    def baseline(self, factory):
        self.stage = factory.__name__
        self.root = self.folder/self.stage
        self.root.mkdir()
        self.log = self.folder/(self.stage+".log")
        self.launch = self.folder/(self.stage+"-launch.json")
        self.result = self.root/"result.json"
        write(self.launch, dict(label=self.stage, pid=42, completed=True, exit_code=0,
                                session_id=self.identity["session_id"], log_sha256=write(self.log, b"fixture")))
        write(self.result, dict(self.identity, schema=f"cascade.l40s.{self.stage}.v1", status="PASS",
                                qualification=False, pid=42, **factory(self.root)))
        self.check()
        extra = (self.binding,) if self.stage == "device" else ()
        self.replays[self.stage].assert_called_once_with(self.root, json.loads(self.result.read_bytes()), *extra)

    def test_inner_replay_rejection_propagates_to_controller(self):
        for stage in (device, large, compute):
            self.baseline(stage)
            self.replays[self.stage].side_effect = ValueError("invalid inner evidence")
            with self.assertRaisesRegex(ValueError, "invalid inner evidence"):
                self.check()

    def reject_changes(self, changes, path=None):
        path = path or self.result
        original = path.read_bytes()
        for key, replacement in changes.items():
            with self.subTest(stage=self.stage, file=path.name, field=key):
                data = current = json.loads(original)
                *parents, field = key.split(".")
                for part in parents:
                    current = current[part]
                self.assertIn(field, current)
                current[field] = replacement
                write(path, data)
                try:
                    with self.assertRaises(ValueError):
                        self.check()
                finally:
                    path.write_bytes(original)

    def reject_file_changes(self, paths):
        for path in paths:
            with self.subTest(stage=self.stage, path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                try:
                    with self.assertRaises(ValueError):
                        self.check()
                finally:
                    path.write_bytes(original)
        self.check()

    def test_launch_report_identity_and_no_failure_for_each_stage(self):
        for stage in (device, large, compute):
            self.baseline(stage)
            self.reject_changes(dict(session_id="other", pid=43, uuid="other", sm="sm86",
                                     policy_sha256="f"*64, schema="wrong", status="PLAN_ONLY",
                                     qualification=True))
            self.reject_changes(dict(session_id="other", pid=43, completed=False, exit_code=1,
                                     label="other"), self.launch)
            self.reject_file_changes([self.log])
            write(self.root/"failure.json", dict(status="FAIL"))
            with self.assertRaisesRegex(ValueError, "unverified launch"):
                self.check()

    def test_g0_device_link_runtime_and_measured_bandwidth(self):
        self.baseline(device)
        self.reject_changes({"mode": "direct", "name": "NVIDIA L40", "bf16": False, "nvml_pid": 99,
                             "driver": "525.60.12", "libraries.nvrtc.version": [12, 0],
                             "libraries.cupti.api_version": 0, "pcie.width": 8,
                             "h2d.samples_ms": [1, 2, 3, 4, 0], "h2d.aggregate_GB_s": 99.0,
                             "memory.torch_peak_allocated": 0, "memory.final_free_bytes": (2048 << 20) - 1})
        link = self.root/"pcie.csv"
        link.write_bytes(link.read_bytes().replace(b"fixture", b"other"))
        with self.assertRaises(ValueError):
            self.check()

    def test_dense_trace_cannot_be_replaced_or_omitted(self):
        self.baseline(device)
        path=self.root/"dense/kineto.json"
        path.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.check()

    def test_g1_complete_native_evidence(self):
        self.baseline(device)
        report = json.loads(self.result.read_bytes())
        self.reject_changes({"native.writer.target": "sm86", "native.routing.total_calls": 7,
                             "native.routing.fallback_calls": 1, "native.routing.configured_prefill_calls": 3,
                             "native.checks": report["native"]["checks"][:-1],
                             "native.dependencies.cross_stream_waits": 3,
                             **{"activity."+key: report["activity"][key][:-1]
                                for key in ("attention", "writer_kernels", "pinned_h2d")}})
        self.reject_file_changes([self.root/name for name in ("writer.ptx", "kineto.json", "dependencies.json")])

    def test_g1_replay_rejects_wrong_event_target_even_with_matching_digest(self):
        self.baseline(device)
        deps = self.root/"dependencies.json"
        raw = json.loads(deps.read_bytes())
        wait = next(e for e in raw["events"] if e["name"] == "kv_stream_wait")
        wait["target_stream"] = raw["streams"]["writer"]
        report = json.loads(self.result.read_bytes())
        report["native"]["dependencies_sha256"] = write(deps, raw)
        write(self.result, report)
        with self.assertRaisesRegex(ValueError, "unmatched KV dependency"):
            self.check()

    def test_g3_full_run_with_three_forward_steps_and_pinned_inputs(self):
        self.baseline(large)
        self.reject_changes({"action": "plan", "mode": "direct", "weight_content_verified": False,
                             "pins_sha256": "e"*64, "run.completed_weight_h2d_bytes": 1,
                             "plan.planned.prefill_h2d_bytes": 1, "plan.planned.decode_h2d_bytes": 1,
                             "run.physical_pcie_bytes": 410708377600, "run.writer_completed": 239,
                             "run.attention.total_calls": 239, "run.attention.fallback_calls": 1,
                             "run.steps": [], "run.done.status": "cancelled",
                             "run.done.output_tokens": 2, "run.done.finish_reason": "eos"})
        self.reject_file_changes([self.root/name for name in
                                  ("service-plan.json", "service.jsonl", "transfers.json")])
        report = json.loads(self.result.read_bytes())
        report["plan"]["planned"]["total_request_h2d_bytes"] = 1
        report["run"]["completed_weight_h2d_bytes"] = 1
        write(self.result, report)
        with self.assertRaises(ValueError):
            self.check()

    def test_g4_both_models_each_require_two_modes_and_twelve_selected_rows(self):
        self.baseline(compute)
        self.reject_changes({"scope": "release", "scene": "p256", "suite_sha256": "e"*64, "panels": {}})
        for model in ("llama", "qwen"):
            self.reject_changes({f"panels.{model}.projected_rows": 11,
                                 f"panels.{model}.comparison.passed": False,
                                 f"panels.{model}.comparison.rows": []})
            panel = self.root/model
            self.reject_changes({"passed": False}, panel/"comparison.json")
            self.reject_file_changes([panel/(mode+suffix) for mode in ("requestwise", "packed_live_rows")
                                      for suffix in (".json", ".pt")])

    def test_g4_shortened_denominator_rejected_even_if_both_documents_agree(self):
        self.baseline(compute)
        report = json.loads(self.result.read_bytes())
        panel = report["panels"]["qwen"]
        panel["comparison"]["rows"].pop()
        panel["projected_rows"] = len(panel["comparison"]["rows"])
        write(self.root/"qwen"/"comparison.json", panel["comparison"])
        write(self.result, report)
        with self.assertRaisesRegex(ValueError, "denominator"):
            self.check()
