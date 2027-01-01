"""Synthetic archives exercise only data validation. They grant no device authority."""
from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
import zipfile

from tools import practical_device_evidence as evidence
from tools import practical_kineto as kineto

CARD = dict(device_name="test fixture", sm="sm86", gpu_uuid="a"*32, torch="2.4.1+cu121",
            cuda_build="12.1", pci="0000:01:00.0")
UUID = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
SESSION = "b"*32
POLICY = "c"*64
VERSION = ["d"*40, "e"*40]
GEO = [2, 1, 4]


def save(file, obj):
    file.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf8")
    return evidence.digest(file)


def wire_raw(path, doc):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(dict(device_binding=evidence.binding_tag(doc))))
        archive.writestr("archive/data/0", b"\x01\x02")
    return evidence.digest(path)


def segment(step, pid, *, hf=False):
    tick = step["tick"]
    events = []

    def add(cat, name, ts, dur, **args):
        gpu = cat in {"kernel", "gpu_memcpy"}
        events.append(dict(ph="X", cat=cat, name=name, ts=ts+tick*200, dur=dur,
                           pid=0 if gpu else pid, tid=5 if gpu else step["thread"], args=args))
    add("user_annotation", kineto.STEP+str(tick), 2, 140)
    add("cuda_runtime", "cudaMemcpyAsync", 6, 3, correlation=7)
    add("gpu_memcpy", "Memcpy HtoD (Pinned -> Device)", 9, 5, device=0, stream=6, correlation=7,
        bytes=8*sum(step["q_lengths"]) if hf else 32)
    add("user_annotation", kineto.LAYER+"0", 15, 90)
    for i, (q, pos) in enumerate(zip(step["q_lengths"], step["start_positions"], strict=True)):
        now = 20+i*40
        shapes = [[1,2,q,4], [1,2,pos+q,4], [1,2,pos+q,4]]
        add("cpu_op", kineto.SDPA, now, 35, **{"Input Dims":copy.deepcopy(shapes)})
        add("cpu_op", kineto.FLASH, now+1, 31, **{"Input Dims":copy.deepcopy(shapes)})
        inner = [[b,t,h,d] for b,h,t,d in shapes] + [[],[]]
        add("cpu_op", kineto.INNER, now+2, 20, **{"Input Dims":inner})
        add("cuda_runtime", "cudaLaunchKernel", now+5, 5, correlation=10+i)
        add("kernel", "void pytorch_flash::flash_fwd_kernel<fixture>()", now+38, 5, device=0,
            stream=5, correlation=10+i)
    return dict(deviceProperties=[dict(id=0, name=CARD["device_name"], computeMajor=8, computeMinor=6)],
                traceEvents=events)


def lifecycle(events, step):
    tick = step["tick"]
    page = dict(pool="test", page_id=0, logical_block=0, owner_id=1, generation=1)
    w = dict(transfer_id=f"test:{tick}:unit", nbytes=32, slot=0, operation="layer",
             phase=step["phase"], layer=0)
    def emit(name, **extra):
        events.append(dict(name=name, sequence=len(events), tick=tick, thread=step["thread"],
                           pthread_low=12, host_ns=step["started_ns"]+len(events)+1, **extra))
    if not tick:
        emit("kv_allocate", **page)
    emit("weight_h2d_begin", **w, stream=10, reuse_event_id=5 if tick else None)
    emit("weight_h2d_end", **w, stream=10, event_id=2)
    emit("weight_wait", **w, stream=11, event_id=2)
    write = dict(operation_id=f"write-{tick}", stream=11, pages=[page], layer=0, event_id=3)
    read = dict(operation_id=f"read-{tick}", stream=11, pages=[page], layer=0, event_id=4)
    emit("kv_write", **write)
    emit("kv_stream_wait", **write, target_stream=11)
    emit("kv_last_read", **read)
    emit("weight_retire", **w, stream=11, event_id=5)
    emit("kv_wait", **write)
    emit("kv_wait", **read)
    if tick == 2:
        emit("kv_release", **page)
    step["weight_copies"] = [dict(unit="unit", slot=0, commands=1, fragments=[32], payload_bytes=32)]


def tensors(step, role, *, mismatch=False):
    hf = role == "hf"
    start = step["start_positions"][0]
    q = step["q_lengths"][0]
    out = step["tensors"] = []
    for name in evidence.POINTS + evidence.VISIBLE + (() if hf else evidence.KV) + ("logits",):
        pos, n = (0, start+q) if name in evidence.VISIBLE else (start, q)
        dim = [2 if name in ("q_pre_rope","q_post_rope","attention_out") else 1, 4]
        if name == "hidden":
            dim = [8]
        row = dict(name=name, layer=0, owner=1, stream=11, dtype="torch.bfloat16")
        if name == "logits":
            if role.endswith("-ordinary"):
                if step["selected"][0] is None:
                    continue
                n, pos = 1, start+q-1
            row.update(layer=None, dtype="torch.float32", source_dtype="torch.bfloat16")
            dim = [32]
        hashes = ["f"*64]*n
        if mismatch and name in ("attention_out","logits"):
            hashes[-1] = "e"*64
        out.append(dict(row, shape=[n,*dim], start=pos, sha256=hashes))


def make_doc(role, pid, run_id, start, case_sha, entry_sha, *, fork=False):
    hf = role == "hf"
    fork = fork and role == "free-ordinary"
    steps, events = [], []
    tracks = ("teacher", "free") if hf else ("free" if role.startswith("free") else "teacher",)
    for track in tracks:
        tok = 9 if fork else 5
        words = [1, 2, 3, tok if track == "free" else 4]
        for j, (pos, q) in enumerate([(0, 3), (3, 1)] if hf else [(0, 2), (2, 1), (3, 1)]):
            tick = len(steps)
            step = dict(tick=tick, track=track, phase="prefill" if pos < 3 else "decode",
                        q_lengths=[q], start_positions=[pos], owners=[1], labels=["sample"], thread=pid+100,
                        inputs=[words[pos:pos+q]], selected=[None if pos+q<3 else (tok if pos<3 else 6)],
                        peak=dict(allocated=50, reserved=80), stream=0, stream_ms=.05,
                        started_ns=1_000_000+tick*200_000, ended_ns=1_139_000+tick*200_000)
            if hf:
                step["ordinal"] = j
            else:
                lifecycle(events, step)
            tensors(step, role, mismatch=fork and pos == 2)
            steps.append(step)
    trace = dict(schema=kineto.SCHEMA, segments=[segment(s, pid, hf=hf) for s in steps])
    rows = kineto.replay_trace(trace, steps, layers=1, pid=pid, card=CARD, geometry=GEO, hf=hf)
    peak = dict(scope="model_loaded_through_last_step", allocated=50, reserved=80,
                initial_allocated=20, initial_reserved=40, final_allocated=30, final_reserved=50)
    deliveries = {}
    if role.startswith("free"):
        deliveries["sample"] = dict(scope="client_http_sse_delivery", sample_id="sample", request_id=1,
            status="finished", token_ids=[9 if fork else 5, 6], actual_new_tokens=2,
            client_generation_seconds=.6, client_ttft_seconds=.4, client_tpot_seconds=.1)
    doc = dict(schema=evidence.SCHEMA, role=role, pid=pid, run_id=run_id, session_id=SESSION,
               gpu_uuid=CARD["gpu_uuid"], case_sha256=case_sha, entry_sha256=entry_sha,
               rank=0, world_size=1, device="cuda:0", layers=1, geometry=GEO,
               hidden_size=8, vocab_size=32, steps=steps, events=events, deliveries=deliveries,
               metrics=evidence.metrics(steps, rows), started_ns=start, ended_ns=start+5, peak=peak)
    return doc, trace, evidence._physical(rows, steps)


def make_bundle(folder, *, fork=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    case = dict(schema="cascade.d2.case.v1", case_id="fixture", panel="boundary",
                limits=dict(page_size=16, page_count=2, max_active=1, max_batch_requests=1,
                            max_batch_tokens=2, prefill_chunk_tokens=2, max_context_tokens=8),
                requests=[dict(id="sample", prompt_ids=[1,2,3], forced_ids=[4])])
    entry = dict(native=dict(sm=CARD["sm"]), profile=evidence.PROFILE,
                 limits=case["limits"], checkpoint_sha256="a"*64)
    auth = dict(diagnostic={"test":True}, uuid=UUID, name=CARD["device_name"], pci=CARD["pci"],
                sm=CARD["sm"], session_id=SESSION, policy_sha256=POLICY)
    run = dict(issued_ns=1, created_ns=1, action="run", session_id=SESSION, allocation=auth,
               uuid=UUID, sm=CARD["sm"], head=VERSION[0])
    actors = dict(smoke=1, score=2)
    done = dict(actors=actors, status="NUMERICAL_OR_QUALITY_FAILURE" if fork else "PASS",
                finished_ns=3000, run_sha256=save(folder/"run.json", run),
                monitor_sha256=save(folder/"monitor.jsonl", dict(test=True)))
    case_sha = save(folder/"case.json", case)
    entry_sha = save(folder/"entry.json", entry)
    report = dict(case_id=case["case_id"], card=CARD, checkpoint=entry["checkpoint_sha256"],
                  profile=evidence.PROFILE, scope="PRACTICAL_NUMERICAL_ONLY", commit_tree=VERSION,
                  case_sha256=case_sha, entry_sha256=entry_sha, hf_entry_sha256=entry_sha,
                  captures={}, by_role={}, natural_by_role={})
    files = ("tools/practical_cuda_capture.py", "tools/practical_kineto.py", "tools/d3_capture.py",
             "tools/practical_device_evidence.py", "tools/release_d2_capture.py", "tools/practical_lifecycle.py",
             "tools/d3_operand_proof.py", "layer_streaming/diagnostic_taps.py")
    sources = {f:evidence.digest(evidence.ROOT/f) for f in files}
    cfg = json.dumps(dict(num_hidden_layers=1, hidden_size=8, vocab_size=32, num_attention_heads=2,
                          num_key_value_heads=1, head_dim=4))
    rows = []
    for idx, (group, roles) in enumerate(evidence.GROUPS.items(), 1):
        hf = group == "hf"
        target = folder/group
        target.mkdir()
        pid = actors[group] = idx+20
        run_id = "12345678-1111-2222-3333-123456789012" if hf else f"{idx:032x}"
        meta = dict(session_id=SESSION, policy_sha256=POLICY, case_sha256=case_sha)
        obs = dict(pid=pid, run_id=run_id, started_ns=idx*100, ended_ns=idx*100+90, runtime_sources=sources)
        if hf:
            identity = dict(meta, device=CARD, case=case, dtype="bf16", source=dict(head=VERSION[0],
                tree=VERSION[1], dirty=False), native=dict(sources=sources), reference_profile=entry["profile"],
                entry_checkpoint_sha256=entry["checkpoint_sha256"], argv_schema="native_practical_sdpa_hf_v1",
                entry_manifest_sha256=entry_sha, checkpoint_config_utf8=cfg, layers=1,
                checkpoint={"config.json":hashlib.sha256(cfg.encode()).hexdigest()})
            obs.update(arm="hf", scope="REAL_CUDA_DIAGNOSTIC_NOT_PRODUCTION", identity=identity)
        else:
            save(target/"case.json", case)
            save(target/"entry.json", entry)
            obs.update(meta, card=CARD, scope="DIAGNOSTIC_ONLY", operator=evidence.PROFILE, roles={},
                       entry_sha256=entry_sha, storage="resident", hidden_size=8, commit_tree=VERSION,
                       source=dict(sources=sources))
        for i, role in enumerate(roles):
            doc, trace, physical = make_doc(role, pid, run_id, idx*100+10+i*30, case_sha, entry_sha, fork=fork)
            doc["trace_sha256"] = save(target/(role+".trace.json"), trace)
            doc["raw_sha256"] = wire_raw(target/("raw.pt" if hf else role+".pt"), doc)
            art = dict(device_sha256=save(target/(role+".device.json"), doc), trace_sha256=doc["trace_sha256"])
            if hf:
                obs.update(art, raw_sha256=doc["raw_sha256"])
                report.update(hf_run=run_id, hf_raw_sha256=doc["raw_sha256"])
                done["hf_receipt_sha256"] = save(target/"receipt.json", obs)
                continue
            service = dict(device="cuda:0", dtype="torch.bfloat16", profile=evidence.PROFILE,
                           native=entry["native"], checkpoint_sha256=entry["checkpoint_sha256"],
                           phase_providers=dict(prefill="gather_sdpa_prefill", decode=evidence.PROFILE),
                           production_admitted=False)
            obs["roles"][role] = dict(art, digest=doc["raw_sha256"], events=len(doc["steps"]),
                                      end_pages=0, physical=physical, entry=service)
            report["captures"][role] = dict(run=run_id, pid=pid, digest=doc["raw_sha256"], physical=physical)
            bad = fork and role == "free-ordinary"
            if role.startswith("free"):
                report["natural_by_role"][role] = dict(sample=dict(candidate_tokens=[9 if bad else 5, 6],
                    hf_tokens=[5,6], first_divergent_generated_index=0 if bad else None,
                    same_prefix_rows=3 if bad else 4))
            phases = Counter()
            for pos in range(2 if role.endswith("-ordinary") else 0, 3 if bad else 4):
                phase = "prefill" if pos < 3 else "decode"
                token = 5 if pos < 3 else 6
                rows.append(dict(role=role, owner="sample", phase=phase, position=pos, bitwise=not bad,
                                 candidate=9 if bad else token, hf=token, max_abs=.1 if bad else 0.,
                                 first_outside=None))
                phases[phase] += 1
            report["by_role"][role] = {k:dict(rows=v) for k,v in phases.items()}
        if not hf:
            sha = save(target/"observed.json", obs)
            for role in roles:
                report["captures"][role]["observed_sha256"] = sha
    (folder/"score").mkdir()
    stream = folder/"score"/"rows.jsonl"
    stream.write_text("".join(json.dumps(x)+"\n" for x in rows), encoding="utf8")
    done["rows_sha256"] = report["rows_sha256"] = evidence.digest(stream)
    done["report_sha256"] = save(folder/"score"/"report.json", report)
    save(folder/"complete.json", done)
    return case, entry


class KinetoReview(unittest.TestCase):
    def setUp(self):
        self.step = dict(tick=0, owners=[1, 2], thread=2, q_lengths=[2,3], start_positions=[1,2])
        self.segment = segment(self.step, 1)

    def replay(self, part):
        return kineto.replay_trace(dict(schema=kineto.SCHEMA, segments=[part]), [self.step],
                                   layers=1, pid=1, card=CARD, geometry=GEO)[0]

    def test_two_owners_each_launch_a_width_one_kernel(self):
        row = self.replay(kineto.select_segment(self.segment))
        self.assertEqual(row["logical_batch"], 2)
        self.assertEqual([o["physical_width"] for o in row["operations"]], [1,1])
        self.assertEqual([o["owner"] for o in row["operations"]], [1,2])
        self.assertEqual(kineto.layer_proofs(row)[0]["ops"], {kineto.FLASH:2, kineto.INNER:2})

    def test_missing_gpu_activity_is_not_pruned_with_its_launch(self):
        self.segment["traceEvents"].pop()
        with self.assertRaisesRegex(ValueError, "GPU activity"):
            self.replay(kineto.select_segment(self.segment))

    def test_reject_wrong_leaf_launch_device_and_time(self):
        cases = [
            ("kernel", dict(name="  unknown ")), ("kernel", dict(ts=5)),
            ("kernel", dict(ts=1000000)), ("gpu_memcpy",dict(ts=1000000)),
            ("kernel",dict(dur=0)), ("kernel",dict(dur=float("nan"))),
            ("kernel",dict(args=dict(device=1,stream=0,correlation=10))),
            ("kernel",dict(args=dict(device=0,stream=0,correlation=11))),
            ("cudaLaunchKernel", dict(ts=80)), ("cudaLaunchKernel", dict(tid=7)),
            (kineto.SDPA, dict(args={"Input Dims":[[2,2,2,4]]*3})),
            (kineto.INNER, dict(args={"Input Dims":[[2,2,2,4]]*3+[[1],[1]]})),
            (kineto.FLASH, dict(name="aten::_scaled_dot_product_unknown")),
            ("cudaMemcpyAsync", dict(pid=7)), ("gpu_memcpy",dict(args=dict(device=0,stream=5,correlation=7))),
        ]
        for selector, update in cases:
            with self.subTest(selector=selector, update=update):
                part = copy.deepcopy(self.segment)
                e = next(e for e in part["traceEvents"] if selector in (e["cat"], e["name"]))
                e.update(update)
                with self.assertRaises(ValueError):
                    self.replay(part)


class DeviceEvidence(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.case, self.entry = make_bundle(self.folder)

    def review(self):
        return evidence.validate_device_evidence(self.folder, case=self.case, entry=self.entry)

    def test_all_roles_and_same_card(self):
        report = self.review()
        self.assertTrue(report["passed"])
        self.assertTrue(report["numerical_and_quality_pass"])
        self.assertEqual(report["scope"], "DEVICE_EVIDENCE_ONLY")
        self.assertFalse(report["qualification"])
        self.assertEqual(report["roles"].keys(), evidence.ROLES | {"hf"})
        self.assertEqual(report["comparison"]["teacher"]["sample"]["scored_rows"],
                         {"prefill":3, "decode":1})
        self.assertEqual(report["comparison"]["teacher-ordinary"]["sample"]["scored_rows"],
                         {"prefill":1, "decode":1})
        self.assertEqual(report["roles"]["teacher"]["metrics"]["teacher"]["prefill"]["h2d_bytes"], 64)
        self.assertEqual(report["roles"]["free"]["deliveries"]["sample"]["client_tpot_seconds"], .1)
        self.assertEqual(evidence.validate_device_evidence(self.folder), report)
        for group in evidence.GROUPS:
            self.assertTrue(evidence.validate_device_stage(self.folder/group, case=self.case,
                                                           entry=self.entry)["passed"])

    def test_fork_included_once_and_no_new_decode_denominator(self):
        self.folder = self.folder/"fork"
        make_bundle(self.folder, fork=True)
        report = self.review()
        self.assertEqual(report["status"], "NUMERICAL_OR_QUALITY_FAILURE")
        self.assertTrue(report["evidence_complete"])
        self.assertFalse(report["numerical_and_quality_pass"])
        self.assertFalse(report["qualification"])
        details = report["comparison"]["free-ordinary"]["sample"]
        self.assertEqual(details["scored_rows"], {"prefill":1})
        self.assertEqual(details["same_prefix_inputs"], 3)
        self.assertEqual(details["first_divergent_generated_index"], 0)
        self.assertEqual(details["first_tensor_by_phase"]["prefill"]["name"], "attention_out")
        self.assertEqual(details["first_top1"]["prefill"]["position"], 2)
        self.assertFalse(report["comparison"]["free"]["sample"]["first_top1"])

    def test_wrong_actor_receipt_lease_or_raw_bytes(self):
        for name, change in (
            ("complete.json", lambda x: x["actors"].update(hf=x["actors"]["teacher"])),
            ("run.json", lambda x: x.update(uuid="GPU-0")),
            ("run.json", lambda x: x["allocation"].pop("diagnostic")),
            ("hf/receipt.json", lambda x: x["identity"].update(session_id="0"*32)),
            ("teacher/observed.json", lambda x: x["roles"].pop("teacher-ordinary")),
            ("s1/observed.json", lambda x: x.update(pid=500)),
            ("s2/observed.json", lambda x: x["card"].update(gpu_uuid="9"*32)),
            ("score/report.json", lambda x: x["by_role"].pop("serial2")),
        ):
            path = self.folder/name
            initial = path.read_bytes()
            with self.subTest(file=name):
                obj = json.loads(initial)
                change(obj)
                save(path, obj)
                try:
                    with self.assertRaises(ValueError):
                        self.review()
                finally:
                    path.write_bytes(initial)
        for name in ("hf/raw.pt","teacher/teacher.pt","s2/serial2.trace.json","free/free.device.json"):
            path = self.folder/name
            data = path.read_bytes()
            path.write_bytes(data+b" ")
            with self.subTest(file=name), self.assertRaises(ValueError):
                self.review()
            path.write_bytes(data)

    def test_rehashed_stage_still_checks_the_actual_payload(self):
        group = self.folder/"teacher"
        for fn in (lambda x:x["steps"][0].update(owners=[2]),
                   lambda x:x["steps"][0].update(phase="decode"),
                   lambda x:x["steps"][0]["tensors"].pop(0),
                   lambda x:x["steps"][1].update(start_positions=[1]),
                   lambda x:x["steps"][1].update(inputs=[[22]]),
                   lambda x:x["steps"][1]["weight_copies"][0].update(fragments=[16]),
                   lambda x:x["steps"][0]["tensors"][-2].update(sha256=["e"*64]*2),
                   lambda x:x["steps"][0]["peak"].update(reserved=0),
                   lambda x:x["metrics"]["teacher"]["decode"].update(physical_widths=[2]),
                   lambda x:x["events"][0].update(generation=99),
                   lambda x:x["events"][1].update(thread=4433, pthread_low=77),
                   lambda x:x.update(rank=1)):
            doc = evidence._load(group/"teacher.device.json")
            obs = evidence._load(group/"observed.json")
            original = copy.deepcopy(doc)
            fn(doc)
            # Rebuild even the synthetic internal raw binding to isolate the semantic checks.
            doc["raw_sha256"] = wire_raw(group/"teacher.pt", doc)
            obs["roles"]["teacher"].update(device_sha256=save(group/"teacher.device.json", doc),
                                            digest=doc["raw_sha256"])
            save(group/"observed.json", obs)
            with self.subTest(change=fn), self.assertRaises(ValueError):
                evidence.validate_device_stage(group, case=self.case, entry=self.entry)
            save(group/"teacher.device.json", original)

    def test_raw_binding_changed_despite_updated_json_hash(self):
        group = self.folder/"s1"
        doc = evidence._load(group/"serial.device.json")
        doc["steps"][0]["tensors"][0]["sha256"][0] = "a"*64
        obs = evidence._load(group/"observed.json")
        obs["roles"]["serial"].update(device_sha256=save(group/"serial.device.json", doc))
        save(group/"observed.json", obs)
        with self.assertRaisesRegex(ValueError, "raw archive"):
            evidence.validate_device_stage(group, case=self.case, entry=self.entry)

    def test_progress_is_durable_but_does_not_qualify(self):
        from tools.practical_cuda_capture import ObservationJournal
        group = self.folder/"teacher"
        doc = evidence._load(group/"teacher.device.json")
        journal = ObservationJournal(group, doc)
        step = doc["steps"][0]
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with journal.protect():
                journal.start(step)
                journal.commit(step, 10)
                journal.segment(segment(step, doc["pid"]))
                raise RuntimeError("injected")
        self.assertEqual(evidence._load(journal.root/"failure.json")["completed_segments"], 1)
        self.assertTrue((journal.root/"segment-000000.json").is_file())
        self.assertEqual(evidence._load(journal.root/"step-000000.json")["owners"], [1])
        self.assertFalse(list(journal.root.glob("*.partial")))
        with self.assertRaises(ValueError):
            self.review()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU tensor archive")
    def test_real_cpu_torch_archive(self):
        import torch
        doc = dict(role="hf")
        raw = self.folder/"cpu.pt"
        torch.save(dict(logits=torch.ones(2, device="cpu"), device_binding=evidence.binding_tag(doc)), raw)
        evidence._raw_binding(raw, doc)


if __name__ == "__main__":
    unittest.main()
