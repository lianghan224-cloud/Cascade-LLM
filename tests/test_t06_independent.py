"""Synthetic counterexamples only. No real execution or release is asserted."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tests.test_compute89_evidence import fixture, fixture_plan
from tools import t06_gemm_proof as proof
from tools.practical_device_evidence import _projection_evidence, validate_gemm_shapes


class ReplayCounterexamples(TestCase):
    def test_untrusted_report_and_observation_do_not_supply_the_plan(self):
        doc, plan = fixture(), fixture_plan()
        receipt = proof.plan_receipt(plan)
        doc["gemm_plan"] = deepcopy(receipt)
        self.assertEqual(validate_gemm_shapes(doc, plan=plan)["head_calls"], 2)
        for missing in (None, receipt, doc):
            with self.subTest(missing=type(missing)), self.assertRaises(ValueError):
                validate_gemm_shapes(doc, "streamed", plan=missing)
        doc["gemm_plan"]["budget"]["gpu_weight_bytes"] = 1
        with self.assertRaises(ValueError):
            validate_gemm_shapes(doc, "streamed", plan=plan)

    def test_coherently_retiled_vocabulary_and_rewritten_intermediate(self):
        plan = fixture_plan()
        for first in range(1, 11):
            doc = fixture()
            for event, start, n in zip(doc["events"][-2:], (0, first), (first, 11-first)):
                event["vocab_start"] = start
                event["weight_shape"][0] = event["output_shape"][-1] = event["n"] = n
            if first == 8:
                self.assertEqual(validate_gemm_shapes(doc, plan=plan)["head_calls"], 2)
            else:
                with self.subTest(first=first), self.assertRaises(ValueError):
                    validate_gemm_shapes(doc, plan=plan)
        for self_reported in (None, 32, 40):
            doc = fixture()
            if self_reported is not None:
                doc["intermediate_size"] = self_reported
            for event in doc["events"][4:6]:
                event["weight_shape"][0] = event["output_shape"][-1] = event["n"] = 40
            down = doc["events"][6]
            down["weight_shape"][1] = down["input_shape"][-1] = down["k"] = 40
            with self.subTest(claim=self_reported), self.assertRaises(ValueError):
                validate_gemm_shapes(doc, plan=plan)

    def test_coherent_owner_schedule_and_logit_forgeries(self):
        for key in ("owner", "length", "phase", "logit", "logit_shape", "bool", "duplicate"):
            doc = fixture()
            step, events = doc["steps"][0], doc["events"]
            if key == "owner":
                step["owners"][1] = 77
                for e in events[:7]:
                    e["owner_ids"][1] = 77
            if key == "length":
                step["q_lengths"] = [2, 3, 1]
                for e in events[:7]:
                    e["rows_per_owner"] = [2, 3, 1]
            if key == "phase":
                step["phase"] = "decode"
                for e in events:
                    e["phase"] = "decode"
            if key == "logit":
                step["tensors"][0]["owner"] = 7
                for e in events[-2:]:
                    e["owner_ids"][0] = 7
            if key == "logit_shape":
                step["tensors"][0]["shape"][1] = 10
            if key == "bool":
                events[2]["b"] = True
            if key == "duplicate":
                doc["steps"] *= 2
                doc["events"] *= 2
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_gemm_shapes(doc, "streamed", plan=fixture_plan())

    def test_sm86_history_cannot_certify_sm89(self):
        old = dict(steps=[{}], events=[])
        for card, entry in (("sm86", "sm89"), ("sm89", "sm86"), ("sm89", "sm89")):
            with self.subTest(card=card, entry=entry), self.assertRaises(ValueError):
                _projection_evidence(old, {}, dict(card=dict(sm=card)),
                                     dict(native=dict(sm=entry)), {}, "teacher")
        self.assertIsNone(_projection_evidence(old, {}, dict(card=dict(sm="sm86")),
                                               dict(native=dict(sm="sm86")), {}, "teacher"))
        for stale in (dict(old, gemm_schema="cascade.dense.linear.v1"),
                      dict(old, steps=[dict(precision={})]), dict(old, gemm_plan={})):
            with self.assertRaises(ValueError):
                _projection_evidence(stale, {}, dict(card=dict(sm="sm86")),
                                     dict(native=dict(sm="sm86")), {}, "teacher")


def _p128():
    return dict(limits=dict(max_batch_requests=3, max_active=3, max_batch_tokens=192,
                            prefill_chunk_tokens=64, page_size=16, page_count=64),
                requests=[dict(prompt_ids=[i] * n, forced_ids=[81, 82, 83])
                          for i, n in enumerate((127, 128, 129))])


class IndependentArithmetics(TestCase):
    def test_scheduler_and_selection_are_fixed_before_observation(self):
        case = _p128()
        wanted = [
            ("prefill", (1, 2, 3), (64, 64, 64), (0, 0, 0)),
            ("prefill", (1, 2, 3), (63, 64, 64), (1, 1, 0)),
            ("decode", (1, 2), (1, 1), (1, 1)),
            ("prefill", (3,), (1,), (1,)),
            ("decode", (1, 2, 3), (1, 1, 1), (1, 1, 1)),
            ("decode", (1, 2, 3), (1, 1, 1), (1, 1, 1)),
            ("decode", (3,), (1,), (1,)),
        ]
        for role in ("g4", "teacher-ordinary", "free-ordinary"):
            steps = proof._schedule(case, role)
            self.assertEqual([(x.phase, x.owners, x.lengths, x.outputs) for x in steps], wanted)
            self.assertEqual(steps[2].tokens, ((81,), (81,)))
            self.assertEqual(steps[3].starts, (128,))
            self.assertEqual(steps[-1].selected, ((3, 3),))
        for role in ("teacher", "free", "serial", "serial2"):
            steps = proof._schedule(case, role)
            self.assertEqual(len(steps), 16 if role.startswith("serial") else 7)
            self.assertTrue(all(t.outputs == t.lengths for t in steps))

    def test_delayed_admission_cancel_and_serial_isolation(self):
        case = _p128()
        case["limits"].update(max_active=2, max_batch_requests=2)
        case["requests"][0]["cancel_tick"] = 1
        case["requests"][2]["admit_tick"] = 1
        interleaved = proof._schedule(case, "teacher-ordinary")
        self.assertEqual(interleaved[0].owners, (1, 2))
        self.assertEqual(interleaved[1].owners, (2, 3))
        self.assertEqual(interleaved[1].starts, (64, 0))
        self.assertNotIn(1, [i for t in interleaved[1:] for i in t.owners])
        self.assertEqual(len(proof._schedule(case, "serial2")), 16)

    def test_fixed_8b_shapes_slots_and_phase_tiles(self):
        limits = dict(page_count=64, page_size=16, max_batch_size=3, prefill_chunk_tokens=64,
                      slots=2, prefetch_depth=2, vocab_chunk_mib=4, host_budget_mib=102400,
                      pinned_budget_mib=512, gpu_weight_budget_mib=4096, safety_margin_mib=1024)
        native = dict(max_context=133, prefill_batch_tokens=192, workspace_mib=128)
        for model in proof._MODELS:
            weights = proof._weights(model)
            units, chunk, slot, budget = proof._placement(model, weights, limits, native, "requestwise")
            self.assertEqual(len(weights), 291 if model.family == "llama" else 399)
            self.assertEqual(len(units), 4 * model.layers)
            self.assertEqual(chunk, 512)
            self.assertEqual(slot, 4 * model.hidden * model.intermediate)
            self.assertEqual(units[0][1][0][2], 4 * model.vocab * model.hidden)
            self.assertEqual(budget["gpu_transfer_slots_bytes"], 2 * slot)
            self.assertEqual([s[4] for s in units[0][1]], [0, 33554432, 41943040])
            self.assertEqual(len({s[0] for _, shards in units for s in shards}), 7 * model.layers)
            packed = proof._placement(model, weights, limits, native, "packed_live_rows")[-1]
            self.assertEqual(budget["gpu_total_bytes"] - packed["gpu_total_bytes"],
                             4 * model.intermediate * 192)
            for field in ("pinned_budget_mib", "gpu_weight_budget_mib", "host_budget_mib"):
                with self.assertRaises(ValueError):
                    proof._placement(model, weights, dict(limits, **{field: 1}), native, "requestwise")
            for phase, expected in (("prefill", 8192), ("decode", 4096)):
                width = proof._tile(model.storage, model.hidden, model.vocab, chunk, slot, phase)
                if model.family == "llama":
                    self.assertEqual(width, 128256)
                else:
                    self.assertEqual(width, expected)
                    self.assertEqual(model.vocab % width, 4480 if phase == "prefill" else 384)


def _ledger_fixture(role="g4"):
    """Independently hand-specified small transfer, including one partial LM-head tile."""
    plan = fixture_plan(device="cuda:0")
    starts = (0, 2, 4)
    tick = replace(plan.steps[0], starts=starts, selected=((31, 0), (5, 0)),
                   tokens=((1, 2, 3), (4, 1), (2,)))
    unit = ("layer_0000.qkv", (("q", "bfloat16", 0, 128, 0),
                               ("k", "bfloat16", 128, 64, 128),
                               ("v", "bfloat16", 192, 64, 192)))
    plan = replace(plan, role=role, steps=(tick,), slots=2, units=(unit,))
    doc = fixture()
    doc.update(device="cuda:0", role=role, intermediate_size=32, gemm_plan=proof.plan_receipt(plan))
    for event in doc["events"]:
        event["device"] = "cuda:0"
    entry = dict(unit="layer_0000.qkv", slot=0, commands=1, payload_bytes=256,
                 events=["copy_record", "compute_wait", "compute_record", "coordinator_drained"],
                 shards=[["q", "bfloat16", 0, 128, 0], ["k", "bfloat16", 128, 64, 128],
                         ["v", "bfloat16", 192, 64, 192]],
                 consumers={k: [[[31, 7, 5], 6]] for k in ("q", "k", "v")})
    ledger = dict(phase="prefill", device="cuda:0", store_generation=1, runtime_instance="f"*32,
                  checked_physical_pcie=False, entries=[entry], resident_units=[],
                  scope="streamed_transformer_units_only", store_mode="pinned_staging",
                  request_ids=[31, 7, 5], starts=[0, 2, 4], expected_units=1, actual_units=1,
                  commands=1, payload_bytes=256)
    step = doc["steps"][0]
    step.update(transfers=ledger, start_positions=[0, 2, 4], selected_rows=[[31, 0], [5, 0]],
                submitted=[[1, 2, 3], [4, 1], [2]], positions=[[0, 1, 2], [2, 3], [4]],
                inputs=[[1, 2, 3], [4, 1], [2]], vocab_slot_bytes=384, vocab_chunk_rows=4,
                weight_copies=[dict(unit="layer_0000.qkv", slot=0, commands=1, payload_bytes=256,
                                    fragments=[256])])
    return doc, plan


class PhysicalCounterexamples(TestCase):
    def test_replay_g2_and_g4_without_self_reported_consumers(self):
        for role in ("g4", "teacher-ordinary"):
            valid, p = _ledger_fixture(role)
            self.assertEqual(validate_gemm_shapes(valid, plan=p)["transformer_calls"], 7)
            for mutation in ("slot", "fifo", "clock", "offset", "overlap", "split", "missing", "foreign", "times",
                             "size", "wrong-start", "plan", "input", "copy" if role != "g4" else "selected"):
                doc = deepcopy(valid)
                step = doc["steps"][0]
                ledger = step["transfers"]
                entry = ledger["entries"][0]
                if mutation == "slot":
                    entry["slot"] = step["weight_copies"][0]["slot"] = 2
                if mutation == "fifo":
                    entry["slot"] = step["weight_copies"][0]["slot"] = 1
                if mutation == "clock":
                    doc["events"][1]["host_ns"] = 6
                if mutation == "offset":
                    entry["shards"][1][2], entry["shards"][2][2] = 192, 128
                if mutation == "overlap":
                    entry["shards"][2][4] = 128
                if mutation == "split":
                    entry["consumers"]["q"] = [[[31], 3], [[7], 2], [[5], 1]]
                if mutation == "missing":
                    del entry["consumers"]["v"]
                if mutation == "foreign":
                    entry["consumers"]["v"] = [[[31, 5, 7], 6]]
                if mutation == "times":
                    entry["consumers"]["k"] *= 2
                if mutation == "size":
                    entry["payload_bytes"] = ledger["payload_bytes"] = 255
                if mutation == "wrong-start":
                    step["start_positions"][1] = ledger["starts"][1] = 3
                if mutation == "plan":
                    step["vocab_slot_bytes"] = doc["gemm_plan"]["slot_bytes"] = 385
                if mutation == "copy":
                    step["weight_copies"][0]["fragments"] = [128, 64, 64]
                if mutation == "input":
                    step["inputs"][0][0] = step["submitted"][0][0] = 7
                if mutation == "selected":
                    step["selected_rows"][0][1] = 1
                with self.subTest(role=role, mutation=mutation), self.assertRaises(ValueError):
                    validate_gemm_shapes(doc, plan=p)

    def test_requestwise_and_packed_consumers_are_not_interchangeable(self):
        doc, p = _ledger_fixture("teacher-ordinary")
        t = p.steps[0]
        step = doc["steps"][0]
        p = replace(p, mode="requestwise")
        entry = step["transfers"]["entries"][0]
        entry["consumers"] = {k: [[[31], 3], [[7], 2], [[5], 1]] for k in ("q", "k", "v")}
        proof._transfers(step, t, p)
        with self.assertRaises(ValueError):
            proof._transfers(step, t, replace(p, mode="packed_live_rows"))
        entry["consumers"]["v"][1][1] = 1
        with self.assertRaises(ValueError):
            proof._transfers(step, t, p)


def _tiny_checkpoint(root):
    """Real local binary files with synthetic BF16 extents. No model weights are needed."""
    cfg = dict(model_type="llama", num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
               hidden_size=16, head_dim=8, intermediate_size=32, vocab_size=20,
               tie_word_embeddings=False, torch_dtype="bfloat16")
    config = proof._json(cfg)
    (root / "config.json").write_bytes(config)
    m = proof._Model("llama", 1, (2, 1, 8), 16, 32, 20, "resident", "synthetic",
                     sha256(config).hexdigest(), "", ())
    weights = proof._weights(m)
    mapping, sizes, total = {}, [], 0
    for index in (0, 1):
        name = f"model-{index+1:05d}-of-00002.safetensors"
        raw, size = {}, 0
        for key, shape in list(weights.items())[index::2]:
            end = size + 2 * math.prod(shape)
            raw[key] = dict(dtype="BF16", shape=shape, data_offsets=[size, end])
            mapping[key] = name
            size = end
        header = proof._json(raw)
        header += b" " * (-len(header) % 8)
        data = len(header).to_bytes(8, "little") + header + bytes(size)
        (root / name).write_bytes(data)
        sizes.append(len(data))
        total += size
    index_bytes = proof._json(dict(metadata=dict(total_size=total), weight_map=mapping))
    (root / "model.safetensors.index.json").write_bytes(index_bytes)
    return replace(m, index=sha256(index_bytes).hexdigest(), sizes=tuple(sizes)), weights


class PhysicalCheckpoint(TestCase):
    def test_reject_inconsistent_physical_headers(self):
        for mutation in ("missing", "truncated", "gap", "type", "shape", "oversize",
                         "config", "index", "unindexed"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as folder:
                root = Path(folder)
                model, weights = _tiny_checkpoint(root)
                self.assertEqual(sum(h[-1] for h in proof._read_headers(root, model, weights)), 12)
                first = root / "model-00001-of-00002.safetensors"
                data = first.read_bytes()
                if mutation == "missing":
                    first.unlink()
                if mutation == "truncated":
                    first.write_bytes(data[:-1])
                if mutation == "gap":
                    first.write_bytes(data.replace(b"[0,640]", b"[2,642]", 1))
                if mutation == "type":
                    first.write_bytes(data.replace(b"BF16", b"FP16", 1))
                if mutation == "shape":
                    first.write_bytes(data.replace(b"[20,16]", b"[16,20]", 1))
                if mutation == "oversize":
                    first.write_bytes(b"\xff"*8 + data[8:])
                if mutation == "config":
                    (root / "config.json").write_bytes(b"{}")
                if mutation == "index":
                    (root / "model.safetensors.index.json").write_bytes(b"{}")
                if mutation == "unindexed":
                    (root / "unknown.safetensors").write_bytes(data)
                with self.assertRaises(ValueError):
                    proof._read_headers(root, model, weights)
        with self.assertRaises(ValueError):
            proof._parse(b'{"q":1,"q":1}')

    def test_entry_and_case_cannot_be_copied_from_the_document(self):
        model = proof._MODELS[0]
        entry = dict(checkpoint_sha256=model.checkpoint, checkpoint="/absent", limits={}, native={})
        with patch.object(proof, "_read_headers", side_effect=AssertionError("untrusted input read")):
            with self.assertRaisesRegex(ValueError, "frozen suite"):
                proof.plan_for_case(entry, dict(case_id="p128"), role="g4")
        with self.assertRaises(ValueError):
            proof.plan_for_case(dict(entry, checkpoint_sha256="0"*64), {}, role="teacher")
