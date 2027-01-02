"""Bounded CPU probes. The independent HF process and HTTP assertion run outside this guard."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tools import native_trace_paged as paged
from tools.native_trace import candidate, compare, grade, probe, source
from tools.native_trace_hf import collect, model_from
from tools.native_trace_io import Record, digest, dump, load
from tools.native_trace_paged import EXACT, GATHER, resident_model, run
from tools.native_trace_replay import replay


class NativeTraceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = source(SimpleNamespace(output=self.root, model="qwen3", panel="repro",
                                           checkpoint=None, request=0, case=None))
        self.model = resident_model(self.root / "tiny")

    def test_full_and_selected_hook_parity(self):
        hf = collect(model_from(self.root / "tiny"), self.case, 3, 0)
        ref = hf.tensors()
        self.assertTrue(hf.meta["hook_parity"])
        self.assertEqual(self.case["forced_ids"], ref["logits"][2:-1].argmax(-1).tolist())
        for provider in (EXACT, GATHER):
            record = candidate(self.model, self.case, provider, 0)
            x = record.tensors()
            self.assertTrue(record.meta["selected_hook_parity"])
            self.assertEqual(x["selected_logits"].shape, (9, 83))
            for step in record.meta["steps"]:
                self.assertEqual(step["engine"], provider)
            diff = compare(self.case, x, ref, 0)
            for name in ("embedding", "0.norm", "0.q_norm", "0.k_norm", "0.rope_q",
                         "0.rope_k", "0.v_proj"):
                self.assertEqual(diff["stages"][name]["unequal"], 0, name)
            score = grade(self.case, x["logits"], ref["logits"])
            self.assertEqual(len(score["rows"]), 11)
            if provider == GATHER:
                self.assertIsNone(diff["first"])
            elif diff["first"]:
                self.assertEqual(diff["first"]["stage"], "0.pre_o")
                self.assertEqual(diff["first"]["position"], 1)
            self.assertTrue(torch.equal(x["step3.pack_v"], x["step3.read_v"].repeat_interleave(2, 1)))

    def test_saved_operands_replay_and_corruption(self):
        hf = collect(model_from(self.root / "tiny"), self.case, 3, 0)
        hf.save(self.root / "hf_detail")
        source_file = self.root / "hf_detail.safetensors"
        files = {p.name: digest(p) for p in self.root.iterdir() if p.is_file()}
        dump(self.root / "report.json", dict(geometry=[4, 2, 16], files=files))
        summary = replay(self.root, self.root / "result")
        for step in ("prefill", "decode_1"):
            self.assertEqual(summary[GATHER][step]["hf"]["unequal"], 0)
            self.assertEqual(summary[EXACT][step]["fp64"]["outside"], 0)
        self.assertEqual(summary["two_keys"]["vs_fp64"]["unequal"], 0)
        with source_file.open("ab") as file:
            file.write(b"x")
        with self.assertRaisesRegex(ValueError, "changed capture"):
            replay(self.root, self.root / "bad")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load(self.root / "hf_detail")

    def test_position_and_layer_input_localize(self):
        clean = probe(self.model, self.case, EXACT, 0).tensors()
        for fault, stage in (("position", "positions"), ("layer_input", "0.norm_input")):
            record = Record("fixture", EXACT, 0)
            run(self.model, self.case, EXACT, record, fault=fault)
            result = compare(self.case, record.tensors(), clean, 0)
            self.assertEqual(result["first"]["stage"], stage)
            self.assertEqual(result["first_outside"]["position"], 0)
            self.assertGreater(result["stages"]["0.rope_q"]["unequal"], 0)

    def test_swapped_v_and_old_prefix_corruption(self):
        sdpa = F.scaled_dot_product_attention
        with self.assertRaisesRegex(ValueError, "read_v mismatch"):
            run(self.model, self.case, EXACT, Record("fixture", EXACT, 0), fault="v_swap")
        self.assertIs(sdpa, F.scaled_dot_product_attention)
        read = paged.readback

        def corrupt(cache, layer, history, record):
            if record.start == 3:
                page = cache.states[0].block_table.physical_page_ids()[0]
                cache.runtime.store.layer_view(layer)[0][page, 0, 0, 0] += 1
            read(cache, layer, history, record)

        record = Record("fixture", GATHER, 0)
        with patch.object(paged, "readback", corrupt), self.assertRaisesRegex(ValueError, "read_k mismatch"):
            run(self.model, self.case, GATHER, record)
        self.assertIs(sdpa, F.scaled_dot_product_attention)
        self.assertFalse(torch.equal(record.extra["step0.read_k"], record.extra["step3.read_k"][:3]))

    def test_llama_suffix_mask_and_q1_prefill(self):
        root = self.root / "boundary"
        root.mkdir()
        case = source(SimpleNamespace(output=root, model="llama", panel="boundary",
                                      checkpoint=None, request=0, case=None))
        case.update(prompt_ids=case["prompt_ids"][:17], chunk=8, forced_ids=[7])
        model = resident_model(root / "tiny")
        record = probe(model, case, GATHER, 0)
        steps = record.meta["steps"]
        self.assertEqual([s["phase"] for s in steps], ["prefill"] * 3 + ["decode"])
        self.assertTrue(steps[1]["sdpa"]["mask"])
        self.assertNotIn("shadow_pack", steps[2])
        self.assertEqual(steps[3]["shadow_pack"]["max_k"], 18)
        ref = collect(model_from(root / "tiny"), case, 17, 0)
        self.assertIsNone(compare(case, record.tensors(), ref.tensors(), 0)["first"])
