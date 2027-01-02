"""CPU-only negative controls for the archived two-layer panel and first-layer replay."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from tools import native_cpu_panels as panels
from tools import practical_cpu_replay as replay


class PanelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.cases = list(panels.panels())
        cls.p128 = next(c for c in cls.cases if c["case_id"] == "p128")
        (cls.root / "cases.json").write_text(json.dumps(cls.cases), encoding="utf-8")
        with torch.random.fork_rng(devices=[]):
            for name in panels.MODELS:
                panels.create(cls.root / name, name)

    def test_grade_rejects_wrong_depth_leaked_pages_and_extra_layer_call(self):
        case = self.cases[0]
        name = panels.MODELS[0]
        checkpoint = self.root / name
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").eval()
        full = panels.candidate(model, case, "teacher")
        normal = panels.candidate(model, case, "teacher", ordinary=True)
        full["ordinary_rows"] = panels.check_ordinary_projection(full, normal)
        full["ordinary_control"] = normal
        for capture in (full, normal):
            self.assertEqual(capture["layers"], model.config.num_hidden_layers)
            self.assertEqual(capture["kv_allocated_at_end"], 0)
            self.assertEqual(sum(r["count"] for r in capture["routes"]),
                             len(capture["calls"]) * model.config.num_hidden_layers)
        receipt = dict(case=case, arm="teacher", pid=os.getpid(), data=full,
                       config=panels.sha(checkpoint / "config.json"),
                       weights=panels.sha(checkpoint / "model.safetensors"))
        path = self.root / f"{name}-{case['case_id']}-teacher.pt"
        # Only inspect this process's real teacher arm. No synthetic HF/serial
        # workers, and no complete qualification can be produced by this test.
        with patch.object(panels, "ARMS", ("teacher", "serial1")):
            # The original reaches the next (deliberately absent) independent
            # arm. Each mutation below must stop before that file is read.
            torch.save(receipt, path)
            with self.assertRaises(FileNotFoundError) as missing:
                panels.grade(self.root, panels.PROVIDER)
            self.assertEqual(Path(missing.exception.filename),
                             self.root / f"{name}-{case['case_id']}-serial1.pt")
            for ordinary in (False, True):
                for field in ("layers", "kv_allocated_at_end", "count"):
                    with self.subTest(ordinary=ordinary, field=field):
                        bad = dict(receipt, data=dict(full, ordinary_control=dict(normal)))
                        cap = bad["data"]
                        if ordinary:
                            cap = cap["ordinary_control"]
                        if field == "count":
                            cap["routes"] = deepcopy(cap["routes"])
                            cap["routes"][0]["count"] += 1
                        else:
                            cap[field] += 1
                        torch.save(bad, path)
                        with self.assertRaisesRegex(ValueError, "missing CPU layer or foreign route"):
                            panels.grade(self.root, panels.PROVIDER)
        self.assertFalse((self.root / "summary.json").exists())

    def test_legacy_panel_checks_real_owner_lengths_and_forced_steps(self):
        def check(rows):
            lengths = {r["id"]: len(r["prompt_ids"]) for r in rows}
            replay.check_legacy_panel(rows, lengths)

        rows = self.p128["requests"]
        check(rows)
        check(rows[::-1])
        for fault in ("missing owner", "duplicate owner", "short prompt", "missing teacher"):
            changed = deepcopy(rows)
            if fault == "missing owner":
                changed.pop()
            elif fault == "duplicate owner":
                changed[1]["id"] = changed[0]["id"]
            elif fault == "short prompt":
                changed[-1]["prompt_ids"].pop()
            else:
                changed[0]["forced_ids"].pop()
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "original p128 panel"):
                check(changed)
        self.assertTrue(list(replay.case_calls(self.p128)))
        other = deepcopy(self.p128)
        other["limits"]["page_size"] = 32
        with self.assertRaisesRegex(ValueError, "fixture page size"):
            list(replay.case_calls(other))

    @torch.no_grad()
    def test_saved_first_layer_and_hf_cache_length_for_both_families(self):
        class ShortCache(replay.DynamicCache):
            def get_seq_length(self, layer_idx=0):
                # Let HF compute the actual K/V first. Underreport the live prefix.
                return max(0, super().get_seq_length(layer_idx) - 1)

        row = max(self.p128["requests"], key=lambda r: len(r["prompt_ids"]))
        ids = row["prompt_ids"] + row["forced_ids"]
        self.assertEqual(set(panels.MODELS), {"Llama", "Qwen3"})
        for name in panels.MODELS:
            with self.subTest(model=name):
                report, info = {}, {}
                layer, rotary, table = replay.load_first_layer(self.root / name, ids, report)
                self.assertEqual(report["model"]["class_name"], name + "DecoderLayer")
                self.assertEqual(set(table), set(ids))
                self.assertEqual(set(report["weights"]), {"model.embed_tokens.weight"} |
                                 {"model.layers.0." + k for k in layer.state_dict()})
                trace = replay.hf_capture(layer, rotary, table, row, info)
                self.assertEqual(trace["ids"].tolist(), ids)
                self.assertEqual([x["end"] for x in info["hf"]],
                                 list(range(len(row["prompt_ids"]), len(ids) + 1)))
                self.assertTrue(all(x["ops"] for x in info["hf"]))
                with patch.object(replay, "DynamicCache", ShortCache):
                    with self.assertRaisesRegex(ValueError, "HF pre_o or cache trace mismatch"):
                        replay.hf_capture(layer, rotary, table, row, {})
