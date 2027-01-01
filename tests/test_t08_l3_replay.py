"""Synthetic offline schemas and CPU tensors, never a claim of CUDA use."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools import t08_l3_replay as replay


def protocol(mode="greedy"):
    return dict(schema=replay.SCHEMA, policy=replay.VERSION, id="fixture", mode=mode,
                dtype="bf16", model_sha256="0"*64, tokenizer_sha256="1"*64, vocab_size=16,
                eos_ids=[2], prompt="testing", prompt_ids=[0,1,3], max_new_tokens=3,
                target_ids=[6,7,2] if mode == "teacher" else [], answer="test")


def side(plan, key, pin):
    teacher = plan["mode"] == "teacher"
    return dict(actor=key, plan_sha256=pin, model_sha256=plan["model_sha256"],
                tokenizer_sha256=plan["tokenizer_sha256"], dtype=plan["dtype"], device="cuda:0",
                backend="fixture", prompt_ids=plan["prompt_ids"][:], positions=[2,3,4],
                tokens=[6,7] if teacher else [4,4,4], text="" if teacher else "test",
                stop="teacher" if teacher else "length", logits_sha256="3"*64)


class Replay(unittest.TestCase):
    def test_plan_and_real_input_binding(self):
        plan = protocol()
        replay.check_plan(plan)
        for change in (dict(policy="old"), dict(eos_ids=[2,2]), dict(prompt_ids=[0,True]),
                       dict(dtype="fp32"), dict(target_ids=[6]), dict(answer=""),
                       dict(mode="teacher", target_ids=[2,2,6]), dict(max_new_tokens=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.check_plan(dict(plan, **change))
        raw = side(plan, "hf", "a"*64)
        replay.check_actor(plan, "a"*64, "hf", raw)
        for change in (dict(actor="candidate"), dict(model_sha256="c"*64), dict(device="cpu"),
                       dict(tokenizer_sha256="4"*64), dict(positions=[2,3,3]), dict(positions=[3,4,5]),
                       dict(tokens=[2,4,4]), dict(tokens=[4]), dict(stop="eos"), dict(plan_sha256="b"*64),
                       dict(prompt_ids=[0,True,3]), dict(tokens=[True,4,4]), dict(predicted_ids=[1,1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay.check_actor(plan, "a"*64, "hf", dict(raw, **change))
        plan = protocol("teacher")
        t = side(plan, "hf", "f"*64)
        replay.check_actor(plan, "f"*64, "hf", t)
        for tokens in ([7,2], [6,7,2], [7], [7,6]):
            with self.assertRaises(ValueError):
                replay.check_actor(plan, "f"*64, "hf", dict(t, tokens=tokens))

    def build(self, root, mode="greedy", edit=None):
        import torch
        from safetensors.torch import save_file
        plan = protocol(mode)
        replay.save(root/"plan.json", plan)
        pin = replay._hash(root/"plan.json")
        pins = [pin]
        logits = torch.arange(16, dtype=torch.float32)
        logits[4] = 17.
        for role in replay.ACTORS:
            path = root / role
            path.mkdir()
            rows = {str(i): logits.clone() for i in range(3)}
            raw = side(plan, role, pin)
            if role == "candidate" and edit is not None:
                edit(raw, rows)
            save_file(rows, str(path/"logits.safetensors"))
            raw["logits_sha256"] = replay._hash(path/"logits.safetensors")
            replay.save(path/"raw.json", raw)
            pins.append(replay._hash(path/"raw.json"))
        return (*pins, replay.identity())

    def test_preserves_fork_and_unmatched_suffix(self):
        def fork(raw, rows):
            rows["1"][2] = 18.
            del rows["2"]
            raw.update(positions=[2,3], tokens=[4,2], stop="eos", text="wrong")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            result = replay.replay(root, *self.build(root, edit=fork))
        self.assertEqual(result["first_split"], 1)
        self.assertEqual(result["loss"]["hf"]["tokens"], 2)
        self.assertEqual(result["different_prefix"], [dict(index=2, predictions=dict(hf=4))])
        self.assertEqual(result["phases"]["prefill"]["reasons"], [])
        self.assertIn("top1", result["phases"]["decode"]["reasons"])
        self.assertFalse(result["observations"]["candidate"]["answer_match"])
        self.assertTrue(result["observations"]["hf"]["answer_match"])

    def test_teacher_bias_and_independent_anchors(self):
        def biased(raw, rows):
            rows["1"][7] += .5
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pins = self.build(root, "teacher", biased)
            report = replay.replay(root, *pins)
            self.assertFalse(report["qualification"])
            self.assertIsNone(report["quality_decision"])
            self.assertEqual(report["loss"]["hf"]["tokens"], 3)
            self.assertLess(report["loss"]["candidate_minus_hf"]["ppl"], 0)
            self.assertEqual(report["phases"]["decode"]["reasons"], ["element"])
            self.assertEqual([r["label"] for r in report["rows"]], [6,7,2])
            for i in range(4):
                wrong = list(pins)
                wrong[i] = "a"*64
                with self.assertRaises(ValueError):
                    replay.replay(root, *wrong)
            data = root/"candidate"/"raw.json"
            orig = replay._read(data, pins[2])
            data.write_bytes(data.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "different capture"):
                replay.replay(root, *pins)
            bad = copy.deepcopy(orig)
            bad["model_sha256"] = "f"*64
            data.write_bytes(json.dumps(bad).encode())
            with self.assertRaisesRegex(ValueError, "wrong actor"):
                replay.replay(root, pins[0], pins[1], replay._hash(data), pins[3])

    def test_even_reindexed_captures_reject_semantic_corruption(self):
        import torch
        for fault in ("shape", "type", "missing", "nan", "wrong_delivery", "extra", "altered_payload"):
            def edit(raw, rows):
                if fault == "shape":
                    rows["1"] = rows["1"].unsqueeze(0)
                elif fault == "type":
                    rows["1"] = rows["1"].half()
                elif fault == "missing":
                    del rows["1"]
                elif fault == "nan":
                    rows["2"][1] = torch.nan
                elif fault == "wrong_delivery":
                    raw["tokens"][1] = 3
                elif fault == "extra":
                    rows["3"] = rows["0"].clone()
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                pins = self.build(root, edit=edit)
                if fault == "altered_payload":
                    path = root/"candidate"/"logits.safetensors"
                    with path.open("ab") as f:
                        f.write(b"x")
                with self.assertRaises(ValueError):
                    replay.replay(root, *pins)
