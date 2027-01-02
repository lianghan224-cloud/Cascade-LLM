"""Real HF CPU greedies and launch-contract checks. No accelerator access."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import torch

from tools import practical_natural as natural
from tools.entry_probe import compare_deliveries, natural_rows, read, save
from tools.make_manifest_tiny_checkpoint import fixture, hf_ids
from tools.practical_launch import PHASES, release_command
from tools.practical_resume import proceed


class NaturalControls(unittest.TestCase):
    def test_independent_cached_rows_and_distinct_endings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, file = fixture(root)
            prompts = [[1,3,6],[3,5,9,15],[7,11]]
            records, placement = natural.capture(model,prompts,"cpu",cuda=False)
            self.assertEqual(placement["execution_device"],"cpu")
            self.assertEqual(set(placement["owners"]), set(placement["calls"]))
            for record in records:
                self.assertEqual(record["tokens"], hf_ids(model,record["prompt"],natural.LIMIT))
            manifest = read(file)
            stops = [model.config.eos_token_id, records[1]["tokens"][0]]
            doc = natural.expected(records,manifest["checkpoint_sha256"],stops,
                                   model.config.vocab_size,model.config.num_hidden_layers,cuda=False)
            req = doc["requests"]
            rows = natural_rows(doc,manifest,req,stops,model.config.vocab_size)
            self.assertEqual(len(rows),len(prompts)+2)
            self.assertEqual(len(rows[1]["token_ids"]),1)
            self.assertEqual(rows[1]["finish_reason"],"eos")
            self.assertEqual(rows[-2]["finish_reason"],"length")
            self.assertEqual(rows[-1]["finish_reason"],"eos")
            self.assertGreater(len(rows[-1]["token_ids"]),1)
            self.assertEqual(rows[-1]["token_ids"][-1], req[-1]["eos_token_ids"][1])
            invalid = deepcopy(records)
            invalid[0]["logits"][1,0] = torch.nan
            with self.assertRaisesRegex(ValueError, "changed HF"):
                natural.expected(invalid,"x",stops,model.config.vocab_size,2,cuda=False)
            with self.assertRaisesRegex(ValueError, "work or operator"):
                natural.expected(records,"x",stops,model.config.vocab_size,2,cuda=True)
            with self.assertRaisesRegex(RuntimeError,"stop set"):
                natural_rows(doc,manifest,req,[],model.config.vocab_size)

    def test_actual_hf_source_and_owner_count_are_required(self):
        import inspect
        import transformers
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, _ = fixture(root)
            _, placement = natural.capture(model,[[1,3,6]],"cpu",cuda=False)
            reference = dict(model_class=type(model).__qualname__, producer="transformers.independent.cache",
                             hf_source=natural.sha(Path(inspect.getfile(type(model)))),
                             transformers=transformers.__version__, vocab=model.config.vocab_size,
                             layers=model.config.num_hidden_layers, placement=placement)
            def verify(x):
                natural.verify_execution(x,root/"tiny",natural.LIMIT,live=False)
            verify(reference)
            for key in ("model_class","hf_source","producer","transformers","layers","vocab"):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify({**reference,key:"altered"})
            for key in ("mode","idle_parameter_device","execution_device","calls","owners"):
                change = deepcopy(reference)
                value = change["placement"][key]
                if isinstance(value,dict):
                    value[next(iter(value))] = 1
                else:
                    change["placement"][key] = "altered"
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verify(change)

    def test_untriggered_multistop_is_not_a_success(self):
        n = natural.LIMIT
        logits = torch.zeros(n,6)
        record = dict(tokens=[0]*n,prompt=[1],logits=logits,
                      calls=[dict(inputs=[1] if not i else [0],visible=i+1,ops=[]) for i in range(n)])
        with self.assertRaisesRegex(ValueError, "Decode-only"):
            natural.expected([record],"unused",[],6,2,cuda=False)

    def test_fixed_length_or_same_tokens_cannot_excuse_wrong_reason(self):
        req = [dict(prompt_tokens=[1],sampling=dict(max_new_tokens=2),eos_token_ids=[8,9])]
        row = dict(token_ids=[3,9],finish_reason="length",status="finished")
        expected = [dict(row,finish_reason="eos",eos_token_ids=[8,9])]
        with self.assertRaisesRegex(RuntimeError,"EOS"):
            compare_deliveries(req,[row],dict(rows=[[3,9]],finish_reasons=["length"]),
                               [[3,9]],natural=expected,vocab=10)

    def test_operator_benchmark_and_soak_require_separate_explicit_phases(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"llama"/"dynamic"
            src.mkdir(parents=True)
            save(src/"entry.json",dict(profile="native_practical_sdpa",native=dict(sm="sm86")))
            save(src/"case.json",dict(limits=dict(max_batch_requests=2),
                 requests=[dict(id=str(n),prompt_ids=[1]*n,forced_ids=[4]*8) for n in (11,18)]))
            binding = dict(sm="sm86", authorization=dict(expires_at=100+8*3600))
            def launch(phase, now=5):
                return release_command(phase,"llama",root,root/phase,binding,now=now)
            with self.assertRaisesRegex(ValueError,"eight-hour"):
                launch("soak",100)
            self.assertFalse((root/"soak").exists())
            short = launch("d1-short",100)
            self.assertIn("--short-diagnostic", short)
            self.assertIn("--allow-cuda", short)
            self.assertIn("tools.soak_dense_release", short)
            long_run = launch("soak")
            self.assertNotIn("--short-diagnostic", long_run)
            self.assertIn("tools.soak_dense_release", long_run)
            cmd = launch("d3")
            self.assertIn("tools.d3_benchmark",cmd)
            self.assertEqual(cmd[cmd.index("--repeats")+1],"3")
            self.assertEqual(read(root/"d3"/"workload.json"), read(root/"soak"/"workload.json"))
            self.assertEqual(read(root/"d1-short"/"workload.json"), read(root/"soak"/"workload.json"))

    def test_short_observation_precedes_numerics_and_never_enters_timing(self):
        from types import SimpleNamespace
        from tools import practical_resume as resume
        self.assertIn("short", PHASES)
        for failure in (None,"d1","p128"):
            order = []

            def d1(args, stage, identity, model):
                order.append((model, "d1"))
                if failure == "d1":
                    raise RuntimeError("short observation failed")

            def record(args, state, model, scene, variant):
                self.assertEqual(variant, "new")
                order.append((model, scene))
                return int(failure == scene)

            args = SimpleNamespace(phase="short")
            with self.subTest(failure=failure), patch.object(resume, "short_observation", d1), \
                 patch.object(resume, "capture", record), patch.object(resume, "compare_primary", return_value=0), \
                 patch.object(resume, "qualify") as qualify, patch.object(resume, "timing") as timing:
                if failure == "d1":
                    with self.assertRaisesRegex(RuntimeError, "short observation"):
                        proceed(args,None,None)
                    self.assertEqual(order,[(resume.MODELS[0],"d1")])
                else:
                    self.assertEqual(proceed(args,None,None), int(failure is not None))
                    stages = [(model,phase) for model in resume.MODELS
                              for phase in ("whole","p128","dynamic","holdout")]
                    self.assertEqual(order, [(model,"d1") for model in resume.MODELS] +
                                     (stages if failure is None else stages[:2]))
                qualify.assert_not_called()
                timing.assert_not_called()

    def test_failed_natural_service_never_advances_to_pair_timing(self):
        from types import SimpleNamespace
        with patch("tools.practical_resume.capture",return_value=0), \
             patch("tools.practical_resume.compare_primary",return_value=0), \
             patch("tools.practical_resume.qualify"), \
             patch("tools.practical_resume.natural",side_effect=(1,0)) as control, \
             patch("tools.practical_resume.timing") as timing:
            self.assertEqual(proceed(SimpleNamespace(phase="all"),None,None),1)
            self.assertEqual(control.call_count,2)
            timing.assert_not_called()
