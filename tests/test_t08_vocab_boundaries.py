"""Distinguish product k from Top10 studies through merge, delivery and sealed CPU reading."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.vocab import deterministic_topk, merge_ordered_tiles, merge_topk, ordered_vocab_topk
from tools import t08_archive, t08_model, t08_study
from tools.practical_score import measure
from tools.t08_physical import verify
from tools.t08_score import compare, extract
from tools.t08_worker import run_rank


class Vocabulary(unittest.TestCase):
    def test_merge_for_irregular_tiles_and_nonfinite_scores(self):
        for vocab in (9, 10, 11, 1031):
            for k in (1, min(vocab, 10)):
                # A tie around k straddles two chunks. A previous chunk might
                # not even contain k elements, and the tail may contain one.
                for chunk in (2, 5, 103):
                    x = torch.arange(vocab, dtype=torch.float32).remainder(3)
                    x = torch.stack((x, x.flip(0), torch.ones_like(x)))
                    expect = torch.tensor([sorted(range(vocab), key=lambda j: (-row[j], j))[:k]
                                           for row in x.tolist()])
                    for ordered in (True, False):
                        choose, merge = ((ordered_vocab_topk, merge_ordered_tiles) if ordered
                                         else (deterministic_topk, merge_topk))
                        values = ids = None
                        blocks = list(enumerate(x.split(chunk, dim=1)))
                        for index, part in blocks if ordered else blocks[::-1]:
                            val, ind = choose(part, min(k, part.size(1)))
                            values, ids = merge(values, ids, val, ind+index*chunk, k)
                        self.assertTrue(torch.equal(ids, expect))
                        self.assertTrue(torch.equal(values, x.gather(1, expect)))
        finite = torch.ones(11)
        for value in (float("inf"), float("-inf"), float("nan")):
            bad = finite.clone()
            bad[-1] = value
            with self.assertRaises(ValueError):
                measure(bad, finite)

    @unittest.skipUnless(torch.version.cuda is None and torch.version.hip is None, "CPU-only execution")
    def test_product_and_archived_top10(self):
        if "T08_JOINT_EVIDENCE" in os.environ:
            root = Path(os.environ["T08_JOINT_EVIDENCE"]).resolve()/self._testMethodName
            root.mkdir(parents=True)
        else:
            tmp = TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            root = Path(tmp.name)
        case = dict(schema="cascade.d2.case.v1", case_id="tie", panel="boundary",
                    requests=[dict(id="a", prompt_ids=[2, 4, 3], forced_ids=[3, 4]),
                              dict(id="b", prompt_ids=[7], forced_ids=[8])],
                    limits=dict(max_active=2, max_batch_tokens=8, max_batch_requests=2,
                                prefill_chunk_tokens=4, max_context_tokens=16, page_size=16, page_count=2))
        role = "teacher-ordinary"
        profile = dict(schema="cascade.t08.study.v1", device="cpu", layer_counts=[1], model="tie",
                       cases=[case], arm="D", fusions=[], depth=0, max_inflight=1, joint=False,
                       scope="diagnostic", roles=[role])
        for size in (9, 10, 11, 1031):
            path = root/str(size)
            path.mkdir()
            cfg = dict(model_type="llama", num_hidden_layers=1, hidden_size=24, intermediate_size=47,
                       num_attention_heads=3, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
                       vocab_size=size, max_position_embeddings=32, torch_dtype="bfloat16",
                       rope_theta=10000., rms_norm_eps=1e-5, hidden_act="silu")
            (path/"config.json").write_text(json.dumps(cfg))
            # All-one embedding and unit norm, zero residual updates. BF16
            # rounds the final norm to one. Every token has the same score H.
            weights = {k: torch.full(v, float("embed" in k or "norm" in k), dtype=torch.bfloat16)
                       for k,v in t08_model._required(t08_model._geometry(cfg))}
            save_file(weights, str(path/"model.safetensors"))
            manifest = t08_model.prepare(path)
            if size < 10:
                with patch("tools.t08_study.placement") as allocation, self.assertRaisesRegex(ValueError, "Top10"):
                    t08_study.compile_jobs(path, manifest, profile, {})
                allocation.assert_not_called()
                self.assertEqual({p.name for p in path.iterdir()}, {"config.json", "model.safetensors"})
                from tools.t08_plan import workload
                work, _ = workload(case, role)
                for k in (1, size):
                    out = path/f"product{k}"
                    spec = dict(work, checkpoint=str(path), output=str(out), session=uuid4().hex,
                                device="cpu", top_k=k, layer_counts=[1], max_inflight=1, options={})
                    run_rank(spec, 0, device="cpu")
                    self.assertEqual(verify(out, spec)["delivered"], 5)
                continue
            _, job = t08_study.compile_jobs(path, manifest, profile, {})[0]
            out = path/"run"
            spec = dict(job["work"], output=str(out), session=uuid4().hex)
            run_rank(spec, 0, device="cpu")
            physical = json.loads(json.dumps(verify(out, spec)))
            result = json.loads((out/"result.json").read_bytes())
            rows = extract(out, case, role, [1], size)
            reference = {r["id"]: {len(r["prompt_ids"])-1+i: torch.full((size,), 24.)
                                    for i in range(1+len(r["forced_ids"]))} for r in case["requests"]}
            verdict = compare(case, role, rows, reference, exact=True, against="scene")
            self.assertTrue(verdict["passed"] and verdict["bitwise"])
            self.assertTrue(all(r["tokens"] == [0]*len(r["tokens"]) for r in result["requests"]))
            self.assertEqual(physical["delivered"], 5)
            t08_archive._enrolled(job, profile, manifest, case)
            rank, = physical["ranks"]
            t08_archive._rank(out, spec, job, 0, rank, spec["session"], rank["pid"],
                              manifest=manifest, physical=physical, result=result)
            with self.assertRaises(ValueError):
                t08_archive._enrolled(dict(job, work=dict(job["work"], top_k=9)), profile, manifest, case)
            for name, data in (("job", job), ("spec", spec), ("physical", physical), ("score", verdict)):
                with (path/(name+".json")).open("x") as f:
                    json.dump(data, f, allow_nan=False)
