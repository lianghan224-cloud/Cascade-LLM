"""CPU controls for the independent trajectories, early stops and role budgets."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from tools.practical_launch import save
from tools.t08_review import pair
from tools.t08_select import peak_rows


class SceneControls(TestCase):
    def test_hf_and_order(self):
        requests = [dict(id=k, prompt_ids=[1, 2], forced_ids=[3]) for k in ("a", "b")]
        limits = dict(max_active=2, max_batch_requests=2, max_batch_tokens=4,
                      prefill_chunk_tokens=2, page_size=4, page_count=4, max_context_tokens=8)
        def jobs(name, rows):
            case = dict(case_id=name, requests=rows, limits=limits)
            return [dict(scene=name, case=case, actor="hf", role="teacher", reference_sha256="proof",
                         reference_manifest={"config":{"vocab_size":16}}, model="test"),
                    dict(scene=name, case=case, actor="single", role="free-ordinary")]
        left, right = jobs("wide7", requests), jobs("reorder7", requests[::-1])
        ref = {"producer":"transformers.independent.cache"}
        for role in ("teacher", "free"):
            ref[role] = {r["id"]:dict(inputs=[1,2,3 if role=="teacher" else 15],
                positions=[0,1,2], tokens=[15,15], logits=torch.arange(16).float().repeat(3,1),
                stop="fixed_trajectory" if role=="teacher" else "max_new_tokens_eos_disabled")
                for r in requests}
        output = {k:{i:row["logits"][i] for i in (1,2)} for k,row in ref["free"].items()}
        def check(other, actual):
            with patch("tools.t08_review.read",side_effect=[(ref,None),(other,None),
                                                           (output,None),(actual,None)]):
                pair(Path("one"), left, Path("two"), right)
        check(deepcopy(ref), deepcopy(output))
        drift = deepcopy(ref)
        drift["teacher"]["b"]["logits"][-1,0] += .0001
        with self.assertRaisesRegex(ValueError,"fixed HF"):
            check(drift,output)
        fork = deepcopy(ref)
        fork["free"]["a"]["logits"][-1,0] = 17
        fork["free"]["a"]["tokens"][-1] = 0
        with self.assertRaisesRegex(ValueError,"trajectory"):
            check(fork,output)
        changed = deepcopy(output)
        changed["a"][2][1] = 20
        with self.assertRaises(ValueError):
            check(ref,changed)

    def test_per_rank_budget(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for i,peak in enumerate((100, 200)):
                save(root/f"rank-{i}.peak.json",dict(rank=i, allocated=1, reserved=peak))
            job = dict(topology=dict(ranks=["first","last"]),case=dict(case_id="example"),
                       actor="pp",role="free-ordinary",resources=dict(device_bytes=[100,200]))
            self.assertEqual([r["cap"] for r in peak_rows(root,job)],[100,200])
            for caps in ([99,200], [100,199], [200,100]):
                with self.subTest(caps=caps), self.assertRaises(ValueError):
                    peak_rows(root,dict(job, resources=dict(device_bytes=caps)))
