"""Exercise the independent offload path with a real installed CPU HF model."""
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from tests.test_r1_rank_gloo import tiny
from tools.t07_selection import digest
from tools.t08_model import prepare
from tools.t08_offload import capture, verify
from tools.t08_reference import capture as resident


def sample():
    return dict(schema="cascade.d2.case.v1",case_id="offload-fixture",panel="boundary",
                limits=dict(max_active=2,max_batch_requests=2,max_batch_tokens=12,prefill_chunk_tokens=6,
                            page_size=16,page_count=2,max_context_tokens=16),
                requests=[dict(id="a",prompt_ids=[3,12],forced_ids=[3,8]),
                          dict(id="b",prompt_ids=[5,4,9],forced_ids=[2])])


@unittest.skipUnless(torch.version.cuda is None and torch.version.hip is None,"CPU-only HF test")
class Offload(unittest.TestCase):
    def test_owner_evidence_and_token_identity(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            checkpoint=tiny(Path(tmp),"llama",3)
            manifest=prepare(checkpoint)
            identity=digest(manifest)
            case=sample()
            kwargs=dict(device="cpu",manifest=manifest,sha256=identity)
            options=dict(kwargs,gpu_budget_bytes=1<<30)
            raw,proof=capture(checkpoint,case,**options)
            verify(raw,proof,case,**options)
            baseline,_=resident(checkpoint,case,**kwargs)
            self.assertEqual(proof["offload"]["cache_checked_calls"],10)
            self.assertEqual(proof["offload"]["placement"]["idle_parameter_device"],"meta")
            self.assertEqual(set(proof["offload"]["backing"]),set(manifest["tensors"]))
            for path in ("teacher","free"):
                for key in raw[path]:
                    self.assertEqual(raw[path][key]["tokens"],baseline[path][key]["tokens"])
                    self.assertTrue(torch.equal(raw[path][key]["logits"],baseline[path][key]["logits"]))
            if "R1_RANK_EVIDENCE" in os.environ:
                directory=Path(os.environ["R1_RANK_EVIDENCE"])/"offload"
                directory.mkdir()
                for name,body in (("case",case),("provenance",proof)):
                    (directory/f"{name}.json").write_text(json.dumps(body))
                torch.save(raw,directory/"offloaded.pt")
                torch.save(baseline,directory/"resident.pt")
            with self.assertRaises(ValueError):
                capture(checkpoint,case,**kwargs,gpu_budget_bytes=1)
            with self.assertRaises(ValueError):
                verify(raw,proof,case,**kwargs,gpu_budget_bytes=2<<30)
            for part in ("backing","placement","cache_checked_calls"):
                changed=deepcopy(proof)
                del changed["offload"][part]
                with self.assertRaises(ValueError):
                    verify(raw,changed,case,**options)
            raw["free"]["a"]["logits"]=raw["free"]["a"]["logits"].clone()
            raw["free"]["a"]["logits"][-1,0]+=1
            with self.assertRaises(ValueError):
                verify(raw,proof,case,**options)
