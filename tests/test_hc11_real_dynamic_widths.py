"""Unlisted dense: real public CPU widths with legacy disabled.

Same-runtime serial/batch is the asserted contract. Independent HF free-generation
is separately reported; known BF16 ties are never assigned production qualification.
"""
from collections import Counter
from contextlib import ExitStack
import json
import unittest
import torch
from unittest.mock import patch

from torch.utils._python_dispatch import TorchDispatchMode
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.entry_manifest import load_manifest, serve_manifest, execute_requests
from tests.entry_manifest_fixture import body, hf_ids
from tests import test_manifest_model_mapping as fixture

class DynamicPublicWidths(unittest.TestCase):
    def test_real_new_dense_widths_without_legacy_scheduler_or_recipe(self):
        f=fixture.UnlistedDense("test_missing_weight_rejected_before_loading")
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.remap()
        legacy=AssertionError("legacy solver invoked")
        original=RaggedBatchKVCache.attend
        receipts=[]
        for width in (6,11,13):
            with self.subTest(requested_width=width):
                f.data["limits"].update(page_count=64,max_active=width,max_batch_size=width,
                                        max_queued=2*width,prefill_chunk_tokens=64)
                f.mpath.write_text(json.dumps(f.data))
                prompts=[list(range(2+i,2+i+2+i%4)) for i in range(width)]
                expected=[hf_ids(f.model,p,3) for p in prompts]
                ops=Counter()
                observed=[]
                class Trace(TorchDispatchMode):
                    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                        result=func(*args,**(kwargs or {}))
                        if str(func) in ("aten.mv.default","aten.exp.default","aten.sum.default"):
                            ops[str(func)]+=1
                        return result
                def attend(cache,layer,*a,**kw):
                    meta=cache.work_item_meta
                    self.assertFalse(cache._legacy_shape_phase)
                    self.assertEqual(meta.request_ids,tuple(x.request_id for x in cache.states))
                    before=sum(ops.values())
                    with Trace():
                        result=original(cache,layer,*a,**kw)
                    self.assertGreater(sum(ops.values()),before)
                    observed.append((layer,meta.phase,meta.width,tuple(meta.query_lengths),tuple(meta.starts)))
                    return result
                with ExitStack() as st:
                    st.enter_context(patch.object(ContinuousBatchScheduler,"legacy",side_effect=legacy))
                    st.enter_context(patch("layer_streaming.legacy_schedule_capability.project_fixed_recipe",side_effect=legacy))
                    st.enter_context(patch.object(RaggedBatchKVCache,"attend",attend))
                    def ready(service,identity):
                        batch=execute_requests(service,identity,[body(p,3) for p in prompts])
                        batched_events=list(observed)
                        serial=[execute_requests(service,identity,[body(p,3)])["results"][0]["token_ids"] for p in prompts]
                        return batch,serial,batched_events
                    res,serial,batched_events=serve_manifest(load_manifest(f.mpath),on_ready=ready)
                got=[r["token_ids"] for r in res["results"]]
                differences=[]
                for idx,(a,b) in enumerate(zip(got,expected)):
                    if a!=b:
                        with torch.inference_mode():
                            v=f.model(torch.tensor([prompts[idx]])).logits[0,-1].float()
                            top=torch.topk(v,2)
                        differences.append({"index":idx,"input":prompts[idx],"batch":a,"serial":serial[idx],"hf":b,
                                            "reference_top2_ids":top.indices.tolist(),
                                            "reference_top2_values":top.values.tolist()})
                print("HC11_HF_COMPARISON "+json.dumps({"width":width,"matches":sum(a==b for a,b in zip(got,expected)),
                                                        "total":width,"differences":differences,"hf_free_greedy_status":"FAIL" if differences else "PASS",
                                                        "same_runtime_matches":sum(a==b for a,b in zip(got,serial))}))
                self.assertEqual(got,serial)
                self.assertEqual(res["observation"]["peak_batch_width"],width)
                actual=[evt for evt in batched_events if evt[1]=="decode" and evt[0]==0]
                self.assertEqual([v[2] for v in actual],[width,width])
                self.assertTrue(all(x[3]==(1,)*width for x in actual))
                self.assertEqual(res["identity"]["qualification"],"cpu_reference_only")
                receipts.append({"width":width,"requests":len(expected),"tokens":sum(map(len,expected)),
                                 "decode":actual,"aten":dict(ops),"qualification":"cpu_reference_only",
                                 "legacy_recipe_enabled":False,"hf_differences":differences,"hf_exact_matches":sum(a==b for a,b in zip(got,expected))})
        print("HC11_DYNAMIC_RECEIPT "+json.dumps(receipts,sort_keys=True))
