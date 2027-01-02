"""Counterexamples for the three independent joins and short candidate choice."""
from copy import deepcopy
import unittest
import torch

from tools.t08_plan import workload
from tools.t08_protocol import choose, direct
from tools.t08_score import compare
from tools.practical_score import aggregate, measure


def panel():
    requests=[dict(id=f"client-{i}",prompt_ids=[i]*n,forced_ids=[4,5,6])
              for i,n in enumerate((127,128,129),1)]
    return dict(requests=requests,limits=dict(page_size=16,page_count=40,max_active=3,
                max_batch_requests=3,max_batch_tokens=192,prefill_chunk_tokens=64,max_context_tokens=160))


class Decisions(unittest.TestCase):
    def test_projection_and_pair_specific_divergence(self):
        case=panel()
        _,receipt=workload(case,"teacher-ordinary")
        self.assertEqual(receipt["delivered"],[0,2,2,1,3,3,1])
        v=torch.arange(15,dtype=torch.float32)
        ref={r["id"]:{p:v.clone() for p in range(len(r["prompt_ids"])-1,len(r["prompt_ids"])+3)}
             for r in case["requests"]}
        changed=deepcopy(ref)
        changed["client-2"][128]=v.flip(0)
        review=compare(case,"free-ordinary",changed,ref)
        self.assertFalse(review["passed"])
        self.assertEqual(review["divergences"]["client-2"],1)
        self.assertEqual(review["different_prefix"],[["client-2",129],["client-2",130]])
        self.assertEqual(review["phases"]["decode"]["rows"],7)
        self.assertEqual(compare(case,"teacher-ordinary",changed,ref)["phases"]["decode"]["rows"],9)
        changed=deepcopy(ref)
        changed["client-1"][127][1]+=.01
        self.assertTrue(compare(case,"teacher-ordinary",changed,ref)["passed"])
        self.assertFalse(compare(case,"teacher-ordinary",changed,ref,exact=True)["passed"])
        changed["client-1"][127][1]=float("nan")
        with self.assertRaises(ValueError):
            compare(case,"teacher-ordinary",changed,ref)
        del changed["client-1"][127]
        with self.assertRaises(ValueError):
            compare(case,"teacher-ordinary",changed,ref)

    def test_selection_rebuilds_both_phases_for_both_models(self):
        v=torch.arange(15,dtype=torch.float32)
        from tools.t08_policy import VERSION,decision
        from tools.t07_selection import digest
        row=dict(measure(v,v,evidence=True),policy=VERSION)
        data=[dict(row,owner=i,request_id=f"client-{i}",output_index=j,position=125+i+j,
                   phase="decode" if j else "prefill") for i in range(1,4) for j in range(4)]
        hf=dict(rows=data,passed=True,phases=dict(prefill=aggregate([row]*3),decode=aggregate([row]*9)))
        with self.assertRaises(ValueError):
            direct(hf)
        hf["r7"]=decision(data,role="teacher-ordinary",reference="Hf",exact=False,case_sha256=digest(panel()))
        direct(hf)
        for patch in (dict(position=1),dict(kl=.2),dict(output_index=1),dict(top5_hits=4)):
            with self.assertRaises(ValueError):
                direct(dict(hf,rows=[dict(data[0],**patch)]+data[1:]))
        trial=dict(devices=["a","b"],mode="dual-pp",layer_counts=[[15,17],[17,19]],version="v",
                   precision="p",wheel="w",case_suite="s",environment="e",policy="t")
        def candidate(arm):
            x=dict(arm=arm,fusions=[])
            m=dict(against=x,paired=True,observed=[],drain=True,peak_bytes=8,budget_bytes=10,
                   hf_score=hf,transport_bitwise=True,single_pp=True,rates=[10,10,11])
            return dict(trial,**x,models=dict(llama=m,qwen=deepcopy(m)))
        a,b=candidate("A"),candidate("D")
        self.assertEqual(choose([b,a],trial)["arm"],"A")
        for m in b["models"].values():
            m["rates"]=[11,11,12]
        self.assertEqual(choose([a,b],trial)["arm"],"D")
        b["models"]["qwen"]["hf_score"]["passed"]=False
        with self.assertRaises(ValueError):
            choose([b],trial)
        a["models"]["llama"]["transport_bitwise"]=False
        with self.assertRaises(ValueError):
            choose([a,b],trial)
