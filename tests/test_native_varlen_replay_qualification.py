"""Synthetic evidence contract only; it contains no CUDA result or model qualification."""
from copy import deepcopy
import unittest
import torch
from tools.qualify_native_varlen import example
from tools.native_varlen_evidence import scenario,owners,compare_capture,NAME,PREFILL,TICK,VARLEN_OP


def capture(n):
    spec=example(n);rs,total=scenario(spec);m=owners(rs);calls=[];raw={r:[] for r in m};response={};ev=[]
    hf=[];layers=2
    for i in range(n):
        logits=(torch.arange(24,dtype=torch.float32)[None,:]+torch.arange(total,dtype=torch.float32)[:,None]/64+i/32).contiguous()
        hf.append({"logits":logits,"token_ids":[23]*total})
    def step(ids):
        phase="prefill" if not raw[ids[0]] else "decode";t=len(calls)
        ln=[];positions=[];tokens=[];gen=[]
        for r in ids:
            s=len(raw[r]);g,i=m[r]; p=rs[i]["prompt"];x=p if s==0 else [23];start=0 if s==0 else len(p)+s-1
            ln.append(len(x));positions.append(list(range(start,start+len(x))));tokens.append(x);gen.append([r+100,s])
            raw[r].append(hf[i]["logits"][s])
        calls.append({"phase":phase,"request_ids":ids.copy(),"lengths":ln,"positions":positions,"input_ids":tokens,
                      "generations":gen,"aten_ops":{VARLEN_OP if phase=="decode" else "aten::_scaled_dot_product_flash_attention":layers}})
        p=NAME if phase=="decode" else PREFILL;w=len(ids)
        for j in range(layers):
            ev.append(dict(work_item=t,layer=j,request_ids=ids.copy(),status="completed",cuda_event=False,engine_invoked=True,
                fallback=False,unresolved_error=False,route_result="engine_returned",execution_path="paged_dispatcher",
                workload="decode" if phase=="decode" else "full_prefill",engine=p,dispatcher_backend=p,dispatcher_selected=p,
                completion_fence_id=f"synthetic-{t}-{j}",native_phase_binding=[NAME,p,"native_decode" if phase=="decode" else
                "configured_prefill",False,"cpu_return",p,p,phase,w,TICK if phase=="decode" else None,VARLEN_OP if phase=="decode" else None,
                w if phase=="decode" else None,1 if phase=="decode" else None]))
    for group in ("serial","burst","live"):
        ids=[r for r,(g,i) in m.items() if g==group]
        if group=="serial":
            for r in ids:
                for _ in range(total):step([r])
        elif group=="burst":
            for r in ids:step([r])
            for _ in range(total-1):step(ids)
        else:
            early=ids[:-1];last=ids[-1]
            for r in early:step([r])
            step(early);join=len(calls);step([last]);step(ids);cut=len(calls)
            for _ in range(total-3):step(early)
    for r,(g,i) in m.items():
        response[r]=dict(status="cancelled" if r==last else "finished",request_id=r,sample_id=i,token_ids=[23]*len(raw[r]))
    return [spec,calls,ev,{"join_before":join,"cancel_before":cut,"cancel_request_id":last},response,raw,hf,layers]


class NativeVarlenWitness(unittest.TestCase):
    def test_n3_n5_n7_ragged_continuous_evidence_does_not_qualify_cuda(self):
        for n in (3,5,7):
            with self.subTest(n=n):
                a=capture(n);res=compare_capture(*a,require_cuda=False)
                self.assertEqual(res["completed_layer_calls"],len(a[1])*2)
                self.assertIn(n,res["observed_burst_widths"])
                with self.assertRaises(ValueError):compare_capture(*a)

    def test_invalid_events_counts_owner_abi_rejected(self):
        a=capture(3);idx=next(i for i,e in enumerate(a[2]) if e["workload"]=="decode")
        def reject(f):
            b=deepcopy(a);f(b);self.assertRaises(ValueError,compare_capture,*b,require_cuda=False)
        reject(lambda b:b[2].pop(idx))
        reject(lambda b:b[2].append(dict(b[2][idx])))
        reject(lambda b:b[2][idx].update(completion_fence_id=b[2][0]["completion_fence_id"]))
        reject(lambda b:b[2][idx].update(request_ids=[999]))
        reject(lambda b:b[2][idx]["native_phase_binding"].__setitem__(10,"aten::wrong"))
        reject(lambda b:b[2][idx].update(status="submitted"))
        reject(lambda b:b[1][b[2][idx]["work_item"]].update(aten_ops={"aten::wrong":2}))
        reject(lambda b:b[2][idx].update(unresolved_error=True))

    def test_wrong_join_cancel_rows_ordered_top10_rejected(self):
        a=capture(5)
        def reject(f):
            b=deepcopy(a);f(b);self.assertRaises(ValueError,compare_capture,*b,require_cuda=False)
        reject(lambda b:b[3].update(join_before=b[3]["join_before"]+2))
        reject(lambda b:b[3].update(cancel_before=b[3]["cancel_before"]-2))
        reject(lambda b:b[1][2]["positions"][0].__setitem__(0,5222))
        reject(lambda b:b[4][b[3]["cancel_request_id"]].update(status="finished"))
        reject(lambda b:b[5][b[3]["cancel_request_id"]].pop())
        reject(lambda b:b[1][1]["generations"][0].__setitem__(0,584))
        # Clone, not shared with serial or HF; change ranked output tensor.
        def wrong(b):
            rid=b[3]["cancel_request_id"];x=b[5][rid][0].clone();x[-1]=x[-2]-1;b[5][rid][0]=x
        reject(wrong)
