"""Compare independently produced teacher-forced artifacts; exit nonzero on any gap."""
import argparse
import json
from pathlib import Path
import torch


def compare(ref,got, *, require_trace=False):
    ri=ref["input_ids"]+ref["forced_continuation"]
    gi=got["input_ids"]+got["forced_continuation"]
    if ri!=gi or list(range(len(ri)))!=ref["positions"] or ref["positions"]!=got["positions"]:
        raise ValueError("input IDs or absolute positions differ")
    a,b=ref["logits"],got["logits"]
    if a.ndim!=3 or a.shape[:2]!=(1,len(ri)) or a.shape[-1]<10 or a.shape!=b.shape:
        raise ValueError("missing output rows or unexpected vocabulary")
    failures=[]
    def check(name,x,y, *, exact=False,rank=False):
        if x.shape!=y.shape or x.dtype!=y.dtype:
            failures.append({"field":name,"error":"shape/dtype mismatch","reference_shape":list(x.shape),
                             "observed_shape":list(y.shape),"dtype":[str(x.dtype),str(y.dtype)]});return
        if exact:
            bad=x!=y
        else:
            xf,yf=x.float(),y.float()
            bad=(~xf.isfinite())|(~yf.isfinite())|((xf-yf).abs()>.05+.05*xf.abs())
        if bad.any():
            idx=tuple(int(i) for i in bad.nonzero()[0].tolist())
            failures.append({"field":name,"index":idx,"expected":x[idx].item(),"observed":y[idx].item(),
                             "count":int(bad.sum())})
        if rank:
            x,y=x.float(),y.float()
            for label,func in (("stable",lambda t:t.argsort(descending=True,stable=True)[...,:10]),
                               ("topk",lambda t:t.topk(10).indices),("greedy",lambda t:t.argmax(-1))):
                ix,iy=func(x),func(y); where=(ix!=iy).nonzero()
                if where.numel():
                    j=tuple(where[0].tolist());failures.append({"field":name+":"+label,"index":j,
                         "expected":int(ix[j]),"observed":int(iy[j])})
    traces=0
    if require_trace:
        if (not ref.get("trace") or ref["chunks"]!=got.get("chunks") or
                len(ref["trace"])!=len(got.get("trace",())) or len(ref["trace"])!=len(ref["chunks"])):
            raise ValueError("missing or incompatible trace steps")
        for j,(rr,gg) in enumerate(zip(ref["trace"],got["trace"])):
            if not rr or rr.keys()!=gg.keys():
                raise ValueError("missing/extra trace fields: "+str(sorted(rr.keys()^gg.keys())))
            for k,x in rr.items():
                check(f"step.{j}.{k}",x,gg[k],exact=k.endswith((".router_ids",".qsa_visible")))
                traces+=1
    check("logits",a,b,rank=True)
    return {"ok":not failures,"logits_bitwise_equal":(a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))),"rows":len(ri),"vocab":a.shape[-1],"trace_tensors":traces,
            "max_abs":float((a.float()-b.float()).abs().max()),"first_difference":failures[0] if failures else None,
            "failures":failures[:30],"n_failed_checks":len(failures)}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref",required=True,type=Path);p.add_argument("--got",required=True,type=Path)
    p.add_argument("--trace",action="store_true");a=p.parse_args()
    data=[torch.load(x,map_location="cpu",weights_only=True) for x in (a.ref,a.got)]
    r=compare(*data,require_trace=a.trace);print(json.dumps(r,indent=2))
    if not r["ok"]:raise SystemExit(1)


if __name__=="__main__":
    main()
