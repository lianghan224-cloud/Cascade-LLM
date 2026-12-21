"""Compare independently produced teacher-forced artifacts; exit nonzero on any gap."""
import argparse
import json
import re
from pathlib import Path
import torch


def trace_keys(layers,scope):
    if not isinstance(layers,(tuple,list)) or not layers or any(
            k not in ("linear_attention","indexed_attention","full_attention") for k in layers):
        raise ValueError("unknown trace layer geometry")
    if scope not in ("full","routes"):
        raise ValueError("trace capture scope missing or unsupported")
    keys=set()
    for i,kind in enumerate(layers):
        fields=["router_ids","router_weights"]
        if scope=="full":fields+=["moe_out","attn_out","out","recurrent" if kind=="linear_attention" else "qsa_visible"]
        keys.update(f"layer.{i}.{f}" for f in fields)
    return keys


def canonical_qwen4_types(layers):
    # HF 5.27 Qwen4MoeTextConfig.__post_init__ normalizes the on-disk full_attention
    # spelling to indexed_attention. This contract applies to Qwen4 artifacts only;
    # it does not equate dense and indexed attention in any general backend.
    trace_keys(layers,"routes")  # validate the vocabulary before canonicalizing
    return tuple("indexed_attention" if k=="full_attention" else k for k in layers)


def compare(ref,got, *, require_trace=False):
    identity=ref.get("identity")
    allowed={"config.json","model.safetensors.index.json","fixture_identity.json","model.safetensors",
             ".download/COMPLETE",".download/modelscope.json"}
    if (not isinstance(identity,dict) or "config.json" not in identity or
            not set(identity)&{"model.safetensors.index.json","fixture_identity.json","model.safetensors"}
            or not set(identity)<=allowed or any(not isinstance(h,str) or not re.fullmatch("[0-9a-f]{64}",h)
                                                for h in identity.values()) or identity!=got.get("identity")):
        raise ValueError("missing, malformed, or mismatched checkpoint identity")
    if ref["input_ids"]!=got["input_ids"] or ref["forced_continuation"]!=got["forced_continuation"]:
        raise ValueError("prompt or forced continuation differs")
    ri=ref["input_ids"]+ref["forced_continuation"]
    if not ri or list(range(len(ri)))!=ref["positions"] or ref["positions"]!=got["positions"]:
        raise ValueError("input or absolute positions differ")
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
        rscope=ref.get("trace_scope","full"); gscope=got.get("trace_scope","full")
        layers=canonical_qwen4_types(ref.get("trace_layer_types"))
        glayers=canonical_qwen4_types(got.get("trace_layer_types"))
        rkeys=trace_keys(layers,rscope);gkeys=trace_keys(glayers,gscope)
        if layers!=glayers or not rkeys<=gkeys:
            raise ValueError("observed trace geometry or scope cannot cover the reference")
        if any(type(n) is not int or n<1 for n in ref["chunks"]) or sum(ref["chunks"])!=len(ri):
            raise ValueError("trace chunks do not cover positions")
        for j,(rr,gg) in enumerate(zip(ref["trace"],got["trace"])):
            if rr.keys()!=rkeys or gg.keys()!=gkeys:
                raise ValueError("missing/extra trace fields for declared scope")
            for k,x in rr.items():
                check(f"step.{j}.{k}",x,gg[k],exact=k.endswith((".router_ids",".qsa_visible")))
                traces+=1
    check("logits",a,b,rank=True)
    return {"reference_scope":ref.get("trace_scope"),"observed_scope":got.get("trace_scope"),"ok":not failures,"logits_bitwise_equal":(a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))),"rows":len(ri),"vocab":a.shape[-1],"trace_tensors":traces,
            "max_abs":float((a.float()-b.float()).abs().max()),"first_difference":failures[0] if failures else None,
            "failures":failures[:30],"n_failed_checks":len(failures)}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref",required=True,type=Path);p.add_argument("--got",required=True,type=Path)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--got-trace-dir",type=Path,help="scheduler report.json plus trace_step_NNNN.pt")
    a=p.parse_args()
    data=[torch.load(x,map_location="cpu",weights_only=True) for x in (a.ref,a.got)]
    if a.got_trace_dir:
        if not a.trace:p.error("--got-trace-dir requires --trace")
        root=a.got_trace_dir
        if data[1].get("trace"):raise ValueError("two conflicting trace sources")
        names=json.loads((root/"report.json").read_text())["trace_step_files"]
        if names!=[f"trace_step_{i:04d}.pt" for i in range(len(data[0]["chunks"]))]:
            raise ValueError("nonconsecutive, extra or missing step files")
        records=[]
        for name in names:
            pairs=torch.load(root/name,map_location="cpu",weights_only=True)
            if (not isinstance(pairs,list) or not all(isinstance(v,(tuple,list)) and len(v)==2 and
                    isinstance(v[0],str) and isinstance(v[1],torch.Tensor) for v in pairs)
                    or len(dict(pairs))!=len(pairs)):raise ValueError("invalid or duplicate stage")
            records.append(dict(pairs))
        data[1]["trace"]=records
    r=compare(*data,require_trace=a.trace);print(json.dumps(r,indent=2))
    if not r["ok"]:raise SystemExit(1)


if __name__=="__main__":
    main()
