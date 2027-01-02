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


def _greedy_trajectory(d):
    ids=d["input_ids"]; steps=d.get("max_new_tokens"); eos=d.get("eos_ids")
    emitted=d.get("generated_ids"); logits=d["logits"]
    if (not isinstance(ids,list) or not ids or not isinstance(emitted,list) or not emitted
            or type(steps) is not int or steps<1 or len(emitted)>steps or not isinstance(eos,list)
            or any(type(i) is not int or not 0<=i<logits.shape[-1] for i in ids+emitted+eos)
            or any(i in eos for i in emitted[:-1])
            or (len(emitted)<steps and emitted[-1] not in eos) or d.get("forced_continuation")!=[]):
        raise ValueError("invalid, truncated, or forced greedy trajectory")
    actual=logits[0,len(ids)-1:].argmax(dim=-1).tolist()
    if emitted!=actual:
        raise ValueError("recorded generation is not the argmax trajectory")
    return ids+emitted[:-1]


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
    greedy=ref.get("sampling")=="independent_HF_greedy" or got.get("sampling")=="greedy_scheduler_B1"
    if greedy:
        if (ref.get("sampling")!="independent_HF_greedy" or got.get("sampling")!="greedy_scheduler_B1"
                or ref.get("max_new_tokens")!=got.get("max_new_tokens") or ref.get("eos_ids")!=got.get("eos_ids")
                or _greedy_trajectory(ref)!=_greedy_trajectory(got)
                or ref["generated_ids"]!=got["generated_ids"]):
            raise ValueError("independent HF and scheduler free-generation trajectories differ")
        ri=_greedy_trajectory(ref)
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
            if x.is_floating_point():
                # Compare bytes as well as finiteness, including signed zero.
                xb=x.contiguous().view(torch.uint8).reshape(x.shape+(x.element_size(),))
                yb=y.contiguous().view(torch.uint8).reshape(y.shape+(y.element_size(),))
                bad=(xb!=yb).any(-1) | ~x.isfinite() | ~y.isfinite()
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
                check(f"step.{j}.{k}",x,gg[k],exact=k.endswith((".router_ids",".router_weights",".qsa_visible")))
                traces+=1
    check("logits",a,b,rank=True)
    return {"sampling":"free_greedy" if greedy else "teacher_forced","reference_scope":ref.get("trace_scope"),"observed_scope":got.get("trace_scope"),"ok":not failures,"logits_bitwise_equal":(a.dtype==b.dtype and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))),"rows":len(ri),"vocab":a.shape[-1],"trace_tensors":traces,
            "max_abs":float((a.float()-b.float()).abs().max()),"first_difference":failures[0] if failures else None,
            "failures":failures[:30],"n_failed_checks":len(failures)}
def load_got_trace(root, got_path, got, n):
    from tools.qwen4_artifact_identity import sha256
    root=Path(root).resolve()
    if (got.get("trace") or Path(got_path).resolve()!=(root/"raw_logits.pt")
            or got.get("trace_scope")!="full"):
        raise ValueError("trace source is ambiguous or not paired with the raw file")
    report=json.loads((root/"report.json").read_text())
    names=[f"trace_step_{i:04d}.pt" for i in range(n)]
    if (report.get("trace_step_files")!=names or sorted(p.name for p in root.glob("trace_step_*.pt"))!=names
            or report.get("raw_sha256")!=sha256(got_path) or report.get("identity")!=got.get("identity")
            or report.get("provenance")!=got.get("provenance") or report.get("sampling")!=got.get("sampling")
            or report.get("generated_ids")!=got.get("generated_ids")
            or report.get("trace_sha256")!=got.get("trace_digests")
            or set(got.get("trace_digests") or {})!=set(names)):
        raise ValueError("unverified/mismatched raw, trace manifest or run provenance")
    records=[]
    for name in names:
        step=root/name
        if step.is_symlink() or sha256(step)!=got["trace_digests"][name]:
            raise ValueError("trace digest mismatch")
        pairs=torch.load(step,map_location="cpu",weights_only=True)
        if (not isinstance(pairs,list) or not all(isinstance(v,(tuple,list)) and len(v)==2 and
                isinstance(v[0],str) and isinstance(v[1],torch.Tensor) for v in pairs)
                or len(dict(pairs))!=len(pairs)):
            raise ValueError("invalid or duplicate stage")
        records.append(dict(pairs))
    return records
def main(argv=None):
    from tools.qwen4_artifact_identity import sha256,validate_pair,qwen4_source_fingerprint
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref",required=True,type=Path);p.add_argument("--got",required=True,type=Path)
    p.add_argument("--trace",action="store_true");p.add_argument("--got-trace-dir",type=Path)
    p.add_argument("--expect-device",help="pin target evidence class, e.g. cuda:0")
    p.add_argument("--expect-source-sha256",help="externally pinned producer source fingerprint")
    p.add_argument("--ref-sha256");p.add_argument("--got-sha256")
    a=p.parse_args(argv)
    hashes=[sha256(x) for x in (a.ref,a.got)]
    if any(want is not None and want!=actual for want,actual in zip((a.ref_sha256,a.got_sha256),hashes)):
        raise ValueError("pinned artifact digest mismatch")
    ref,got=[torch.load(x,map_location="cpu",weights_only=True) for x in (a.ref,a.got)]
    runner=got.get("provenance",{}).get("runner")
    expected_source=a.expect_source_sha256 or qwen4_source_fingerprint(runner)
    validate_pair(ref,got,expect_device=a.expect_device,source_sha256=expected_source)
    if a.got_trace_dir:
        if not a.trace:p.error("--got-trace-dir requires --trace")
        got["trace"]=load_got_trace(a.got_trace_dir,a.got,got,len(ref["chunks"]))
    r=compare(ref,got,require_trace=a.trace)
    r.update(artifact_sha256=dict(zip(("reference","observed"),hashes)),
             observed_provenance=got["provenance"],reference_provenance=ref["provenance"],
             expected_source_sha256=expected_source,
             source_check="external_pin" if a.expect_source_sha256 else "current_checkout",
             expected_device=a.expect_device,GPU="GPU_NOT_RUN" if got["provenance"]["device"]=="sim"
             else "GPU_ARTIFACT_NUMERIC_COMPARISON_ONLY")
    print(json.dumps(r,indent=2))
    if not r["ok"]:raise SystemExit(1)


if __name__=="__main__":
    main()
