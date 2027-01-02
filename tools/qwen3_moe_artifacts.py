"""Offline identity and row-by-row comparison for private Qwen3-MoE qualification."""
import hashlib
import json
from pathlib import Path


def checkpoint_identity(root):
    root=Path(root)
    index=root/"model.safetensors.index.json"
    names=set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if any(Path(n).name!=n for n in names):
        raise ValueError("invalid shard filename")
    names.update({"config.json"})
    if index.exists(): names.add(index.name)
    for n in ("tokenizer.json","tokenizer_config.json","chat_template.jinja","tokenizer.model","vocab.json","merges.txt"):
        if (root/n).is_file(): names.add(n)
    def digest(p):
        h=hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda:f.read(1<<20), b""): h.update(b)
        return h.hexdigest()
    return {n:digest(root/n) for n in sorted(names)}


def compare(reference, observed):
    import torch
    from safetensors.torch import load_file
    reference,observed=Path(reference),Path(observed)
    want=json.loads((reference/"completed.json").read_text())
    got=json.loads((observed/"completed.json").read_text())
    for field in ("checkpoint_sha256","inputs","steps","rows","layers","vocab_size"):
        if field not in want or want[field]!=got.get(field):
            raise ValueError("identity/coverage mismatch: "+field)
    prompt,forced=want["inputs"]["prompt"],want["inputs"]["forced"]
    lengths=[len(prompt)]+[1]*len(forced)
    if not prompt or want["steps"]!=len(lengths) or want["rows"]!=sum(lengths):
        raise ValueError("incomplete request")
    files={f"step-{i:03}.safetensors" for i in range(len(lengths))}
    for root in (reference,observed):
        if {p.name for p in root.glob("step-*.safetensors")}!=files:
            raise ValueError("missing/extra step file")
    rows=0; max_abs=0.; first=None
    for i,n in enumerate(lengths):
        fn=f"step-{i:03}.safetensors"
        a,b=(load_file(str(root/fn),device="cpu") for root in (observed,reference))
        keys=[f"{j}.{k}" for j in range(want["layers"]) for k in ("attention","ids","weights","experts")]+["logits"]
        if set(keys)!=set(a) or set(keys)!=set(b): raise ValueError("missing/unexpected stage: "+fn)
        for k in keys:
            x,y=a[k],b[k]
            if x.shape!=y.shape or x.ndim!=2 or len(x)!=n or (k=="logits" and x.shape[1]!=want["vocab_size"]):
                raise ValueError(f"invalid row coverage at step {i}/{k}: {x.shape} vs {y.shape}")
            u,v=x.float(),y.float()
            err=(u-v).abs()
            bad=~torch.isfinite(u)|~torch.isfinite(v)|(err>.05+.05*v.abs())
            if k.endswith(".ids"): bad|=(x!=y)
            if k=="logits":
                max_abs=max(max_abs,float(err.max()))
                rank=(u.topk(10).indices!=v.topk(10).indices).any(-1)
                # Identify the expected token at the first bad rank position; never
                # point to an unrelated matching channel merely because its row failed.
                for row in rank.nonzero().flatten().tolist():
                    ur=u[row].topk(10).indices; vr=v[row].topk(10).indices
                    pos=int((ur!=vr).nonzero()[0].item()); bad[row,int(vr[pos])]=True
                rows+=n
            if first is None and bad.any():
                row,col=bad.nonzero()[0].tolist()
                first=dict(step=i,token_position=sum(lengths[:i])+row,stage=k,channel=col,
                           actual=float(u[row,col]),expected=float(v[row,col]))
                if k=="logits": first.update(actual_top10=u[row].topk(10).indices.tolist(),expected_top10=v[row].topk(10).indices.tolist())
    result={"full_vocab_rows":rows,"max_abs_logit_error":max_abs,"first_difference":first,
            "atol":.05,"rtol":.05,"ordered_top10":True, "accepted":first is None}
    if first is not None: raise ValueError(json.dumps(result))
    return result
