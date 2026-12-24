"""Diagnostic only: compare HF full vs same-model chunked prefill on exact token IDs.
This does not modify the frozen full-prefill acceptance oracle.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import torch

def demand(ok, message):
    if not ok:
        raise ValueError(message)

def tensor(x):
    if isinstance(x, (tuple, list)):
        x = x[0]
    demand(torch.is_tensor(x), "unexpected module output")
    return x

def partition_capture(model, prompt, forced, chunk, positions, *, device):
    demand(type(chunk) is int and chunk > 0 and prompt, "bad prompt partition")
    demand(not model.training and next(model.parameters()).device == torch.device(device), "wrong model device/eval")
    seq = list(prompt) + list(forced)
    demand(all(type(i) is int and 0 <= i < model.config.vocab_size for i in seq), "invalid token")
    demand(len(set(positions)) == len(positions) and all(type(i) is int and 0 <= i < len(seq) for i in positions), "bad positions")
    traces, rows, calls = {}, [], []
    active = [None]
    layers = model.model.layers

    def record(key, value):
        start, n = active[0]
        x = tensor(value)
        demand(x.ndim == 3 and x.shape[:2] == (1, n), "unexpected row geometry: " + key)
        for pos in positions:
            if start <= pos < start + n:
                label = (pos, key)
                demand(label not in traces, "duplicate trace")
                traces[label] = x[0, pos-start].detach().cpu().clone()

    def watch(stack, module, name):
        h = module.register_forward_hook(lambda m, a, o: record(name+".out", o))
        stack.callback(h.remove)
        # Only modules with tensor positional input (FFN, projections, norm).
        h = module.register_forward_pre_hook(lambda m, a: record(name+".in", a[0]))
        stack.callback(h.remove)

    with ExitStack() as stack, torch.inference_mode():
        h = model.model.embed_tokens.register_forward_hook(lambda m,a,o: record("embedding.out",o))
        stack.callback(h.remove)
        for i, layer in enumerate(layers):
            prefix = f"layer{i}."
            for name, module in (("input_norm",layer.input_layernorm),("post_norm",layer.post_attention_layernorm),
                                 ("q_proj",layer.self_attn.q_proj),("k_proj",layer.self_attn.k_proj),
                                 ("v_proj",layer.self_attn.v_proj),("o_proj",layer.self_attn.o_proj),
                                 ("mlp",layer.mlp)):
                watch(stack,module,prefix+name)
            h=layer.register_forward_hook(lambda m,a,o,p=prefix:record(p+"hidden.out",o))
            stack.callback(h.remove)
            original=layer.self_attn.forward
            def traced(*args,_fn=original,_i=i,**kwargs):
                with torch.autograd.profiler_legacy.profile(use_cuda=False) as prof:
                    result=_fn(*args,**kwargs)
                leaf={e.key:int(e.count) for e in prof.key_averages() if e.key.startswith("aten::_scaled_dot_product")}
                demand(leaf, "missing actual host SDPA dispatch")
                calls[-1]["attention_ops"].append({"layer":_i,"ops":leaf})
                return result
            stack.enter_context(patch.object(layer.self_attn,"forward",new=traced))
        watch(stack,model.model.norm,"final_norm")
        work=[prompt[i:i+chunk] for i in range(0,len(prompt),chunk)] + [[i] for i in forced]
        past=None;start=0
        for tokens in work:
            active[0]=(start,len(tokens));calls.append(dict(start=start,tokens=list(tokens),attention_ops=[]))
            ids=torch.tensor([tokens],dtype=torch.long,device=device)
            pos=torch.arange(start,start+len(tokens),device=device)[None]
            out=model(input_ids=ids,position_ids=pos,past_key_values=past,use_cache=True)
            past=out.past_key_values
            demand(past is not None and out.logits.shape==(1,len(tokens),model.config.vocab_size), "wrong cache/output")
            demand([v["layer"] for v in calls[-1]["attention_ops"]]==list(range(len(layers))), "incomplete layer trace")
            rows.append(out.logits[0].detach().float().cpu().clone());start+=len(tokens)
        active[0]=None
    demand(start==len(seq) and all(any(key[0]==p for key in traces) for p in positions),"missing positions")
    return dict(logits=torch.cat(rows),traces=traces,calls=calls,input_ids=seq)

def compare(left,right):
    demand(left["input_ids"]==right["input_ids"] and list(left["traces"])!=[] and set(left["traces"])==set(right["traces"]), "different traces")
    diff=[]
    for k,x in left["traces"].items():
        y=right["traces"][k];demand(x.shape==y.shape and x.dtype==y.dtype,"different trace shape/dtype")
        if not torch.equal(x,y):
            diff.append(dict(position=k[0],site=k[1],max_abs=float((x.float()-y.float()).abs().max()),unequal=int((x!=y).sum())))
    a,b=left["logits"],right["logits"]
    demand(a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),"bad logits")
    mask=(a-b).abs()>.05+.05*a.abs()
    return dict(trace_diffs=diff,rows=len(a),failed_rows=int(mask.any(1).sum()),element_outliers=int(mask.sum()),max_abs=float((a-b).abs().max()),
        ordered_top10_equal=int((a.topk(10,dim=-1).indices==b.topk(10,dim=-1).indices).all(1).sum()),argmax_equal=int((a.argmax(1)==b.argmax(1)).sum()))

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--case",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True);p.add_argument("--case-sha",required=True);p.add_argument("--config-sha",required=True);p.add_argument("--owner",default="b0");p.add_argument("--chunk",type=int,default=64)
    p.add_argument("--sm",required=True);p.add_argument("--allow-cuda",action="store_true");a=p.parse_args()
    demand(a.allow_cuda and os.environ.get("CASCADE_USER_GPU_REAUTHORIZED")=="1" and os.environ.get("CUDA_VISIBLE_DEVICES")=="0","GPU authority missing")
    demand(digest(a.case)==a.case_sha and digest(a.checkpoint/"config.json")==a.config_sha,"frozen input/config mismatch")
    from layer_streaming.attention_target import AttentionTarget
    from tools.research_old_model_replay import research_hw
    from transformers import AutoModelForCausalLM
    from tools.qualify_native_varlen import freeze_checkpoint
    demand(digest(a.manifest)==a.manifest_sha,"frozen manifest mismatch")
    weights,initial,stamps=freeze_checkpoint(a.checkpoint,a.manifest,full=True)
    hw=research_hw(torch,AttentionTarget(a.sm))
    r=next(x for x in json.loads(a.case.read_text())["requests"] if x["id"]==a.owner)
    model=AutoModelForCausalLM.from_pretrained(a.checkpoint,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map="cuda:0").eval()
    n=len(r["prompt_ids"]);positions=sorted(set([0,1,min(a.chunk-1,n-1),min(a.chunk,n-1),n-1,n]))
    positions=[i for i in positions if i<n+len(r["forced_ids"])]
    a.out.mkdir(exist_ok=False)
    full=partition_capture(model,r["prompt_ids"],r["forced_ids"],n,positions,device="cuda:0")
    partial=partition_capture(model,r["prompt_ids"],r["forced_ids"],a.chunk,positions,device="cuda:0")
    for name,data in (("full",full),("chunk",partial)):
        torch.save(data,a.out/(name+".pt"))
    demand(initial==stamps(),"checkpoint changed during diagnostic")
    result=compare(full,partial)
    result["frozen_weights"]=weights
    result["full_flash_leaf_matches_expected"]=all(x["ops"]=={"aten::_scaled_dot_product_flash_attention":1} for c in full["calls"] for x in c["attention_ops"])
    result.update(scope="HF_PARTITION_DIAGNOSTIC_NOT_ACCEPTANCE",hardware=hw,case_sha=a.case_sha,config_sha=a.config_sha,owner=a.owner,chunk=a.chunk,calls_full=full["calls"],calls_chunk=partial["calls"])
    (a.out/"report.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()

