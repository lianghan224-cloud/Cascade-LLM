"""Capture route-only reference receipts for a frozen, disjoint 6+6 CPU greedy suite.

Run only in the independent BF16 Torch 2.8+cpu / HF 5.27 environment on OLD.
Tokenizer: checkpoint tokenizer-compat fast BPE, raw text, no chat template.
A single model load; KV reset per request. No full logs, activations or weights
written. This measures HF routing, not Cascade throughput or GPU correctness.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from tools.qwen4_artifact_identity import checkpoint_identity,sha256
from tools.qwen4_cache_replay import digest,save


PROMPTS=(
("train","zh","冬天为什么能在窗户上看到水珠？请解释原因。"),
("train","en","Compare a binary search tree to a sorted list in three sentences."),
("train","code","def merge_intervals(intervals):\n    # Merge overlapping intervals without modifying the input.\n"),
("train","zh","列出三种适合阳台种植的蔬菜，并说明浇水方式。"),
("train","en","Explain why the seasons change without using the word distance."),
("train","code","Write a SQL statement that returns the second highest salary in employees."),
("holdout","code","fn reverse_words(input: &str) -> String {\n    // Reverse word order.\n"),
("holdout","en","Describe how a refrigerator removes heat from a kitchen cupboard."),
("holdout","zh","假设图书馆只能购买五本新书，如何平衡不同读者的需求？"),
("holdout","code","Given a JavaScript array of timestamps, group entries by UTC day.\nfunction groupByDay(rows) {"),
("holdout","zh","用三句话解释为什么溪流中的石头会变圆。"),
("holdout","en","Write the opening paragraph of a story about a lighthouse keeper finding a map.")
)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":raise RuntimeError("CPU mask required")
    import torch,transformers
    if str(torch.__version__)!="2.8.0+cpu" or torch.version.cuda is not None or transformers.__version__!="5.27.0":
        raise RuntimeError("independent CPU-only reference environment required")
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe import modeling_qwen4_moe
    from tokenizers import Tokenizer
    if a.out.exists():raise FileExistsError(a.out)
    a.out.mkdir(parents=True);id0=checkpoint_identity(a.checkpoint)
    tokpath=a.checkpoint/"tokenizer-compat/tokenizer.json";tok=Tokenizer.from_file(str(tokpath))
    cases=[dict(split=s,domain=d,text=t,prompt_ids=tok.encode(t,add_special_tokens=False).ids) for s,d,t in PROMPTS]
    if len({tuple(c["prompt_ids"]) for c in cases})!=12:raise ValueError("duplicate prompt")
    cfg=json.loads((a.checkpoint/"config.json").read_text())["text_config"]
    gen=json.loads((a.checkpoint/"generation_config.json").read_text());eos=gen["eos_token_id"]
    eos=eos if isinstance(eos,list) else [eos]
    meta=dict(checkpoint=id0,tokenizer_sha256=sha256(tokpath),template=None,prompts=cases,max_new_tokens=16,
        eos_ids=eos,source_sha256=sha256(Path(__file__)),hf_model_source_sha256=sha256(modeling_qwen4_moe.__file__),
        torch=str(torch.__version__),transformers=transformers.__version__,dtype="bfloat16",cpu_threads=4)
    save(a.out/"frozen.json",meta)
    torch.set_num_threads(4);torch.manual_seed(431)
    model,info=Qwen4MoeForConditionalGeneration.from_pretrained(a.checkpoint,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="eager",experts_implementation="eager",output_loading_info=True)
    for k in ("missing_keys","mismatched_keys","error_msgs","conversion_errors"):
        if info.get(k):raise RuntimeError(k)
    if any(not k.startswith("mtp.") for k in info.get("unexpected_keys",[])):raise RuntimeError("unexpected keys")
    if any(v.device.type!="cpu" for v in model.parameters()):raise RuntimeError("CPU only")
    model.eval();routes={}
    def hook(i):
        def record(module,inputs,result):
            for k,v in (("router_ids",result[2]),("router_weights",result[1])):
                name=f"layer.{i}.{k}"
                if name in routes:raise ValueError("duplicate route tensor")
                routes[name]=v.detach().clone()
        return record
    for i,l in enumerate(model.model.language_model.layers):l.mlp.gate.register_forward_hook(hook(i))
    for i,c in enumerate(cases):
        cache=None;generated=[];trace=[];chunks=[];feed=c["prompt_ids"]
        with torch.inference_mode():
            for _ in range(16):
                routes.clear();r=model(input_ids=torch.tensor([feed]),cache=cache,use_cache=True)
                cache=r.cache;token=int(r.logits[0,-1].argmax());generated.append(token)
                chunks.append(len(feed));trace.append(dict(routes));feed=[token]
                if token in eos:break
        if checkpoint_identity(a.checkpoint)!=id0:raise ValueError("checkpoint changed during reference")
        target=a.out/f"{i:02}-{c['split']}-{c['domain']}.pt"
        data=dict(identity=id0,input_ids=c["prompt_ids"],forced_continuation=[],generated_ids=generated,
                  positions=list(range(sum(chunks))),chunks=chunks,trace=trace,sampling="independent_HF_greedy",
                  trace_scope="routes",trace_layer_types=cfg["layer_types"],
                  provenance=dict(oracle="HF eager CPU",transformers=meta["transformers"],torch=meta["torch"],
                      dtype="bfloat16",exporter_sha256=meta["source_sha256"],frozen_manifest_sha256=digest(meta)))
        with target.open("xb") as f:torch.save(data,f)
        h=sha256(target)
        with (a.out/(target.name+".sha256")).open("x") as f:f.write(h+"\n")
        print(target.name,h,len(generated),"eos" if generated[-1] in eos else "limit",flush=True)


if __name__=="__main__":main()

