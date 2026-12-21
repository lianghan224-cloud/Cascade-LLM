"""Independent Transformers eager CPU oracle. Never imports Cascade.

Token IDs are fixed, not inferred from text. Output contains per-step CPU tensors.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--ids",required=True,help="comma-separated prompt+forced continuation")
    p.add_argument("--chunks",required=True,help="comma-separated positive chunk sizes")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trace",action="store_true")
    a=p.parse_args()
    ids=list(map(int,a.ids.split(","))); chunks=list(map(int,a.chunks.split(",")))
    if not chunks or min(chunks)<1 or sum(chunks)!=len(ids):
        p.error("chunks must cover all input IDs exactly")
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or a.out.exists():
        raise ValueError("hide GPUs and use a new output path")
    import torch,transformers
    from transformers import Qwen4MoeForConditionalGeneration
    import transformers.models.qwen4_moe.modeling_qwen4_moe as hf
    if torch.version.cuda is not None or transformers.__version__!="5.27.0":
        raise RuntimeError("requires the independent CPU-only Torch / Transformers 5.27.0 environment")
    torch.set_num_threads(2);torch.manual_seed(431)
    model,info=Qwen4MoeForConditionalGeneration.from_pretrained(a.checkpoint,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="eager",experts_implementation="eager",
        output_loading_info=True)
    for k in ("missing_keys","mismatched_keys","error_msgs","conversion_errors"):
        if info.get(k):
            raise ValueError(f"invalid HF load {k}: {info[k]}")
    if any(not k.startswith("mtp.") for k in info.get("unexpected_keys",[])):
        raise ValueError(f"unexpected HF weights: {info['unexpected_keys']}")
    model.eval()
    if any(x.device.type!="cpu" for x in model.parameters()):
        raise ValueError("non-CPU oracle")
    capture={}
    current_layer=[-1]
    def save(k,v):
        if k in capture: raise ValueError("duplicate reference observation: "+k)
        capture[k]=v.detach().cpu().contiguous().clone()
    def hook(i,stage,index=None):
        def take(m,inp,r):
            v=r[index] if index is not None else r
            save(f"layer.{i}.{stage}",v)
        return take
    if a.trace:
        for i,l in enumerate(model.model.language_model.layers):
            l.register_forward_hook(hook(i,"out"))
            l.mlp.register_forward_hook(hook(i,"moe_out"))
            l.mlp.gate.register_forward_hook(hook(i,"router_ids",2))
            l.mlp.gate.register_forward_hook(hook(i,"router_weights",1))
            if l.layer_type=="linear_attention":
                l.linear_attn.register_forward_hook(hook(i,"attn_out"))
            else:
                l.self_attn.register_forward_pre_hook(lambda *unused,idx=i: current_layer.__setitem__(0,idx))
                l.self_attn.register_forward_hook(hook(i,"attn_out",0))
        orig=hf.build_attention_mask_from_topk
        def observe(*args,**kwargs):
            mask=orig(*args,**kwargs)
            if not isinstance(mask,torch.Tensor) or mask.ndim!=4 or mask.shape[1]!=1:
                raise ValueError("unsupported reference attention mask")
            save(f"layer.{current_layer[0]}.qsa_visible",mask[:,0]==0)
            return mask
        hf.build_attention_mask_from_topk=observe
    trace=[]; rows=[]; pos=0; cache=None
    with torch.inference_mode():
        for count in chunks:
            capture.clear()
            r=model(input_ids=torch.tensor([ids[pos:pos+count]]),use_cache=True,cache=cache)
            cache=r.cache
            rows.append(r.logits.detach().cpu().clone())
            if a.trace:
                for i,l in enumerate(model.model.language_model.layers):
                    if l.layer_type=="linear_attention":
                        save(f"layer.{i}.recurrent",cache.get_recurrent_state(i,state_idx=0))
                trace.append(dict(capture))
            pos+=count
    cfg=a.checkpoint/"config.json"
    index=a.checkpoint/"model.safetensors.index.json"
    identity={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in
              (cfg,index,a.checkpoint/"fixture_identity.json") if x.is_file()}
    data={"logits":torch.cat(rows,dim=1),"trace":trace,"chunks":chunks,"positions":list(range(len(ids))),
          "input_ids":ids[:chunks[0]],"forced_continuation":ids[chunks[0]:],"identity":identity,
          "provenance":{"oracle":"HF eager CPU","transformers":str(transformers.__version__),
             "torch":str(torch.__version__),"dtype":"bfloat16","seed":431,"tokenizer":"fixed token IDs",
             "template":None,"rope":json.loads(cfg.read_text())["text_config"]["rope_parameters"]}}
    with a.out.open("xb") as f:torch.save(data,f)
    print(json.dumps({"file":str(a.out),"chunks":chunks,"logits_shape":list(data["logits"].shape),
                      "trace_keys":[len(r) for r in trace],"identity":identity},indent=2))


if __name__=="__main__":
    main()
