"""Independent Transformers eager CPU oracle. Never imports Cascade.

Token IDs are fixed, not inferred from text. Output contains per-step CPU tensors.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


if __package__:
    from .qwen4_artifact_identity import checkpoint_identity
else:
    from qwen4_artifact_identity import checkpoint_identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--ids",help="comma-separated prompt+forced continuation")
    p.add_argument("--chunks",help="comma-separated positive chunk sizes")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--g3-suite",action="store_true",
                   help="One model load, separately reset 8+2,16+4,32+8 BF16 CPU references; route traces only")
    p.add_argument("--greedy-steps",type=int,help="independent free generation from --ids prompt; chunks partition prompt")
    p.add_argument("--eos-ids",default="",help="comma separated greedy stopping IDs")
    a=p.parse_args()
    eos=list(map(int,a.eos_ids.split(","))) if a.eos_ids else []
    if (a.greedy_steps is not None and (a.g3_suite or a.greedy_steps<1)) or (eos and not a.greedy_steps):
        p.error("invalid greedy reference request")

    if a.g3_suite:
        if a.ids or a.chunks or a.trace:
            p.error("suite freezes tokens, chunks and route probes")
        seq=[9419,1814,11,17,23,31,37,41,47,53,59,61,67,71,73,79,83,89,97,101,
             103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199]
        cases=[(seq[:n+m],[n]+[1]*m,a.out/f"hf-{n}plus{m}.pt") for n,m in ((8,2),(16,4),(32,8))]
    else:
        if not a.ids or not a.chunks:p.error("provide --ids and --chunks or --g3-suite")
        ids=list(map(int,a.ids.split(",")));chunks=list(map(int,a.chunks.split(",")))
        if not chunks or min(chunks)<1 or sum(chunks)!=len(ids):
            p.error("chunks must cover all input IDs exactly")
        cases=[(ids,chunks,a.out)]
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or a.out.exists():
        raise ValueError("hide GPUs and use a new output path")
    expected_identity=checkpoint_identity(a.checkpoint)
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
    if a.g3_suite:
        a.out.mkdir(parents=True,exist_ok=False)
        for i,l in enumerate(model.model.language_model.layers):
            l.mlp.gate.register_forward_hook(hook(i,"router_ids",2))
            l.mlp.gate.register_forward_hook(hook(i,"router_weights",1))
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
    for ids,chunks,target in cases:
        ids=list(ids);chunks=list(chunks);prompt_ids=list(ids);prompt_chunks=len(chunks)
        generated=[]
        trace=[]; rows=[]; pos=0; cache=None
        with torch.inference_mode():
            # Each new input comes only from the independent oracle's previous logits.
            for step,count in enumerate(chunks):
                capture.clear()
                r=model(input_ids=torch.tensor([ids[pos:pos+count]]),use_cache=True,cache=cache)
                cache=r.cache
                rows.append(r.logits.detach().cpu().clone())
                if a.trace:
                    for i,l in enumerate(model.model.language_model.layers):
                        if l.layer_type=="linear_attention":
                            save(f"layer.{i}.recurrent",cache.get_recurrent_state(i,state_idx=0))
                if a.trace or a.g3_suite:trace.append(dict(capture))
                pos+=count
                if a.greedy_steps and step+1>=prompt_chunks:
                    token=int(r.logits[0,-1].argmax())
                    generated.append(token)
                    if len(generated)<a.greedy_steps and token not in eos:
                        ids.append(token);chunks.append(1)
        cfg=a.checkpoint/"config.json"
        identity=checkpoint_identity(a.checkpoint)
        if identity!=expected_identity:raise ValueError("checkpoint changed during HF reference")
        data={"logits":torch.cat(rows,dim=1),"trace":trace,"trace_scope":"routes" if a.g3_suite else ("full" if a.trace else "none"),"chunks":chunks,"positions":list(range(len(ids))),
              "trace_layer_types":list(model.config.text_config.layer_types),
              "input_ids":ids[:chunks[0]],"forced_continuation":ids[chunks[0]:],"identity":identity,
              "provenance":{"oracle":"HF eager CPU","transformers":str(transformers.__version__),
                 "torch":str(torch.__version__),"dtype":"bfloat16","seed":431,"tokenizer":"fixed token IDs",
                 "template":None,"rope":json.loads(cfg.read_text())["text_config"]["rope_parameters"]}}
        if a.greedy_steps:
            data.update(input_ids=prompt_ids,forced_continuation=[],generated_ids=generated,
                        sampling="independent_HF_greedy",max_new_tokens=a.greedy_steps,eos_ids=eos)
        with target.open("xb") as f:torch.save(data,f)
        print(json.dumps({"file":str(target),"chunks":chunks,"logits_shape":list(data["logits"].shape),
                          "trace_keys":[len(r) for r in trace],"identity":identity},indent=2))



if __name__=="__main__":
    main()
