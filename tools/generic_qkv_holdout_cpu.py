"""Independent same-input controls on held-out *CPU tiny official HF* tensors, not Generic CUDA runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

def probe(q,k,v,observed):
    import torch
    if any(t.dtype!=torch.bfloat16 or t.device.type!="cpu" for t in (q,k,v,observed)):
        raise ValueError("expected exact captured CPU BF16 inputs")
    _,h,n,d=q.shape;s=k.size(2);hq=k.size(1)
    if h%hq or h<hq or n>s or q.shape[:1]!=(1,) or k.shape!=v.shape or s==0 or d!=k.size(3):
        raise ValueError("unsupported input shape")
    out={};fingerprint=hashlib.sha256()
    for t in (q,k,v):
        fingerprint.update(str(tuple(t.shape)).encode())
        fingerprint.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    def reduce(dtype,reverse,exp_bf16):
        scores=q.to(dtype)@k.repeat_interleave(h//hq,1).to(dtype).transpose(-1,-2)/math.sqrt(d)
        scores=scores.masked_fill(torch.arange(s)[None,:]>torch.arange(s-n,s)[:,None],-math.inf)
        exp=(scores-scores.max(-1,keepdim=True).values).exp()
        val=v.repeat_interleave(h//hq,1).to(dtype)
        if reverse:exp,val=exp.flip((-1,)),val.flip((-2,))
        numerator=exp.to(torch.bfloat16).to(dtype) if exp_bf16 else exp
        return ((numerator@val)/exp.sum(-1,keepdim=True)).to(torch.bfloat16).transpose(1,2).reshape(1,n,-1)
    ref=reduce(torch.float64,False,False)
    if observed.shape!=ref.shape:raise ValueError("wrong observed pre-output projection shape")
    for label,dt,reverse,low in (("fp64",torch.float64,False,False),("fp32",torch.float32,False,False),
                                 ("fp32_reverse_kv",torch.float32,True,False),("fp32_bf16_exp",torch.float32,False,True)):
        value=reduce(dt,reverse,low)
        delta=(value.float()-observed.float()).abs()
        out[label]={"different_from_observed":int(delta.ne(0).sum()),"max_abs":float(delta.max()),
                    "different_from_independent_fp64":int(value.ne(ref).sum())}
    return {"qkv_sha256":fingerprint.hexdigest(),"qkv_geometry":[h,hq,d,n,s],"controls":out}

def run(family,kv_heads,seed,length):
    import torch
    from transformers import AutoModelForCausalLM, AutoConfig
    from .generic_decode_trace import hf_taps,hf_sdpa_input_tap
    cfg=AutoConfig.for_model(family,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
           num_attention_heads=4,num_key_value_heads=kv_heads,vocab_size=83,max_position_embeddings=128,
           num_experts=4,num_experts_per_tok=2,pad_token_id=0,bos_token_id=1,eos_token_id=82,
           attention_dropout=0.0)
    cfg._attn_implementation="sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=AutoModelForCausalLM.from_config(cfg).to(dtype=torch.bfloat16).eval()
    rng=torch.Generator().manual_seed(seed+971);prompt=torch.randint(1,82,(1,length),generator=rng)
    step=[0];raw={};events=[];past=None;result=[]
    with torch.inference_mode(),hf_taps(model,step,raw),hf_sdpa_input_tap(model,step,raw,4,kv_heads,events):
        for i,tokens in enumerate((prompt,torch.tensor([[9]]))):
            step[0]=i
            output=model(input_ids=tokens,past_key_values=past,use_cache=True)
            past=output.past_key_values
            prefix=f"{i}/layer0/"
            result.append(probe(*(raw[prefix+x] for x in ("sdpa_q","visible_k","visible_v","o_proj_input"))))
    return {"model":type(model).__name__,"seed":seed,"events":events,"phases":result,"status":"CPU_ONLY_NOT_GENERIC_CUDA"}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    result=[run(f,n,seed,length) for f,n in (("llama",2),("olmoe",4)) for seed in (7113,8011) for length in (15,17,31,33)]
    with a.out.open("x") as stream:json.dump(result,stream,allow_nan=False,indent=2)
if __name__=="__main__": main()
