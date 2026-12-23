"""Bounded tiny CPU investigation. Replacing attention here is an intervention, never a service backend."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from layer_streaming.kv.runtime import PagedKVRuntime
from tests.test_ragged_prefill_schedule import RaggedPrefillSchedule


def arm(replace_math, match_fixture_rope=False):
    case=RaggedPrefillSchedule()
    original_append=PagedKVRuntime.append; original_attend=PagedKVRuntime.attend
    buffers={}; attention=[]; saved_qkv={}; hf_calls=[]
    hf_proj=[]; candidate_proj={}
    from transformers import LlamaForCausalLM
    from layer_streaming.llama31 import Llama31DecodeExecutor
    old_forward=LlamaForCausalLM.forward; old_linear=Llama31DecodeExecutor._linear
    rotary_buffers = {}
    original_build = Llama31DecodeExecutor._build_rotary_embedding
    def rotary_record(module):
        return dict(dtype=str(module.inv_freq.dtype), values=module.inv_freq.detach().cpu().float().tolist())
    def build_rotary(ex, factory, device):
        module = original_build(ex, factory, device)
        # This particular tiny reference is created in fp32 followed by Module.to(bfloat16).
        # This is not a claim about every HF checkpoint loader or any GPU's rotary buffer.
        if match_fixture_rope:
            module = module.to(dtype=torch.bfloat16)
        rotary_buffers["candidate"] = rotary_record(module)
        return module
    def traced_hf(net,*args,**kw):
        rotary_buffers["hf"] = rotary_record(net.model.rotary_emb)
        row={};handles=[]
        mods=net.model.layers[0]
        for name,mod in (("embedding",net.model.embed_tokens),("normalized",mods.input_layernorm),
                     ("q_proj",mods.self_attn.q_proj),("k_proj",mods.self_attn.k_proj),("v_proj",mods.self_attn.v_proj)):
            def save(_,ins,y,tag=name):
                row[tag]=y.detach().clone()
            handles.append(mod.register_forward_hook(save))
        try:return old_forward(net,*args,**kw)
        finally:
            for h in handles:h.remove()
            hf_proj.append(row)
    def traced_linear(ex,layer,op,x,w):
        y=old_linear(ex,layer,op,x,w)
        if layer==0 and op in ("q_proj","k_proj","v_proj"):
            base=0
            for st,n in zip(ex.kv_cache.states,ex.kv_cache.query_lengths):
                record=candidate_proj.setdefault(st.request_id,{})
                record.setdefault(op,[]).append(y[:,base:base+n].detach().clone())
                if op=="q_proj":record.setdefault("normalized",[]).append(x[:,base:base+n].detach().clone())
                base+=n
        return y
    native_sdpa=F.scaled_dot_product_attention
    def hf_sdpa(q,k,v,*args,**kw):
        out=native_sdpa(q,k,v,*args,**kw)
        hf_calls.append(tuple(x.detach().clone() for x in (q,k,v,out)))
        return out
    def append(runtime,states,layer,key,value,lengths):
        slots=original_append(runtime,states,layer,key,value,lengths)
        start=0
        for state,size in zip(states,lengths):
            track=buffers.setdefault((id(state),layer),[[],[],[]])
            for container,new in zip(track[1:],(key,value)):
                container.append(new[start:start+size].detach().clone())
            start+=size
        return slots
    def attend(runtime,states,layer,query,lengths,*args,**kwargs):
        result=original_attend(runtime,states,layer,query,lengths,*args,**kwargs)
        output=result.output.clone();start=0
        for st,size in zip(states,lengths):
            track=buffers[id(st),layer];track[0].append(query[start:start+size].detach().clone())
            q,k,v=(torch.cat(z).transpose(0,1).unsqueeze(0) for z in track)
            k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
            v=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
            # Independent full-context primitive on the identical post-RoPE Q/K/V used by the paged path.
            if layer==0:saved_qkv[st.request_id]=tuple(x.detach().clone() for x in (q,k,v))
            expected=native_sdpa(q,k,v,dropout_p=0,is_causal=True,
                 scale=runtime.softmax_scale)[0,:,-size:,:].transpose(0,1)
            actual=result.output[start:start+size]
            attention.append(dict(layer=layer,owner=st.request_id,end=q.shape[2],queries=size,
                      elements=actual.numel(),different=(actual!=expected).sum().item(),
                      max_abs=(actual.float()-expected.float()).abs().max().item()))
            if replace_math:output[start:start+size].copy_(expected)
            start+=size
        return replace(result,output=output)
    try:
        with patch.object(Llama31DecodeExecutor,"_build_rotary_embedding",build_rotary),patch.object(PagedKVRuntime,"append",append),patch.object(PagedKVRuntime,"attend",attend),patch.object(F,"scaled_dot_product_attention",hf_sdpa),patch.object(LlamaForCausalLM,"forward",traced_hf),patch.object(Llama31DecodeExecutor,"_linear",traced_linear),torch.no_grad():
            full=case._run_tiny_e2e()
        # Held-out HF runs the entire owner trajectory, ordinary (non-candidate) forward.
        # Look up by unique length, not assumed execution order; exactly two attention layers per owner.
        lengths={len(d["prompt"])+len(d["generated"])-1:rid for rid,d in full.items()}
        if len(lengths)!=len(full) or len(hf_calls)!=2*len(full):raise AssertionError("wrong HF call coverage")
        first_inputs=[]
        for index in range(0,len(hf_calls),2):
            q,k,v,o=hf_calls[index]; rid=lengths[q.shape[-2]]
            projection=hf_proj[index//2]
            for tag in ("normalized","q_proj","k_proj","v_proj"):
                expected=projection[tag]; got=torch.cat(candidate_proj[rid][tag],dim=1)
                if got.shape!=expected.shape:raise ValueError("captured projection shape changed")
                first_inputs.append(dict(owner=rid,layer=0,operand=tag,elements=got.numel(),
                     unequal=(got!=expected).sum().item(),max_abs=(got.float()-expected.float()).abs().max().item()))
            local=saved_qkv[rid]
            for label,have,want in zip(("post_rope_Q","post_rope_K","V"),local,(q,k,v)):
                if have.shape!=want.shape:
                    raise ValueError("HF/candidate operand geometry mismatch")
                first_inputs.append(dict(owner=rid,layer=0,operand=label,elements=have.numel(),
                          unequal=(have!=want).sum().item(),max_abs=(have.float()-want.float()).abs().max().item()))
        rows=[]
        for i,data in full.items():
            for pos,logits in data["rows"]:
                expected=data["hf"][pos]
                rows.append(dict(owner=i,pos=pos,torch10=torch.equal(logits.topk(10).indices,expected.topk(10).indices),
                    stable10=torch.equal(logits.argsort(descending=True,stable=True)[:10],expected.argsort(descending=True,stable=True)[:10]),
                    allclose=bool(torch.allclose(logits,expected,atol=.05,rtol=.05)),greedy=int(logits.argmax())==int(expected.argmax()),
                    bitwise=torch.equal(logits,expected),max_abs=(logits-expected).abs().max().item()))
        return dict(replace_math=replace_math, match_fixture_rope=match_fixture_rope, rotary_buffers=rotary_buffers, torch=str(torch.__version__),rows=rows,independent_first_layer_inputs=first_inputs,same_operands=attention)
    finally:case.doCleanups()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":p.error("CPU-only diagnostic")
    torch.cuda.is_available=lambda:False; torch.cuda.device_count=lambda:0
    def forbid(*args,**kw):raise RuntimeError("GPU initialization forbidden")
    torch.cuda._lazy_init=forbid
    torch.set_num_threads(1)
    result=[arm(replace_math, match_fixture_rope) for match_fixture_rope in (False, True)
            for replace_math in (False, True)]
    with a.out.open("x") as fp:json.dump(result,fp,indent=2)

if __name__=="__main__":main()
