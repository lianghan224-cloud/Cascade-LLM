"""Narrow diagnostic taps: real returned tensors, never substitutes model values."""
from contextlib import contextmanager


def put(traces, key, tensor):
    if key in traces:
        raise RuntimeError("duplicate trace "+key)
    traces[key]=tensor.detach().cpu().contiguous().clone()


@contextmanager
def hf_taps(model, step_no, traces):
    handles=[]
    def record(stage,layer):
        def hook(module,args,result):
            if isinstance(result,(tuple,list)):
                result=result[0]
            put(traces,f"{step_no[0]}/layer{layer}/{stage}",result)
        return hook
    try:
        for i,layer in enumerate(model.model.layers):
            # Post-attention residual is exactly the input of the second RMSNorm.
            def pre_norm(module,args,j=i):
                put(traces,f"{step_no[0]}/layer{j}/post_attn_residual",args[0])
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(pre_norm))
            if i==0:
                attn=layer.self_attn
                for op in ("q_proj","k_proj","v_proj"):
                    handles.append(getattr(attn,op).register_forward_hook(record(op,i)))
                def pre_o(module,args):
                    put(traces,f"{step_no[0]}/layer0/o_proj_input",args[0])
                handles.append(attn.o_proj.register_forward_pre_hook(pre_o))
        yield
    finally:
        for handle in handles: handle.remove()


def cascade_taps(executor,step_no,traces):
    def linear(name,hidden,weight,result):
        if name.startswith("model.layers.0.self_attn."):
            stage=name.split(".")[-2]
            if stage in ("q_proj","k_proj","v_proj"):
                put(traces,f"{step_no[0]}/layer0/{stage}",result)
            if stage=="o_proj":
                put(traces,f"{step_no[0]}/layer0/o_proj_input",hidden)
    def capture(stage,i,t):
        if stage=="attention_hidden":
            put(traces,f"{step_no[0]}/layer{i}/post_attn_residual",t)
    executor.linear_trace_callback=linear
    executor.trace_callback=capture


def required_stages(index,layers):
    names=[f"{index}/layer0/{s}" for s in ("q_proj","k_proj","v_proj","o_proj_input")]
    return names+[f"{index}/layer{i}/post_attn_residual" for i in range(layers)]

@contextmanager
def hf_sdpa_input_tap(model, step_no, traces, heads, kv_heads, evidence):
    """Observe real HF SDPA args (including expanded GQA); never change kernel choice."""
    import math
    import torch
    import torch.nn.functional as F
    from unittest.mock import patch
    active=[False]
    attn=model.model.layers[0].self_attn
    def enter(*_): active[0]=True
    def leave(*_): active[0]=False
    handles=[]
    original=F.scaled_dot_product_attention
    def wrapper(*args,**kw):
        if not active[0]:
            return original(*args,**kw)
        def arg(i,name,default=None):
            return args[i] if len(args)>i else kw.get(name,default)
        q,k,v=arg(0,"query"),arg(1,"key"),arg(2,"value")
        mask=arg(3,"attn_mask")
        p=float(arg(4,"dropout_p",0)); causal=arg(5,"is_causal",False)
        scale=kw.get("scale",None)
        if q.ndim!=4 or k.ndim!=4 or q.shape[0]!=1 or q.shape[1]!=heads or k.shape!=v.shape or k.shape[0]!=1 or k.shape[-1]!=q.shape[-1] or k.shape[1] not in (heads,kv_heads):
            raise ValueError("unexpected HF layer0 SDPA tensor geometry")
        if p!=0 or (scale is not None and not math.isclose(scale,1/math.sqrt(q.shape[-1]),rel_tol=1e-12)):
            raise ValueError("unexpected HF attention scale or dropout")
        prefix=f"{step_no[0]}/layer0/"
        if any(t.dtype!=torch.bfloat16 for t in (q,k,v)): raise ValueError("HF SDPA operands not BF16")
        def collapse(t):
            x=t.detach().cpu().contiguous()
            if x.shape[1]==kv_heads: return x
            x=x.reshape(1,kv_heads,heads//kv_heads,*x.shape[2:])
            if not torch.equal(x,x[:,:,:1].expand_as(x)):
                raise ValueError("HF expanded KV head groups not identical")
            return x[:,:,0].contiguous()
        Q,S=q.shape[2],k.shape[2]
        wanted=torch.arange(S)[None,:] <= torch.arange(S-Q,S)[:,None]
        if mask is None:
            actual=(torch.arange(S)[None,:]<=torch.arange(Q)[:,None] if causal else torch.ones((Q,S),dtype=torch.bool))
        else:
            if causal: raise ValueError("simultaneous causal mask and flag")
            x=mask.detach().cpu()
            if not torch.isfinite(x).all() and not x.dtype.is_floating_point: raise ValueError("nonfinite boolean mask")
            if x.dtype==torch.bool: actual=x
            elif x.dtype.is_floating_point and bool(((x==0)|(x==float("-inf"))|(x==torch.finfo(x.dtype).min)).all()): actual=x==0
            else: raise ValueError("unsupported non-causal bias or mask")
            actual=actual.broadcast_to((1,heads,Q,S))
            if not torch.equal(actual,actual[:,:1].expand_as(actual)): raise ValueError("nonuniform head masks")
            actual=actual[0,0]
        if not torch.equal(wanted,actual): raise ValueError("HF layer0 absolute causal visibility inconsistent")
        for label,t in (("sdpa_q",q),("visible_k",collapse(k)),("visible_v",collapse(v))):
            put(traces,prefix+label,t)
        evidence.append(dict(step=step_no[0],q_len=Q,seq_len=S,kv_heads_as_passed=k.shape[1],
                             is_causal=bool(causal),explicit_mask=mask is not None,full_causal_verified=True))
        return original(*args,**kw)
    try:
        handles.append(attn.register_forward_pre_hook(enter))
        handles.append(attn.register_forward_hook(leave))
        with patch.object(F,"scaled_dot_product_attention",wrapper):
            yield
    finally:
        for handle in handles: handle.remove()
