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
