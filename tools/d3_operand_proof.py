"""Diagnostic only. Verify per-operator inputs; never infer physical width from a route label."""
from itertools import accumulate
from unittest.mock import patch
from .release_d2_routes import LEAVES
from .native_varlen_evidence import VARLEN_OP
from layer_streaming.attention.paged.native_varlen_research import SDPA, SDPA_OP

def need(ok,why):
    if not ok:raise ValueError(why)

def shapes(args,n):
    return [list(v.shape) for v in args[:n]]

def same_view(x,y):
    return (x.device==y.device and x.dtype==y.dtype and x.data_ptr()==y.data_ptr()
            and x.shape==y.shape and x.stride()==y.stride())

def attach(stack,kv,row_get,device):
    import torch
    import torch.nn.functional as F
    from layer_streaming.attention.paged.native_varlen_research import NativeVarlenResearchBackend as Native
    layer=[None]; actual=kv.attend; orig=Native._run; sdpa=F.scaled_dot_product_attention
    requestwise=kv.dispatcher.provider_name==SDPA
    def wrapped_layer(states,idx,q,ql,*a,**kw):
        r=row_get();ids=[s.request_id for s in states]
        need(r is not None and layer[0] is None and ids==r["request_ids"] and list(ql)==r["input_lengths"]
             and kw.get("phase",r["phase"])==r["phase"],
             "diagnostic layer owners differ from frozen WorkItem")
        layer[0]=(int(idx),q,list(ql),ids)
        try:
            with torch.autograd.profiler.record_function("cascade.d3.layer."+str(idx)):
                result=actual(states,idx,q,ql,*a,**kw)
                if "requestwise_workspace" in r:
                    metrics=result.provider_metrics
                    need(metrics["attention_operator_calls"]==len(ids) and metrics["attention_batch_size"]==1
                         and metrics["native_tick"]=="requestwise_gather_sdpa" and metrics["workspace_bytes"]>0,
                         "requestwise metrics changed")
                    r["requestwise_workspace"]=max(r["requestwise_workspace"],metrics["workspace_bytes"])
                return result
        finally:layer[0]=None
    def checked(args):
        need(all(x.device==device for x in args),"non-target tensor passed to physical op")
        need(all(x.dtype==torch.bfloat16 for x in args[:3]),"non-BF16 Q/K/V")
    def gather(q,k,v,*a,**kw):
        if layer[0] is None:return sdpa(q,k,v,*a,**kw)
        idx,q0,ql,ids=layer[0];r=row_get();checked((q,k,v))
        need(r["phase"]=="prefill" or (requestwise and r["phase"]=="decode"),"wrong physical Gather phase")
        ends=list(accumulate([0,*ql]))
        hits=[i for i in range(len(ids)) if same_view(q,q0[ends[i]:ends[i+1]].transpose(0,1).unsqueeze(0))]
        need(len(hits)==1,"Gather Q not an exact view of one frozen owner")
        r["operands"].append(dict(layer=idx,owners=[ids[hits[0]]],leaf="gather",qkv=shapes((q,k,v),3)))
        return sdpa(q,k,v,*a,**kw)
    def packed(self,request,lookup,op):
        need(not requestwise,"packed invocation on requestwise route")
        def invoke(q,k,v,cuq,cuk,*a,**kw):
            idx,q0,ql,ids=layer[0];r=row_get();checked((q,k,v,cuq,cuk))
            need(r["phase"]=="decode" and list(request.batch_view.request_ids)==ids and same_view(q,q0)
                 and list(request.batch_view.host_sequence_lengths)==r["sequence_lengths"]
                 and all(x.dtype==torch.int32 for x in (cuq,cuk)) and op._schema.name==VARLEN_OP,
                 "varlen call does not bind exact layer/owner/Q/metadata/operator")
            # Tiny offsets retained for post-quiescence download, never inspect tensor values in timing.
            r["operands"].append(dict(layer=idx,owners=ids,leaf=VARLEN_OP,qkv=shapes((q,k,v),3),
                 offsets=shapes((cuq,cuk),2),_raw_ptrs=(cuq,cuk)))
            return op(q,k,v,cuq,cuk,*a,**kw)
        return orig(self,request,lookup,invoke)
    for owner,key,repl in ((kv,"attend",wrapped_layer),(Native,"_run",packed),(F,"scaled_dot_product_attention",gather)):
        stack.enter_context(patch.object(owner,key,repl))

def finish_offsets(ticks):
    for r in ticks:
        for x in r.get("operands",[]):
            if "_raw_ptrs" in x:x["cuq"],x["cuk"]=(p.detach().cpu().tolist() for p in x.pop("_raw_ptrs"))

def event_witness(e):
    if e.name not in LEAVES|{VARLEN_OP}:return None
    parent=e.cpu_parent; ancestry={}
    while parent is not None and not parent.name.startswith("cascade.d3.layer."):
        if parent.name==SDPA_OP:
            ancestry["sdpa_input"]=[list(s) for s in parent.input_shapes[:3]]
        if parent.name=="aten::_scaled_dot_product_flash_attention":
            ancestry["flash_parent"]=True
        parent=parent.cpu_parent
    need(parent is not None,"unattributed physical Attention profiler event")
    return dict(layer=int(parent.name.rsplit(".",1)[1]),op=e.name,
                shapes=[list(s) for s in e.input_shapes[:5 if e.name==VARLEN_OP else 3]],**ancestry)

def verify_tick(r,layer,geometry,leaf):
    def lengths(v):return type(v) is list and all(type(i) is int and i>0 for i in v)
    ids=r["request_ids"];w=len(ids);qs=r.get("input_lengths");ss=r.get("sequence_lengths")
    need(w>0 and lengths(ids) and len(set(ids))==w and lengths(qs) and lengths(ss) and len(qs)==len(ss)==w
         and all(q<=s for q,s in zip(qs,ss)) and r["phase"] in ("prefill","decode"),
         "missing physical WorkItem length evidence")
    need(isinstance(geometry,(list,tuple)) and len(geometry)==3 and all(type(i) is int and i>0 for i in geometry)
         and geometry[0]%geometry[1]==0, "missing physical head geometry")
    h,kv,d=geometry
    submitted=[x for x in r.get("operands",[]) if x.get("layer")==layer]
    prof=[x for x in r.get("leaf_events",[]) if x.get("layer")==layer]
    if r["phase"]=="decode" and leaf!=SDPA_OP:
        need(len(submitted)==len(prof)==1 and qs==[1]*w,"missing/extra Decode physical op")
        x=submitted[0];p=prof[0];qkv=[[w,h,d],[sum(ss),h,d],[sum(ss),h,d]]
        offs=[[w+1],[w+1]]
        need(x.get("owners")==ids and x.get("leaf")==p.get("op")==leaf==VARLEN_OP and x.get("qkv")==qkv
             and x.get("offsets")==offs and p.get("shapes")==qkv+offs and x.get("cuq")==list(range(w+1))
             and x.get("cuk")==list(accumulate([0,*ss])),"wrong Native Q/K/V, owner offsets or physical ATen shape")
        return [p["shapes"][0][0]]
    need(leaf in (None,SDPA_OP) and (r["phase"]=="prefill" or
         (qs==[1]*w and min(ss)>1)),"invalid Gather phase or Decode lengths")
    outer=[x for x in prof if x["op"] in LEAVES]
    children=[x for x in prof if x["op"]==VARLEN_OP]
    need(len(outer)==len(submitted)==w and len(outer)+len(children)==len(prof)
         and len(children)<=sum(x["op"]=="aten::_scaled_dot_product_flash_attention" for x in outer),
         "missing actual per-owner Gather SDPA")
    widths=[]
    for i,(p,x) in enumerate(zip(outer,submitted)):
        qkv=[[1,h,qs[i],d],[1,h,ss[i],d],[1,h,ss[i],d]]
        if leaf==SDPA_OP:
            need(p.get("sdpa_input")==qkv and all(lengths(s) for s in p["sdpa_input"]),
                 "missing or different SDPA parent operands")
        need(x.get("owners")==[ids[i]] and lengths(x["owners"]) and x.get("leaf")=="gather"
             and x.get("qkv")==p["shapes"]==qkv and all(lengths(s) for s in x["qkv"]+p["shapes"]),
             "Gather owner or actual Q/K/V mismatch")
        widths.append(p["shapes"][0][0])
    if leaf==SDPA_OP:
        need(all(i>0 and x.get("flash_parent") is True
                 and prof[i-1]["op"]=="aten::_scaled_dot_product_flash_attention"
                 and prof[i-1]["shapes"]==x.get("sdpa_input")
                 for i,x in enumerate(prof) if x["op"]==VARLEN_OP),
             "packed operation outside Gather SDPA")
    return widths

def verify_attention(step, layer, geometry, attention_mode):
    """Select the proof by the admitted mode, never by a convenient observed width."""
    if attention_mode=="bucketed_sdpa":
        from .t05_attention_proof import verify_tick as bucket_tick
        return bucket_tick(step,layer,geometry)
    need(attention_mode=="requestwise" and step.get("attention_mode","requestwise")==attention_mode,
         "unknown or changed attention contract")
    widths=verify_tick(step,layer,geometry,SDPA_OP)
    need(widths==[1]*len(step["request_ids"]), "wrong requestwise width")
    return widths
