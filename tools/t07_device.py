"""Bound G1 micro-work, isolated from all model weights and live KV pages."""
import ctypes
import hashlib
import json
import os
from . import practical_kineto as k
from .practical_device import require

EFFICIENT = "aten::_scaled_dot_product_efficient_attention"
PREFIX = "cascade.g1."
EXPECTED = {"qkv": "aten::mm", "gate_up": "aten::mm", "residual": "cascade_residual_rms_bf16",
            "activation": "cascade_silu_mul_bf16", "rotary": "rope_kv_bf16_sm89",
            "head": "cascade_cooperative_rms_head_bf16", "suffix": EFFICIENT}
LIMITS = dict(qkv=0., gate_up=0., residual=0., activation=.004, rotary=0., head=0., suffix=.009)


class EvidenceFailure(ValueError):
    pass


def activity(raw, pid):
    """Bind each designated CPU scope to a real device launch on the same stream."""
    events=[e for e in raw["traceEvents"] if e.get("ph")=="X" and "cat" in e]
    gpu=[e for e in events if e["cat"]=="kernel"]
    launches=[e for e in events if e["cat"] in k.RUNTIME and
              e["name"].startswith(("cudaLaunchKernel","cuLaunchKernel","cuLaunchCooperativeKernel"))]
    actual={}
    used=set()
    for name,target in EXPECTED.items():
        mark,=[e for e in events if e["name"]==PREFIX+name]
        k._host(mark,pid)
        if target.startswith("aten::"):
            ops=[e for e in events if e["cat"]=="cpu_op" and e["name"]==target and k._inside(mark,e)]
            require(len(ops)==1,"missing or repeated "+target)
            if name=="suffix":
                require([e for e in events if e["cat"]=="cpu_op" and e["name"] in k.LEAVES and k._inside(mark,e)]==ops
                        and k._shapes(ops[0])==[[2,32,3,128],[2,32,17,128],[2,32,17,128]],
                        "wrong physical SDPA leaf or bucket geometry")
            mark=ops[0]
        found=[]
        for launch in launches:
            if not k._inside(mark,launch):continue
            c=k._corr(launch)
            kernels=[e for e in gpu if k._corr(e)==c]
            require(len(kernels)==1 and c not in used,"missing or ambiguous CUPTI activity")
            event=kernels[0]
            k._host(launch,pid)
            if not target.startswith("aten::"):
                require(target in event["name"],"wrong fused kernel")
            used.add(c)
            found.append(k._gpu(event,launch))
        require(found and (target.startswith("aten::") or len(found)==1),"missing GPU work for "+name)
        actual[name]=found
    require(len({i["stream"] for group in actual.values() for i in group})==1,"unexpected G1 stream switch")
    return actual


def check(root, row, pid):
    data=(root/"kineto.json").read_bytes()
    require(row["trace_sha256"]==hashlib.sha256(data).hexdigest()
            and row["launches"]==activity(json.loads(data),pid) and row["qualification"] is False
            and row["limits"]==LIMITS and set(row["max_errors"])==set(LIMITS)
            and all(type(x) is float and 0<=x<=LIMITS[name] for name,x in row["max_errors"].items()),
            "invalid G1 shape, error, kernel or trace digest")


def _rotate(torch,writer):
    # This small independent module ABI test uses private scratch HND storage.
    # The normal Native lifecycle probe owns separate pools and completion fences.
    from layer_streaming.kv.rope_kv import cpu_rotary
    from layer_streaming.kv.rope_kv_source import ROPE_KV_SYMBOLS
    rng=torch.Generator().manual_seed(7913)
    src=[torch.randn((4,h,128),generator=rng).bfloat16() for h in (32,8,8)]
    a=torch.arange(512,dtype=torch.float32).reshape(1,4,128)/37
    cos,sin=a.cos().bfloat16(),a.sin().bfloat16()
    qr,kr=cpu_rotary(*src[:2],cos,sin)
    pages=torch.tensor([1,0,2,1],dtype=torch.int32)
    offsets=torch.tensor([15,0,5,1],dtype=torch.int32)
    key=torch.zeros(3,8,16,128,dtype=torch.bfloat16)
    value=key.clone()
    dev=torch.device("cuda:0")
    q,k0,v,c,s,p,o,kp,vp=(x.to(dev) for x in (*src,cos,sin,pages,offsets,key,value))
    key[pages.long(),:,offsets.long(),:]=kr
    value[pages.long(),:,offsets.long(),:]=src[-1]
    out=torch.empty_like(q)
    args=tuple((ctypes.c_void_p,t.data_ptr()) for t in (q,k0,v,c,s,p,o,out,kp,vp))
    args+=((ctypes.c_void_p,0),)
    args+=tuple((ctypes.c_longlong,t.stride(0)) for t in (q,k0,v))
    args+=tuple((ctypes.c_int,i) for i in (4,32,8,16,128))
    module=writer._rope_module(dev)
    with torch.autograd.profiler.record_function(PREFIX+"rotary"):
        module.launch(ROPE_KV_SYMBOLS[0],(4,40,1),(64,1,1),
                                    torch.cuda.current_stream(dev).cuda_stream,args)
    return [(out,qr),(kp,key),(vp,value)]


def suffix_probe(torch,cfg,mark):
    from layer_streaming.attention.paged.bucketed_sdpa import plan_buckets,execute_bucketed
    b=plan_buckets((3,2),(17,15),phase="prefill")
    require(len(b)==1 and b[0].mask_kind=="suffix","G1 requires a joint suffix bucket")
    q=torch.zeros(5,32,128,**cfg)
    key=torch.zeros(2,17,8,128,**cfg)
    v=torch.arange(17,**cfg)[None,:,None,None].expand_as(key).contiguous()
    v[1].add_(32)
    v[1,15:].fill_(1024)
    # Gather follows the planner's physical permutation. Compare after inverse scatter.
    idx=list(b[0].indices)
    physical=key[idx],v[idx]
    with mark("suffix"):
        y=execute_bucketed(q,b,lambda _:physical,owner_ids=(41,23),phase="prefill")
    return y,torch.tensor([7.,7.5,8.,38.5,39.])[:,None,None].expand(5,32,128)


def _execute(torch,writer):
    from layer_streaming import fusion_math, fused_head_kernel
    from layer_streaming.projection_fusion import fused_projection
    mark=lambda n:torch.autograd.profiler.record_function(PREFIX+n)
    out={}
    cfg=dict(device="cuda:0",dtype=torch.bfloat16)
    x=torch.ones(1,5,128,**cfg)
    for name,widths in (("qkv",(256,64,64)),("gate_up",(192,192))):
        # Powers of two make the expected row sums exactly representable.
        w=torch.cat([torch.full((n,128),2.**(-i-7),**cfg) for i,n in enumerate(widths)])
        with mark(name):
            parts=fused_projection(name,x,w.split(widths),layer=0)
        out[name]=[(y,torch.full((1,5,n),2.**-i,dtype=torch.bfloat16))
                   for i,(y,n) in enumerate(zip(parts,widths,strict=True))]
    weight=torch.ones(128,**cfg)
    with mark("residual"):
        residual,normalized=fusion_math.residual_rms(x,x,weight,1e-5,layer=0,site="post_attention")
    out["residual"]=[(residual,torch.full((1,5,128),2.)),(normalized,torch.ones(1,5,128))]
    with mark("activation"):
        product=fusion_math.silu_mul(*parts,layer=0)
    out["activation"]=[(product,torch.full((1,5,192),.5/(1+__import__('math').exp(-1))))]
    out["rotary"]=_rotate(torch,writer)
    buf=torch.empty(1,3,128,**cfg)
    ids=torch.tensor([4,0,3],device=x.device)
    head=torch.full((137,128),1/128,**cfg)
    with mark("head"):
        scores=fused_head_kernel.launch(x,ids,weight,1e-5,buf,head)
    out["head"]=[(buf,torch.ones(1,3,128)),(scores,torch.ones(3,137))]
    # Distinct owner values, invalid tail poisoned, zero Q gives a known causal mean.
    out["suffix"]=[suffix_probe(torch,cfg,mark)]
    errors={}
    for name,pairs in out.items():
        errors[name]=0.
        for actual,ref in pairs:
            a=actual.cpu().float()
            require(a.shape==ref.shape and torch.isfinite(a).all().item(),"G1 invalid output "+name)
            errors[name]=max(errors[name],float((a-ref.float()).abs().max()))
        require(errors[name]<=LIMITS[name],"G1 arithmetic mismatch "+name)
    return errors


def run(torch,writer,root):
    from .d3_capture import KinetoSegments
    from .l40s_device import _Archive
    from layer_streaming.dense_fusion import fusion_scope,NAMES
    root.mkdir()
    try:
        tracker=KinetoSegments(_Archive(root))
        tracker.start()
    except Exception as exc:
        raise EvidenceFailure("G1 CUPTI preparation failed") from exc
    try:
        with fusion_scope(NAMES):
            errors=_execute(torch,writer)
    except BaseException:
        try:tracker.stop()
        except Exception:pass
        raise
    try:
        tracker.stop()
        data=(root/"kineto.json").read_bytes()
        row=dict(trace_sha256=hashlib.sha256(data).hexdigest(),limits=LIMITS,max_errors=errors,
                 qualification=False,launches=activity(json.loads(data),os.getpid()))
        check(root,row,os.getpid())
        return row
    except Exception as exc:
        raise EvidenceFailure("G1 failed to correlate GPU activities") from exc
