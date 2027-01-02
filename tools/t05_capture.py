"""Instrumented G4 only. Check physical SDPA arguments against the pre-write
per-owner stream. All device comparisons stay asynchronous until the step fence.
"""
from contextlib import contextmanager
import json
from unittest.mock import patch

from . import practical_kineto as kineto
from .practical_device import require


def _mask_ok(torch, mask, causal, length, visible, physical_q, physical_s, device):
    # Valid row r is at absolute position visible - length + r.
    if mask is None:
        valid = (causal and length == visible) or (not causal and length == 1 and visible == physical_s)
        return torch.full((), valid, dtype=torch.bool, device=device)
    row = torch.arange(physical_q, device=device)[:, None]
    col = torch.arange(physical_s, device=device)[None, :]
    allowed = col <= visible - length + row
    visible_rows = (mask == 0) == (allowed & (col < visible))
    only_bias = (mask == 0) | torch.isneginf(mask)
    return visible_rows.all() & only_bias.all() & (mask == 0).any(dim=-1).all()


class OperandMonitor:
    """Compare against independent append slices, including previously written pages."""
    def __init__(self, stack, kv, current, device):
        import torch
        import torch.nn.functional as F
        from layer_streaming.attention.paged.bucketed_sdpa import capture_bucketed_sdpa
        self.device = device
        self.current = current
        self.history = {}
        self.rope = None
        from layer_streaming.dense_fusion import enabled
        if enabled("rope_kv"):
            from layer_streaming.kv.rope_kv import capture_rope_inputs
            stack.enter_context(capture_rope_inputs(self.rotary))
        self.flags = []
        self.ctx = self.actual = None
        self.sdpa, self.append, self.attend = F.scaled_dot_product_attention, kv.append, kv.attend
        stack.enter_context(patch.object(kv,"append",self.write))
        stack.enter_context(patch.object(kv,"attend",self.layer))
        stack.enter_context(patch.object(F,"scaled_dot_product_attention",self.call))
        stack.enter_context(capture_bucketed_sdpa(self.inspect))

    def rotary(self, layer, q, k, v, cos, sin, positions):
        import torch
        step=self.current()
        require(self.rope is None and positions.shape==(1,len(q)),"overlapping fused RoPE")
        def rotate(x):
            lo,hi=x.chunk(2,-1)
            return x*cos[0,:,None,:] + torch.cat((-hi,lo),-1)*sin[0,:,None,:]
        expected=torch.tensor([n for p in step["positions"] for n in p],dtype=torch.long).to(
            positions.device,non_blocking=True)
        self.rope=(layer,rotate(q),rotate(k),v.clone(),(positions[0]==expected).all())

    def write(self, states, layer, k, v, lengths, **kw):
        import torch
        ids = [s.request_id for s in states]
        step = self.current()
        require(ids == step["owners"] and list(lengths)==step["input_lengths"]
                and k.shape == v.shape and k.shape[0] == sum(lengths)
                and k.device==v.device==self.device and k.dtype==v.dtype==torch.bfloat16,
                "unbound write operands")
        from layer_streaming.dense_fusion import enabled
        fused=enabled("rope_kv")
        require(fused==(kw.get("_rotary") is not None)==(self.rope is not None),"unbound fused KV write")
        ki0,vi0=k,v
        if fused:
            require(self.rope[0]==layer,"wrong rotary layer")
            ki0,vi0=self.rope[2:4]
        for rid, pos, ki, vi in zip(ids, step["start_positions"], ki0.split(lengths), vi0.split(lengths), strict=True):
            old = self.history.get((layer,rid))
            require((old[0].size(0) if old else 0)==pos,"append prefix changed")
            self.history[layer,rid] = tuple(torch.cat((old[j], data),0) if old else data.clone()
                                             for j,data in enumerate((ki,vi)))
        return self.append(states,layer,k,v,lengths,**kw)

    def layer(self, states, layer, q, lengths, *args, **kw):
        import torch
        step = self.current()
        ids = [s.request_id for s in states]
        require(self.ctx is None and self.actual is None and ids==step["owners"]
                and list(lengths)==step["input_lengths"] and kw["phase"]==step["phase"],
                "changed physical SDPA owner sequence")
        outs = {}
        if self.rope is not None:
            idx,qr,_,_,pos=self.rope
            require(idx==layer, "rotary layer changed before attention")
            rec=dict(layer=layer)
            step["rotary_checks"].append(rec)
            self.flags.append((rec,torch.stack((pos,(qr==q).all()))))
            self.rope=None
        self.ctx = (layer,q.clone().split(lengths),outs)
        start = len(step["operands"])
        try:
            with torch.autograd.profiler.record_function(kineto.LAYER+str(layer)):
                result = self.attend(states,layer,q,lengths,*args,**kw)
            require(self.actual is None and set(outs)==set(ids), "dropped bucket or duplicate dispatch")
            widths = [r["batch_size"] for r in step["operands"][start:]]
            m = result.provider_metrics
            require(m["native_tick"]=="bucketed_gather_sdpa" and m["native_op"]==kineto.SDPA
                    and list(m["attention_batch_sizes"])==widths and m["attention_operator_calls"]==len(widths)
                    and m["attention_batch_size"]==max(widths),"unbound provider metrics")
            receipt = dict(layer=layer)
            step["inverse_checks"].append(receipt)
            self.flags.append((receipt, torch.stack([(out==outs[rid]).all() for rid,out in
                zip(ids,result.output.split(lengths),strict=True)])))
            return result
        finally:
            self.ctx = None

    def call(self,q,k,v,*args,**kw):
        import torch
        require(self.ctx is not None and self.actual is None and not args
                and all(t.dtype==torch.bfloat16 and t.device==self.device for t in (q,k,v)),
                "unattributed, positional or non-BF16 SDPA")
        out = self.sdpa(q,k,v,**kw)
        self.actual = (q,k,v,out,kw)
        return out

    def inspect(self, record, q, k, v, mask, out):
        import torch
        require(self.ctx is not None and self.actual is not None,"missing physical SDPA submission")
        aq,ak,av,ao,kw = self.actual
        self.actual = None
        require(all(a is b for a,b in zip((q,k,v,out,mask),(aq,ak,av,ao,kw.get("attn_mask")),strict=True))
                and kw.get("is_causal",False) is record["is_causal"]
                and kw.get("dropout_p",0.)==0. and kw.get("enable_gqa",False) is False
                and kw.get("scale")==record["scale"],"physical SDPA arguments changed")
        idx,query,outputs = self.ctx
        step = self.current()
        width,heads,physical_q,d=q.shape
        physical_s=k.shape[2]
        require(k.shape==v.shape==(width,heads,physical_s,d) and out.shape==q.shape and
                (mask is None or (mask.device==self.device and mask.dtype==q.dtype and
                 tuple(mask.shape)==(width,1,physical_q,physical_s) and mask.stride(-1)==1 and mask.stride(-2)%8==0)),
                "invalid QKV or bias dimensions")
        owners=[step["owners"][i] for i in record["indices"]]
        require(len(owners)==width and owners==list(record["owner_ids"]), "bucket mapping changed")
        flags = []
        for lane, (i,rid) in enumerate(zip(record["indices"],owners,strict=True)):
            require(rid not in outputs, "duplicate query")
            count = step["input_lengths"][i]
            end = step["sequence_lengths"][i]
            ki, vi = self.history[idx,rid]
            groups = heads//ki.shape[1]
            require(end==ki.shape[0]==vi.shape[0] and groups==record["groups"],"wrong KV span")
            def same(x,expected):
                view = x[lane,:,:end].reshape(ki.shape[1],groups,end,d)
                return (view==expected.transpose(0,1)[:,None]).all() & (x[lane,:,end:]==0).all()
            flags.append(torch.stack(((q[lane,:,:count]==query[i].transpose(0,1)).all() & (q[lane,:,count:]==0).all(),
                same(k,ki),same(v,vi),_mask_ok(torch,None if mask is None else mask[lane,0],
                    record["is_causal"],count,end,physical_q,physical_s,q.device))))
            outputs[rid]=out[lane,:,:count].transpose(0,1).clone()
        step["operands"].append(dict(json.loads(json.dumps(record,allow_nan=False)),layer=idx,owners=owners,
            leaf="bucketed_gather_sdpa",qkv=[list(x.shape)for x in (q,k,v)],dropout_p=0.,enable_gqa=False))
        receipt=dict(layer=idx,owners=owners)
        step["operand_checks"].append(receipt)
        self.flags.append((receipt,torch.stack(flags)))

    def finish(self):
        import torch
        require(self.ctx is None and self.actual is None and self.rope is None and self.flags,"incomplete physical checks")
        bits=torch.cat([x.reshape(-1) for _,x in self.flags]).cpu()
        cursor=0
        for receipt,x in self.flags:
            receipt["matches"]=bits[cursor:cursor+x.numel()].view(x.shape).tolist()
            cursor+=x.numel()
        self.flags.clear()
        require(bool(bits.all()),"Q, KV, suffix mask or inverse owner mapping differs")
        for op in self.current()["operands"]:
            op["verified"]=True


class Segment:
    def __init__(self,root):
        self.root=root
        self.trace=None

    def segment(self, selected):
        raw=json.loads((self.root/"kineto.partial.json").read_bytes())
        from .r6_trace import select
        self.trace=dict(segment=selected,r6=select(raw),linear=[
            e for e in raw["traceEvents"] if e.get("ph")=="X"
            and e.get("cat")=="cpu_op" and e["name"]=="aten::linear"])


@contextmanager
def record_step(root,step):
    import torch
    from .d3_capture import KinetoSegments
    journal=Segment(root)
    prof=KinetoSegments(journal)
    torch.cuda.reset_peak_memory_stats(0)
    prof.start()
    try:
        with torch.autograd.profiler.record_function(kineto.STEP+str(step["tick"])):
            yield journal
    finally:
        prof.stop()
    step["peak_allocated"]=torch.cuda.max_memory_allocated(0)
    step["peak_reserved"]=torch.cuda.max_memory_reserved(0)


def read_step(trace, step, *, layers, pid, card, geometry, mode):
    """Retain dispatch boundaries, actual CUDA kernels and ATen GEMM parent shapes."""
    segment=trace["segment"]
    doc=dict(schema=kineto.SCHEMA,segments=[segment])
    row,=kineto.replay_trace(doc,[step],layers=layers,pid=pid,card=card,geometry=geometry,attention_mode=mode)
    marker,=[e for e in segment["traceEvents"] if e["name"]==kineto.STEP+str(step["tick"])]
    shapes=[]
    for e in sorted(trace["linear"], key=lambda x:x["ts"]):
        kineto._host(e,pid)
        require(e["name"]=="aten::linear" and e["cat"]=="cpu_op" and kineto._inside(marker,e),
                "unbound ATen Linear")
        shapes.append(tuple(tuple(x) for x in kineto._shapes(e,2)))
    ops=row["operations"]
    leaves=[e for o in ops for e in o["events"]]
    parents=[dict(layer=o["layer"],qkv=o["events"][0]["sdpa_input"],mask=o["mask"]) for o in ops] if mode=="bucketed_sdpa" else []
    from .r6_trace import replay
    observed=replay(trace,step,pid)
    if "fusions" in step:
        row["fusion_kernels"]=observed
    return shapes,leaves,parents,row
