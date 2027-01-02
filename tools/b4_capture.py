"""Opt-in diagnostic; observe official runtime copy/compute events, not timings."""
from contextlib import ExitStack,contextmanager
from copy import deepcopy
from unittest.mock import patch
from layer_streaming.transfer_compare import expected,require

def freeze(svc,entry):
    from layer_streaming.mixed_runtime import MixedDtypeRuntime
    from layer_streaming.entry_manifest import NATIVE
    from tools.d3_observe import card_identity
    import torch
    rt=svc.scheduler.model_runtime
    require(entry["profile"]==NATIVE and isinstance(rt,MixedDtypeRuntime) and
            torch.device(rt.device).type=="cuda" and entry["device"]==str(rt.device),"actual Native CUDA Dense service required")
    plan=rt.plan.as_dict();plan["geometry"]=dict(plan["geometry"]);plan["geometry"].pop("model_id",None)
    frozen=dict(schema="cascade.b4.frozen.v1",execution_plan=plan,entry_identity=entry,device=str(rt.device),
                runtime_instance=rt._runtime_identity,store_generation=rt.store.load_generation,store_mode=rt.store.mode.value,
                resident_units=[u.unit_id for u in rt.resident_units],card=card_identity(torch.device(rt.device)))
    import subprocess
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    require(not subprocess.check_output(["git","status","--porcelain"],cwd=root,text=True).strip(),
            "real-card comparison requires clean frozen source and out-of-tree evidence")
    frozen.update(git=subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],cwd=root,text=True).splitlines(),
                  torch_build=str(torch.__version__),cuda_build=torch.version.cuda,
                  scope="single loaded runtime, streamed transformer matrices; excludes vocab/KV/MoE")
    require(set(expected(frozen))=={u.unit_id for u in rt.streamed_units} and rt.slot_count==plan["slot_count"],"placement disagrees with loaded plan")
    return frozen

def verify_source_rows(mode,rows,expected_rows):
    """(destination offset, live ptr, nbytes, pinned, source device) from actual tensors; never export raw addresses."""
    require(mode in ("full_pinned","pinned_staging") and len(rows)==len(expected_rows)>0 and
            all(device=="cpu" and pinned is True and pp==ep and pp>0 and n==en and off==eo
                for (off,pp,n,pinned,device),(eo,ep,en) in zip(rows,expected_rows)),
            "actual transfer source not the expected pinned CPU backing")
    return {"kind":mode,"source_device":"cpu","source_pinned":True,"storage_identity_matched":True,"piece_count":len(rows)}

def source_proof(rt,u,lease,src):
    import torch
    slot=rt.transfer_slots[lease.slot_index];mode=rt.store.mode.value
    require(slot.device==rt.device and slot.dtype==torch.uint8 and slot.is_contiguous() and
            slot.numel()>=u.transfer_bytes and slot.is_cuda,"transfer target not actual bound CUDA slot")
    def desc(off,t):
        require(torch.is_tensor(t) and t.device.type=="cpu" and t.dtype==torch.uint8 and
                t.ndim==1 and t.is_contiguous(),"unexpected transfer source tensor")
        return (off,t.data_ptr(),t.numel(),t.is_pinned(),t.device.type)
    if mode=="full_pinned":
        require(not torch.is_tensor(src),"direct transfer unexpectedly staged")
        rows=[desc(off,t) for off,t in src]
        want=[(t.device_offset,rt.store.view(t.weight_name).data_ptr(),t.storage_bytes) for t in u.tensors]
    else:
        rows=[desc(0,src)]
        slots=[t for t in rt.store.staging_slots if t.data_ptr()==src.data_ptr() and t.numel()>=u.transfer_bytes]
        require(len(slots)==1,"staging slot backing not identified")
        want=[(0,slots[0].data_ptr(),u.transfer_bytes)]
    return dict(verify_source_rows(mode,rows,want),destination_device=str(slot.device))

class Trace:
    def __init__(self,rt):self.rt=rt;self.steps=[];self.active=False
    def note(self,kind,stream,event=None):
        if not self.active:return
        for role,obj in (("copy",self.rt.copy_stream),("compute",self.rt.compute_stream),("coordinator",self.rt.coordinator)):
            if stream is obj:self.steps.append((kind,role,event));return
    def one(self,kind,role,event=None):
        ids=[i for i,(k,r,e) in enumerate(self.steps) if (k,r)==(kind,role) and e is event]
        require(len(ids)==1,"missing/ambiguous actual event: "+role+" "+kind)
        return ids[0]
    def bind(self,ledger,base,device,check_event):
        previous={};last=None;last_i=-1
        for e in base["entries"]:
            x=ledger.copies[e["unit"]];ready=x.ready;free=x.free
            e["proof"]=d=dict(device=device,copy_record=self.one("record","copy",ready),compute_wait=self.one("wait","compute",ready),
                compute_record=self.one("record","compute",free),ready_complete=check_event(ready),free_complete=check_event(free),
                reuse_wait=self.one("wait","copy",previous[x.slot]) if x.slot in previous else None)
            if hasattr(x,"h2d_source_proof"):e["source"]=x.h2d_source_proof
            previous[x.slot]=free
            if d["compute_record"]>last_i:last,last_i=free,d["compute_record"]
        require(last is not None,"empty work/streamed weights")
        base["drain"]=dict(wait=self.one("wait","coordinator",last),sync=self.one("sync","coordinator"),waited_last_free=True)

@contextmanager
def observe_transfers(rt):
    """Observe one runtime's actual pinned sources and ordered, completed events."""
    import torch
    from layer_streaming.transfer_accounting import WeightTransferLedger
    trace=Trace(rt)
    old_start=WeightTransferLedger.start;old_finish=WeightTransferLedger.finish
    def start(ledger,u,lease,src):
        proof=source_proof(rt,u,lease,src) if trace.active and ledger is rt._transfer_ledger else None
        entry=old_start(ledger,u,lease,src)
        if proof is not None:entry.h2d_source_proof=proof
        return entry
    def finish(ledger):
        result=old_finish(ledger)
        if trace.active and ledger is rt._transfer_ledger and result["entries"]:
            def complete(e):
                return isinstance(e,torch.cuda.Event) and str(e.device)==str(rt.device) and e.query() is True
            trace.bind(ledger,result,str(rt.device),complete)
        return result
    def wrapper(kind,fn):
        def obs(instance,*args,**kw):
            value=fn(instance,*args,**kw)
            if kind=="record":trace.note(kind,args[0] if args else kw.get("stream"),instance)
            elif kind=="wait":trace.note(kind,instance,args[0] if args else kw.get("event"))
            else:trace.note(kind,instance)
            return value
        return obs
    with ExitStack() as st:
        for obj,attr,k in ((torch.cuda.Event,"record","record"),(torch.cuda.Stream,"wait_event","wait"),(torch.cuda.Stream,"synchronize","sync")):
            st.enter_context(patch.object(obj,attr,wrapper(k,getattr(obj,attr))))
        st.enter_context(patch.object(WeightTransferLedger,"start",start))
        st.enter_context(patch.object(WeightTransferLedger,"finish",finish))
        yield trace

@contextmanager
def watched(svc):
    from layer_streaming import batch_scheduler
    rt=svc.scheduler.model_runtime;log=[];input_ids={}
    old_work=batch_scheduler.run_batch_work_item
    def work(e,r,rids,ids,positions):
        require(r is rt and not trace.active,"foreign or overlapping work item")
        m=e.kv_cache.work_item_meta
        require(tuple(m.request_ids)==tuple(rids) and len(set(rids))==len(ids)==len(positions)==len(rids),"wrong work owners")
        for rid,seq,pos in zip(rids,ids,positions):
            seen=input_ids.setdefault(rid,[])
            require(seq and list(pos)==list(range(len(seen),len(seen)+len(seq))),"missing or duplicated input position")
            seen.extend(seq)
        if m.phase!="decode":return old_work(e,r,rids,ids,positions)
        before=rt.transfer_stats();trace.steps=[];trace.active=True
        try:
            value=old_work(e,r,rids,ids,positions)
            after=rt.transfer_stats()
            require(not after["failed_or_quarantined"] and not after["capture_errors"] and
                    not after["owned_transfer_slots_live"],"transfer step not safely completed")
            receipt=deepcopy(after["last_work_item"])
            require(list(receipt["request_ids"])==list(rids) and list(receipt["starts"])==[p[0] for p in positions] and
                    all(len(x)==len(p)==1 for x,p in zip(ids,positions)),"actual receipt belongs to different work")
            receipt["work_ordinal"]=after["completed_work_items"]
            receipt["counter_delta"]=[after[k]-before[k] for k in ("completed_work_items","cumulative_completed_copy_commands","cumulative_completed_copy_payload_bytes")]
            log.append((receipt,[x[0] for x in ids]))
            return value
        finally:trace.active=False;trace.steps=[]
    with observe_transfers(rt) as trace, patch.object(batch_scheduler,"run_batch_work_item",work):
        rt.enable_transfer_capture(True)
        try:yield log,input_ids
        finally:rt.enable_transfer_capture(False)
