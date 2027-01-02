"""Real localhost SSE bursts; one server process, one arm. No admission gate in the batch arm."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import threading
import time
from unittest.mock import patch
from urllib.request import Request,ProxyHandler,build_opener
from .d3_observe import Peaks,digest,h2d,software_snapshot,LinkRates

class CudaCompletionWitnesses:
    """Measurement-only retention of original events for one finite burst."""
    def __init__(self, event_type, device):
        self.event_type = event_type
        self.device = device
        self.records = {}
        self.event_ids = set()

    def capture(self, fence):
        opid = getattr(fence, "operation_id", None)
        event = getattr(fence, "cuda_event", None)
        if (not opid or opid in self.records or id(event) in self.event_ids
                or getattr(fence, "status", None) != "submitted"
                or not isinstance(event, self.event_type)
                or event.device != self.device):
            return False
        self.records[opid] = (fence, event)
        self.event_ids.add(id(event))
        return True

    def completed_count(self):
        try:
            for opid, (fence, event) in self.records.items():
                # KVMetrics confirmation clears the mutable event slot.
                if (fence.operation_id != opid or fence.status != "completed"
                        or fence.cuda_event is not None or fence.cancelled
                        or fence.error is not None or fence.query_error is not None
                        or event.device != self.device or not event.query()):
                    return 0
        except Exception:
            return 0
        return len(self.records)


def diagnostic_profiler(device_type):
    # Collect the host-side *actual ATen dispatch* on the service worker itself.
    # This is not a CUDA activity trace. Device binding and completion are
    # independently checked by operand, provider, and CUDA-event witnesses.
    if device_type not in ("cpu", "cuda"):
        raise ValueError("unexpected worker device")
    # Torch 2.4.1's default CPU profiler initializes Kineto in a service
    # thread even with use_kineto=False. Keep the same host event reader
    # for both builds so it never installs a main-thread client here.
    from torch.autograd.profiler_legacy import profile
    return profile(use_cuda=False, record_shapes=True)


class KinetoSegments:
    """Opt-in device trace. Prepare Kineto on the main thread before serving.

    The pinned 2.4.1 autograd profiler's __exit__ synchronizes the entire GPU.
    Use its separate prepare/start and stop hooks after the caller's own fences.
    Workers enable and disable their own thread-local record-function callbacks.
    """
    def __init__(self, journal):
        from .practical_kineto import SCHEMA
        if threading.current_thread() is not threading.main_thread():
            raise ValueError("Kineto must be initialized on the main thread")
        self.journal = journal
        self.path = journal.root/"kineto.partial.json"
        self.trace = dict(schema=SCHEMA, segments=[])
        self.owner = None
        self.prepare()

    def prepare(self):
        import torch
        if str(torch.__version__) != "2.4.1+cu121":
            raise ValueError("unexpected Kineto ABI")
        self.prof = torch.autograd.profiler.profile(
            use_device="cuda", use_kineto=True, use_cpu=True, record_shapes=True)
        if self.prof.kineto_activities != {torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA}:
            raise ValueError("CUPTI activity recording unavailable")
        self.prof._prepare_trace()

    def start(self):
        if self.owner is not None:
            raise ValueError("overlapping Kineto sessions")
        if self.prof is None:
            self.prepare()
        self.prof._start_trace()
        self.owner = threading.get_ident()

    def stop(self):
        from torch.autograd import profiler
        from .practical_kineto import select_segment
        if self.owner != threading.get_ident():
            raise ValueError("Kineto thread changed")
        self.owner = self.prof = None
        try:
            result = profiler._disable_profiler()
        finally:
            profiler._run_on_profiler_stop()
        # Retain an unparsed segment on failure. Successful segments preserve
        # the original Chrome records for every SDPA and H2D correlation.
        result.save(str(self.path))
        segment = select_segment(json.loads(self.path.read_bytes()))
        self.journal.segment(segment)
        self.trace["segments"].append(segment)
        self.path.unlink()
        return segment


def physical_witness(e, events, row):
    from .d3_operand_proof import event_witness
    try:
        return event_witness(e)
    except ValueError:
        def metadata(x):
            return dict(name=x.name, id=x.id, thread=x.thread, node=x.node_id,
                        device_type=str(x.device_type), is_async=x.is_async,
                        start_us=x.time_range.start, end_us=x.time_range.end)
        parent=e.cpu_parent
        chain=[]
        while parent is not None:
            chain.append(metadata(parent))
            parent=parent.cpu_parent
        row["unattributed_event"] = dict(event=metadata(e), input_shapes=e.input_shapes,
            parents=chain, layer_markers=[metadata(x) for x in events
                if x.name.startswith("cascade.d3.layer.")])
        raise


class HandlerTrace:
    """Per-burst server observations, independent of token IDs reported by the client."""
    def __init__(self):
        self.condition = threading.Condition()
        self.ordinal = self.active = self.peak = 0
        self.intervals = {}

    def enter(self):
        with self.condition:
            self.ordinal += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            return self.ordinal

    def exit(self, handler, start, rid):
        with self.condition:
            self.active -= 1
            self.ordinal += 1
            key = handler.headers.get("X-Cascade-Sample")
            if key in self.intervals:
                raise ValueError("duplicate burst sample")
            self.intervals[key] = (rid, [start, self.ordinal])
            self.condition.notify_all()

    def attach(self, rows, timeout):
        with self.condition:
            if not self.condition.wait_for(lambda: self.active == 0, timeout):
                raise ValueError("handler still active at end of burst")
            for row in rows:
                key = row["sample_id"].encode().hex()
                row["server_request_id"], row["handler_interval"] = self.intervals.get(key, (None, None))

def workload(d):
    if d.get("schema")!="cascade.d3.workload.v1" or not isinstance(d.get("requests"),list) or not d["requests"]:
        raise ValueError("need nonempty cascade.d3.workload.v1")
    keys=set()
    for r in d["requests"]:
        if not isinstance(r.get("id"),str) or not r["id"] or r["id"] in keys:raise ValueError("duplicate/empty sample ID")
        keys.add(r["id"])
        if (not isinstance(r.get("input_ids"),list) or not r["input_ids"] or any(type(i)!=int or i<0 for i in r["input_ids"])
                or type(r.get("max_new_tokens"))!=int or r["max_new_tokens"]<=0):raise ValueError("invalid prompt/length")
    return d["requests"]

def post(url,r,barrier,timeout,*,on_event=None,cancel_after=None):
    if cancel_after is not None and (type(cancel_after)!=int or cancel_after<=0):raise ValueError('positive cancellation token count required')
    body=json.dumps({"prompt_tokens":r["input_ids"],"sampling":{"top_k":1,"max_new_tokens":r["max_new_tokens"]},
                     "eos_token_ids":[],"seed":0}).encode()
    request=Request(url,body,{"Content-Type":"application/json","X-Cascade-Sample":r["id"].encode().hex()},method="POST")
    from .replay_validation_service import checked_events
    opener=build_opener(ProxyHandler({}))
    barrier.wait(timeout)
    start=time.perf_counter();stamps=[];ids=[];rid=None;status="missing_terminal";error=None;reason=None
    try:
        with opener.open(request,timeout=timeout) as response:
            for ev,data in checked_events(response, None):
                if ev=="token":
                    rid=data["request_id"];ids.append(data["token_id"]);stamps.append(time.perf_counter())
                    if on_event is not None:on_event("token",dict(data))
                    if cancel_after is not None and len(ids)==cancel_after:
                        status="client_cancelled";break
                elif ev=="done":
                    status=data["status"]
                    if status=="finished":
                        reason=data["finish_reason"]
                        if reason!="length" or len(ids)!=r["max_new_tokens"]:
                            raise ValueError("D3 requires explicit empty EOS and fixed output count")
                    if on_event is not None:on_event("done",dict(data))
                elif ev=="error":error=data.get("error");status="server_error"
    except Exception as e:
        status="http_error";error=str(e)
        if hasattr(e,"read"):error+=" "+e.read(2048).decode(errors="replace")
    return {"sample_id":r["id"],"request_id":rid,"status":status,"error":error,"token_ids":ids,
       "server_request_id":rid,"finish_reason":reason if status=="finished" else status,"start":start,"end":time.perf_counter(),"token_delivered":stamps,"ttft":stamps[0]-start if stamps else None,
       "tpot":(stamps[-1]-stamps[0])/(len(stamps)-1) if len(stamps)>1 else None}

def burst(server,svc,spec,arm,mode,identity,timeout=300):
    from layer_streaming import batch_scheduler as bs
    import torch
    from contextlib import nullcontext
    req=workload(spec);rt=svc.scheduler.model_runtime
    # The D3 launcher adds this proof after live device admission. C8 and
    # ordinary practical_bench use the original timing collector unchanged.
    bound_sdpa=identity.get("device_authorization") is not None
    schedule=[]
    serial=threading.Lock();trace=HandlerTrace();tl=threading.local()
    tally=Counter();work_count=[0];bad_count=[0]; proof_ids=set();
    owner_work={};work_widths=Counter();width_receipt=[None]
    entered={};dispatched={};ticks=[];vocab=Counter();current=[None];routes=[]; witnesses=(CudaCompletionWitnesses(torch.cuda.Event,
        torch.device(identity["entry_identity"]["device"])) if identity["device_type"]=="cuda" else None)
    orig_http=server.RequestHandlerClass.do_POST;orig_submit=svc.submit_body;work=bs.run_batch_work_item
    def handle(handler):
        tl.arrived=time.perf_counter()
        start = trace.enter()
        tl.rid = None
        try:
            with (serial if arm=="sequential" else nullcontext()):return orig_http(handler)
        finally:
            trace.exit(handler, start, tl.rid)
    def submit(body,started,**kw):
        req=orig_submit(body,started,**kw)
        obj=req[0] if isinstance(req,tuple) else req
        tl.rid = obj.request_id
        entered[obj.request_id]=tl.arrived # before serial admission lock
        return req
    op_shapes=Counter()
    def run(executor,runtime,rids,tokens,positions):
        t=time.perf_counter();work_count[0]+=1
        for rid in rids:dispatched.setdefault(rid,t)
        meta=getattr(executor.kv_cache,"work_item_meta",None)
        phase=meta.phase if meta is not None else ("decode" if all(len(x)==1 and x[0]>0 for x in positions) else "prefill")
        if identity["device_type"]=="cuda":
            if meta is None or list(meta.request_ids)!=list(rids) or len(set(rids))!=len(rids) or not rids:
                raise ValueError("missing frozen per-request work item")
            if phase not in ("prefill","decode"):raise ValueError("invalid work item phase")
            work_widths[(phase,len(rids))]+=1
            width_receipt[0]=[phase,len(rids),0]
            if bound_sdpa:
                if (len(rids)!=len(tokens) or len(rids)!=len(positions)
                        or tuple(map(len,tokens))!=meta.query_lengths or tuple(p[0] for p in positions)!=meta.starts):
                    raise ValueError("SDPA owner lengths differ from frozen work item")
                schedule.append(dict(phase=phase,request_ids=list(rids),input_lengths=list(map(len,tokens)),
                                     sequence_lengths=[int(pp[-1])+1 for pp in positions],layers=[]))
            for rid,ids,pp in zip(rids,tokens,positions):
                o=owner_work.setdefault(rid,{"prefill":[],"decode":[],"prefill_chunks":0})
                pos=len(o["prefill"])+len(o["decode"])
                if (not ids or list(pp)!=list(range(pos,pos+len(ids))) or phase=="decode" and len(ids)!=1
                        or phase=="prefill" and o["decode"]):raise ValueError("invalid timed token ownership/position")
                o[phase].extend(ids)
                if phase=="prefill":o["prefill_chunks"]+=1
        def observed_work():
            try:
                result=work(executor,runtime,rids,tokens,positions)
                if width_receipt[0] is not None and width_receipt[0][2]!=identity["layer_count"]:
                    raise ValueError("missing physical attention call in work item")
                return result
            finally:width_receipt[0]=None
        if mode!="diagnostic":return observed_work()
        row={"phase":phase,"request_ids":list(rids),"selected_width":len(rids),"input_lengths":list(map(len,tokens))}
        if identity["device_type"]=="cuda":
            row.update(sequence_lengths=[int(pp[-1])+1 for pp in positions],operands=[],leaf_events=[])
        ticks.append(row);current[0]=len(ticks)-1;op_shapes.clear()
        try:
            row["host_dispatch_collector"] = "torch.autograd.profiler_legacy.profile.cpu"
            with diagnostic_profiler(identity["device_type"]) as prof:
                result=observed_work()
            for e in prof.function_events:
                if identity["device_type"]=="cuda":
                    witness=physical_witness(e,prof.function_events,row)
                    if witness is not None:row["leaf_events"].append(witness)
                if e.name in ("aten::mm","aten::addmm","aten::bmm"):
                    op_shapes[(e.name,tuple(e.input_shapes[1 if e.name=="aten::addmm" else 0]))]+=1
                elif "flash" in e.name or "scaled_dot_product" in e.name:op_shapes[(e.name,())]+=1
            return result
        finally:
            row["aten"]=[{"op":k,"lhs":s,"calls":n} for (k,s),n in op_shapes.items()]
            current[0]=None
    def one_vocab(f,key,field):
        def call(*a,**kw):
            out=f(*a,**kw);vocab[key]+=field();return out
        return call
    kv=svc.scheduler.kv_runtime;vc=getattr(svc.scheduler.executor,"vocab_runtime",None)
    with ExitStack() as stack:
        for obj,name,new in ((server.RequestHandlerClass,"do_POST",handle),(svc,"submit_body",submit),(bs,"run_batch_work_item",run)):
            stack.enter_context(patch.object(obj,name,new))
        if vc is not None:
            if vc.stream_embedding:stack.enter_context(patch.object(vc,"embedding",one_vocab(vc.embedding,"embedding",lambda:vc.last_embedding_h2d_bytes)))
            if vc.stream_lm_head:stack.enter_context(patch.object(vc,"lm_head_topk",one_vocab(vc.lm_head_topk,"head",lambda:vc.last_profile["h2d_bytes"])))
        if bound_sdpa:
            attend=kv.attend
            def scheduled_layer(states,idx,q,ql,*a,**kw):
                step=schedule[-1];wr=width_receipt[0]
                if (wr is None or type(idx) is not int or idx!=len(step["layers"]) or wr[2]!=idx
                        or kw.get("phase")!=step["phase"] or list(ql)!=step["input_lengths"]
                        or [s.request_id for s in states]!=step["request_ids"]):
                    raise ValueError("SDPA layer order, phase or owners changed")
                result=attend(states,idx,q,ql,*a,**kw)
                if wr[2]!=idx+1:raise ValueError("missing SDPA completion fence")
                step["layers"].append(idx)
                return result
            stack.enter_context(patch.object(kv,"attend",scheduled_layer))
        if getattr(kv,"_metrics",None) is not None and (mode=="diagnostic" or identity["device_type"]=="cuda"):
            rec=kv._metrics.record_attention_execution
            def receipt(**kw):
                b=kw.get("native_phase_binding");f=kw.get("completion_fence")
                if identity["device_type"]=="cuda":
                    opid=getattr(f,"operation_id",None); wr=width_receipt[0]
                    if (not b or len(b)!=13 or b[4]!="cuda_event" or kw.get("status")!="submitted"
                        or kw.get("execution_path")!="paged_dispatcher" or kw.get("fallback_reason") is not None
                        or (bound_sdpa and (kw.get("engine")!=b[1] or kw.get("error") is not None))
                        or opid is None or opid in proof_ids or wr is None or list(b[7:9])!=wr[:2]
                        or not witnesses.capture(f)):
                        bad_count[0]+=1
                    else:
                        proof_ids.add(opid);tally[tuple(b)]+=1; wr[2]+=1
                if current[0] is not None:
                    ctx=kw.get("route_context") or {}
                    routes.append({"tick":current[0],"layer":ctx.get("layer"),"request_ids":ctx.get("request_ids"),
                                   "path":kw.get("execution_path"),"engine_invoked":ctx.get("engine_invoked"),"binding":list(b) if b else None,"status":kw.get("status"),
                                   "fallback":kw.get("fallback_reason"),"engine":kw.get("engine"),
                                   "workload":kw.get("workload"),"dispatcher_selected":ctx.get("dispatcher_selected"),
                                   "dispatcher_backend":ctx.get("dispatcher_backend")})

                return rec(**kw)
            stack.enter_context(patch.object(kv._metrics,"record_attention_execution",receipt))
        if mode=="diagnostic" and identity["device_type"]=="cuda":
            from .d3_operand_proof import attach
            attach(stack,kv,lambda:ticks[current[0]] if current[0] is not None else None,torch.device(rt.device))
        before=software_snapshot(rt)
        with LinkRates(identity["card"],diagnostic=(mode=="diagnostic")) as link, Peaks(rt,identity["card"]) as peaks, ThreadPoolExecutor(max_workers=len(req)) as pool:
            barrier=threading.Barrier(len(req));url=f"http://127.0.0.1:{server.server_port}/v1/generate"
            fs=[pool.submit(post,url,r,barrier,timeout) for r in req];rows=[f.result() for f in fs]
        trace.attach(rows, timeout)
        if (mode=="diagnostic" or identity["device_type"]=="cuda") and hasattr(kv,"quiesce"):
            kv.quiesce();kv.confirm_attention_execution()
            if mode=="diagnostic" and identity["device_type"]=="cuda":
                from .d3_operand_proof import finish_offsets
                finish_offsets(ticks)
        after=software_snapshot(rt)
    for row in rows:
        rid=row["request_id"];row["queue_seconds"]=dispatched[rid]-entered[rid] if rid in entered and rid in dispatched else None
    counts=sum(len(r["token_ids"]) for r in rows)
    ok=[r for r,s in zip(rows,req) if r["status"]=="finished" and len(r["token_ids"])==s["max_new_tokens"]]
    wall=max(r["end"] for r in rows)-min(r["start"] for r in rows)
    return {"requested":len(req),"completed":len(ok),"completion_rate":len(ok)/len(req),
      **({"executed_schedule":schedule} if bound_sdpa else {}),
      "output_tokens_from_completed_requests":sum(len(r["token_ids"]) for r in ok),
      "output_tokens_per_second_if_all_completed":counts/wall if len(ok)==len(req) and wall>0 else None,"requests":rows,"wall_seconds":max(r["end"] for r in rows)-min(r["start"] for r in rows),
      "offered_concurrency":len(req),"observed_http_concurrency":trace.peak,"ticks":ticks,"routes":routes,
      "work_owners":[dict(request_id=k,**v) for k,v in owner_work.items()],
      "route_counter":{"work_items":work_count[0],"phase_widths":[[*k,n] for k,n in work_widths.items()],"invalid":bad_count[0],"rows":[[*k,v] for k,v in tally.items()]},
      "cuda_events_completed":witnesses.completed_count() if witnesses is not None else 0,
      "resources":peaks.result,"pcie_link_observation":link.result,"ledger":h2d(before,after,vocab,counts,steps=work_count[0]),"service_cleanup_errors":list(svc.cleanup_errors)}
