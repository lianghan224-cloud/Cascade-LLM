"""Live diagnostics only: pace admission at scheduler boundaries, never execute a model step twice."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from .native_varlen_evidence import owners, scenario, VARLEN_OP


class RouteSink:
    def __init__(self):
        self.events=[]
    def record(self, row):
        self.events.append(dict(row))
        return len(self.events)-1
    def transition(self, idx, status, error=None, unresolved_error=False):
        row=self.events[idx]
        if row["status"]!="submitted" or status!="completed" or error is not None or unresolved_error:
            raise ValueError("uncertain or repeated physical completion")
        row.update(status=status,unresolved_error=False)


def observe_transition(phase,request_ids,state,pump_gate,join_at,cancel_at):
    if phase=="decode":
        if state["mode"]=="await_join":
            state["mode"]="adding";pump_gate.clear();join_at.set()
        elif state["mode"]=="await_cancel" and (set(request_ids)&state["late_ids"]
                and set(request_ids)&state["initial_ids"] and state["victim"] in request_ids):
            state["mode"]="removing";pump_gate.clear();cancel_at.set()


def exercise_http(server,svc,spec,timeout,calls,responses,control,state,pump_gate,join_at,cancel_at):
    """Run real HTTP cohorts; gate only between scheduler ticks, outside its lock."""
    from tools.replay_validation_service import replay_one
    req,count=scenario(spec);mapping=owners(req)
    def wait(event):
        if not event.wait(timeout):raise TimeoutError("actual scheduled condition was not observed")
    url=f"http://127.0.0.1:{server.server_port}/v1/generate"
    futures={}
    def submit(pool,group,join=None):
        for rid,(cohort,j) in mapping.items():
            if cohort!=group or (join and req[j]["join"]!=join):continue
            futures[rid]=pool.submit(replay_one,url,{"id":j,"input_ids":req[j]["prompt"]},rid,seed=20261222,
                max_new_tokens=count,eos_ids=[],timeout=timeout,cancel_after_first=False)
            end=time.monotonic()+timeout
            while svc.last_request_id!=rid:
                if futures[rid].done():raise ValueError(f"failed HTTP admission {rid}: {futures[rid].result()['status']}")
                if time.monotonic()>=end:raise TimeoutError("HTTP request did not reach scheduler")
                time.sleep(.005)
            if group=="serial":responses[rid]=futures[rid].result(timeout)
    def finish():
        for rid,f in futures.items():responses[rid]=f.result(timeout)
        futures.clear()
    with ThreadPoolExecutor(max_workers=len(req)) as pool:
        try:
            submit(pool,"serial");finish()
            pump_gate.clear();submit(pool,"burst");pump_gate.set();finish()
            state["initial_ids"]={rid for rid,(g,j) in mapping.items() if g=="live" and req[j]["join"]=="initial"}
            state["late_ids"]={rid for rid,(g,j) in mapping.items() if g=="live" and req[j]["join"]=="late"}
            state["victim"]=next(rid for rid,(g,j) in mapping.items() if g=="live" and req[j]["cancel"])
            pump_gate.clear();state["mode"]="await_join";submit(pool,"live","initial");pump_gate.set()
            wait(join_at);control["join_before"]=len(calls);submit(pool,"live","late")
            state["mode"]="await_cancel";pump_gate.set();wait(cancel_at)
            control["cancel_before"]=len(calls);control["cancel_request_id"]=state["victim"]
            svc.cancel(state["victim"]) # No HTTP DELETE exists: use actual service cancellation, observe SSE terminal.
            state["mode"]="finished";pump_gate.set();finish()
        finally:pump_gate.set()


def capture(service_main, args, spec, timeout):
    import torch
    from contextlib import ExitStack
    from layer_streaming import batch_scheduler
    calls=[];raw={};responses={};control={};stats={};fail=[];threads=[];sink=RouteSink()
    pump_gate=threading.Event(); pump_gate.set()
    join_at=threading.Event();cancel_at=threading.Event(); state={"mode":"serial"}; records={}
    def listening(server,svc):
        kv=svc.scheduler.kv_runtime
        kv.enable_attention_route_events(sink)
        ticks=[];current={"tick":None}; generation_ids={}
        record=kv._metrics.record_attention_execution; original=batch_scheduler.run_batch_work_item; pump=svc.pump
        def observe(t): ticks.append(t.detach().to(dtype=torch.float32,device="cpu").clone())
        def receipts(**kw):
            f=kw.get("completion_fence");b=kw.get("native_phase_binding");key=getattr(f,"operation_id",None)
            if key is None or key in records or not isinstance(getattr(f,"cuda_event",None),torch.cuda.Event) or current["tick"] is None:
                raise ValueError("missing actual CUDA completion event, duplicate ID, or receipt outside scheduler step")
            record(**kw)
            records[key]={"work_item":current["tick"],"native_phase_binding":list(b),"cuda_event":True}
        def pace():
            if not pump_gate.wait(timeout):raise TimeoutError("admission barrier expired")
            return pump()
        def work(executor,runtime,request_ids,token_ids,positions):
            tick=len(calls);meta=executor.kv_cache.work_item_meta
            meta.check_live(executor.kv_cache.states);meta.check_positions(positions)
            if tuple(request_ids)!=meta.request_ids:raise ValueError("owner mapping differs at model entry")
            ticks.clear();current["tick"]=tick
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    out=original(executor,runtime,request_ids,token_ids,positions)
            finally:current["tick"]=None
            if len(ticks)!=1 or ticks[0].ndim!=3 or tuple(ticks[0].shape[:2])!=(1,len(request_ids)):
                raise ValueError("unmapped raw full-vocabulary output")
            for j,r in enumerate(request_ids): raw.setdefault(r,[]).append(ticks[0][0,j].clone())
            ops={e.key:e.count for e in prof.key_averages() if e.key==VARLEN_OP or e.key.startswith("aten::_scaled_dot_product_")}
            calls.append({"phase":meta.phase,"request_ids":list(meta.request_ids),"lengths":list(meta.query_lengths),
                          "input_ids":[list(row) for row in token_ids],"positions":[list(row) for row in positions],
                          "generations":[[generation_ids.setdefault(token,len(generation_ids)+1),version] for token,version in meta.generations],"aten_ops":ops})
            observe_transition(meta.phase,request_ids,state,pump_gate,join_at,cancel_at)
            return out
        def client():
            try:
                exercise_http(server,svc,spec,timeout,calls,responses,control,state,pump_gate,join_at,cancel_at)
                kv.quiesce();kv.confirm_attention_execution();stats.update(kv.profile_stats())
                for row in sink.events:
                    row.update(records.pop(row["completion_fence_id"]))
                if records or svc.cleanup_errors or stats["kv_pool_allocated_pages"] or stats["active_requests"]:
                    raise ValueError("unmatched completion or unreleased requests/KV")
            except BaseException as e:fail.append(f"{type(e).__name__}: {e}")
            finally:pump_gate.set();server.shutdown()
        stack.enter_context(patch.object(kv._metrics,"record_attention_execution",new=receipts))
        stack.enter_context(patch.object(svc,"pump",new=pace))
        stack.enter_context(patch.object(batch_scheduler,"run_batch_work_item",new=work))
        stack.enter_context(patch.object(svc.scheduler.executor,"logits_observer",observe))
        cleanup.append(svc.cleanup_errors)
        t=threading.Thread(target=client);threads.append(t);t.start()
    cleanup=[]
    with ExitStack() as stack:
        try:service_main(args,on_listening=listening)
        except BaseException as e:fail.append(f"{type(e).__name__}: {e}")
        finally:
            pump_gate.set()
            for t in threads:t.join(timeout)
    if any(t.is_alive() for t in threads) or len(cleanup)!=1 or any(cleanup):
        fail.append("incomplete HTTP teardown or service cleanup errors")
    return dict(calls=calls,raw=raw,responses=responses,events=sink.events,transitions=control,stats=stats,errors=fail)
