"""Free greedy, real loopback HTTP; pace only between work items to freeze joins and cancellations."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import threading
import time
from unittest.mock import patch
from .release_d2_capture import ActualCapture,run_scheduler
from .release_d2_evidence import case_check,demand

def live_free(server,svc,case,timeout,*,cuda,selected_only=False,diagnostic=None):
    import torch
    from .replay_validation_service import replay_one
    rs=case_check(case);cap=ActualCapture(svc.scheduler,rs,cuda=cuda,selected_only=selected_only,
                                        diagnostic=diagnostic);future={};terminal={}; tick=0
    limit=sum(len(r["prompt_ids"])+len(r["forced_ids"])+2 for r in rs)+max(r.get("admit_tick",0) for r in rs)
    with ExitStack() as stack,torch.inference_mode():
        # HTTP submit still owns admission; disable its autonomous pump in this isolated process only.
        stack.enter_context(patch.object(svc,"_start_background",new=lambda:None))
        cap.attach(stack)
        pool=ThreadPoolExecutor(max_workers=len(rs))
        try:
            for tick in range(limit+1):
                cap.tick=tick
                for i,r in enumerate(rs,1):
                    if r.get("admit_tick",0)==tick:
                        url=f"http://127.0.0.1:{server.server_port}/v1/generate"
                        future[i]=pool.submit(replay_one,url,{"id":r["id"],"input_ids":r["prompt_ids"]},i,
                            seed=0,max_new_tokens=len(r["forced_ids"])+1,eos_ids=[],timeout=timeout,cancel_after_first=False,strict=True)
                        end=time.monotonic()+timeout
                        while svc.last_request_id!=i:
                            demand(not future[i].done() and time.monotonic()<end,"HTTP admission failed/timed out");time.sleep(.002)
                    if r.get("cancel_tick")==tick:
                        demand(svc.scheduler.requests[i].status=="active","cancel must interrupt active request");svc.cancel(i)
                s=svc.scheduler
                if len(future)==len(rs) and not s.active and not s.queued:break
                before=len(cap.calls);end=time.monotonic()+timeout
                while len(cap.calls)==before:
                    # Wait for all live HTTP consumers' first/next demand credits if service enforces them.
                    with svc.lock:
                        if svc.batch_demand_policy is None and not svc.pull_delivery: ready=True
                        else:
                            live={k for k,req in s.requests.items() if req.status in ("active","queued")}
                            ready=bool(live) and live<=set(svc._consumer_demand)
                    if ready:svc.pump()
                    if len(cap.calls)==before:
                        demand(time.monotonic()<end and not svc.cleanup_errors,"HTTP pump stalled");time.sleep(.002)
                demand(len(cap.calls)==before+1,"one work item per committed tick")
                with svc.lock:
                    cap.calls[-1]["remaining"] = [x.request_id for x in s.active]
            else:raise RuntimeError("free trajectory exceeded budget")
            for i,r in enumerate(rs,1):
                v=future[i].result(timeout)
                demand(v["request_id"]==i and v["sample_id"]==r["id"],"HTTP owner mismatch")
                if diagnostic is not None:
                    diagnostic.deliveries(r["id"], v)
                terminal[r["id"]]={"tokens":v["token_ids"],"status":v["status"]}
            return cap.finalize(terminal)
        finally:
            # Do not strand HTTP reader threads when a negative gate fails.
            for req in list(svc.scheduler.requests.values()):
                if req.status in ("active","queued"):
                    svc.cancel(req.request_id)
            pool.shutdown(wait=True,cancel_futures=True)

def service_capture(service_main,args,case,arm,timeout=300,*,selected_only=False,observe=None,diagnostic=None):
    errors=[];threads=[];outputs=[]
    def listening(server,svc):
        def run():
            try:
                with diagnostic.session() if diagnostic is not None else nullcontext():
                    if arm=="free":result=live_free(server,svc,case,timeout,cuda=True,selected_only=selected_only,
                                                    diagnostic=diagnostic)
                    else:result=run_scheduler(svc.scheduler,case,arm,cuda=True,selected_only=selected_only,
                                              diagnostic=diagnostic)
                demand(not svc.cleanup_errors,"service cleanup errors")
                result["entry_identity"]=getattr(svc,"entry_identity",None)
                if observe is not None:
                    result["runtime_observation"]=observe(svc)
                outputs.append(result)
            except BaseException as e:errors.append(e)
            finally:server.shutdown()
        t=threading.Thread(target=run);threads.append(t);t.start()
    try:service_main(args,on_listening=listening)
    finally:
        for t in threads:t.join(timeout)
    if errors:raise RuntimeError("qualification capture failed") from errors[0]
    demand(len(outputs)==1 and len(threads)==1 and not threads[0].is_alive(),"incomplete service teardown")
    return outputs[0]
