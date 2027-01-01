"""D1 fail-closed manifest soak. No CUDA path without --allow-cuda; CPU is diagnostic only."""
import argparse
import json
import hashlib
import subprocess
from pathlib import Path
import threading
import tempfile
import time
from unittest.mock import patch

from layer_streaming.resource_accounting import capture_dense_resources, require_empty, validate_soak
from .d3_capture import workload
from .d1_http_clients import clients
from layer_streaming.qualification_refill import InFlightRefill
from .d3_observe import runtime_id
from .d3_benchmark import source_hash


def _exercise(server,svc,spec,*,gpu,cycles,timeout,record,send_many,manifest=None,binding=None,short=False):
    from time import monotonic
    requests = workload(spec)
    if (len(requests)<2 or len({len(r["input_ids"]) for r in requests})<2
            or min(r["max_new_tokens"] for r in requests)<3):
        raise ValueError("D1 requires distinct prompt lengths, two requests and >=3 outputs each")
    sched=svc.scheduler
    if max(len(r["input_ids"])+r["max_new_tokens"] for r in requests)<=sched.kv_runtime.page_size+1:
        raise ValueError("workload cannot cross a KV page")
    if len(requests)+1>sched.recent.maxlen or len(requests)>sched.max_active or len(requests)>sched.max_queued:
        raise ValueError("workload exceeds active or queue capacity")
    if (str(sched.kv_runtime.device).split(":")[0]=="cuda")!=gpu:
        raise ValueError("soak device mismatch before probing")
    if gpu and not getattr(svc,"entry_identity",None):raise ValueError("missing bound release identity")
    identity=runtime_id(svc)
    root=Path(__file__).resolve().parents[1]
    def source_identity():
        try:
            ids=subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],cwd=root,text=True).splitlines()
            dirty=subprocess.check_output(["git","status","--porcelain"],cwd=root,text=True).splitlines()
        except (subprocess.CalledProcessError,OSError):ids=dirty=None
        if gpu and (not ids or dirty):raise ValueError("real-card soak requires a clean frozen checkout")
        files = [Path(__file__)]
        if gpu:
            files += [root/"tools"/name for name in (
                "soak_route_proof.py","practical_device.py","over_vram_qualification.py","d1_http_clients.py")]
        return {"git":ids,"dirty":dirty,"source_sha256":source_hash(),
                "driver_sha256":hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()}
    source=source_identity();entry=getattr(svc,"entry_identity",None)
    live=proof=None
    if gpu:
        from layer_streaming.resource_accounting import _LiveGPURun
        from .d3_observe import card_identity
        from .soak_route_proof import SoakRouteProof
        proof=SoakRouteProof(svc,manifest,identity,binding,record,timeout)
        live=_LiveGPURun(sched,entry,source,source_identity,card_identity,proof=proof)
    record({"event":"identity",**source,"runtime":identity,"entry":entry,"workload":spec})
    if sum(r["input_ids"]==requests[0]["input_ids"] for r in requests)!=1:
        raise ValueError("cancel victim needs a distinct prompt")
    from contextlib import ExitStack
    from layer_streaming import batch_scheduler as bs
    inflight=None
    submit,pump,admit,work=svc.submit,svc.pump,sched.admit,bs.run_batch_work_item
    def observed_submit(*args,**kw):
        with svc.lock:
            out=submit(*args,**kw)
            if inflight is not None:
                req=out[0] if isinstance(out,tuple) else out
                inflight.submitted(req.request_id)
            return out
    def arrival_paced_pump():
        # Shape arrivals outside the service lock. Never fabricate a token,
        # admission, completion or work-item size.
        deadline=monotonic()+timeout
        while True:
            with svc.lock:
                if inflight is None or svc._stop.is_set() or inflight.proof is not None:
                    return pump()
                gate=inflight.arrival_gate()
                if gate is None:
                    if svc.batch_demand_policy is None:
                        return pump()
                    # HTTP submission owns a queue before the handler grants
                    # pull credit. Wait for actual readers, including the new
                    # reader after cancellation. Never grant credit ourselves.
                    if inflight.victim is None:
                        waiting=set(inflight.initial)
                    else:
                        waiting=set(inflight.survivors()).intersection(inflight.at_cancel)
                        if not waiting:
                            raise ValueError("no live survivor waiting for replacement")
                        waiting.add(inflight.refill)
                    if waiting.issubset(svc._consumer_demand):
                        return pump()
            left=deadline-monotonic()
            if left<=0:
                raise TimeoutError("missing real HTTP arrival or stream credit for overlap")
            if gate is None:
                time.sleep(min(left,.002))
            else:
                gate.wait(left)
    def observed_admit(*args,**kw):
        ids=admit(*args,**kw)
        if inflight is not None:inflight.admitted(ids)
        return ids
    def completed_work(ex,rt,ids,tokens,positions):
        meta=getattr(ex.kv_cache,"work_item_meta",None)
        out=(proof.run(work,ex,rt,ids,tokens,positions) if proof else work(ex,rt,ids,tokens,positions))
        if inflight is not None:
            inflight.work_completed(ids,positions,getattr(meta,"phase","unspecified"))
        return out
    cancel_armed=threading.Event()
    enqueue=svc._enqueue
    def enqueue_and_cancel(rid,kind,value):
        # Inject a real service cancellation immediately after publishing the first
        # token. Do not rely on client read latency and do not fabricate a terminal.
        enqueue(rid,kind,value)
        if kind=="token" and cancel_armed.is_set():
            req=sched.requests.get(rid)
            if req is not None and req.status=="active" and tuple(req.prompt)==tuple(requests[0]["input_ids"]):
                cancel_armed.clear()
                svc.cancel(rid)
                inflight.cancelled(rid)
    def send(r):return send_many([r])[0]
    def drain():
        deadline=monotonic()+timeout
        while True:
            with svc.lock:
                if not svc.is_ready() or svc.cleanup_errors:
                    raise RuntimeError("unhealthy service or cleanup failure")
                s=live.capture() if gpu else capture_dense_resources(sched)
            if not any(s["ownership"].values()):break
            if gpu:live.discard(s)
            if monotonic()>deadline:raise TimeoutError("drain did not release resources: "+str(s["ownership"]))
            time.sleep(.01)
        require_empty(s,gpu=gpu);record({"event":"drain","snapshot":s});return s
    expected={}
    c=dict(submitted=0,finished=0,cancelled=0,failed=0,replacements=0,cross_page=0,mixed_lengths=0)
    proven={"cross_page":False,"mixed_lengths":False}
    step=sched.step
    def observed_step(*args,**kwargs):
        result=step(*args,**kwargs)
        with sched._lock:
            active=tuple(sched.active)
            if len(set(len(r.prompt) for r in active))>=2:proven["mixed_lengths"]=True
            if any(len(r.state.block_table.handles)>1 for r in active):proven["cross_page"]=True
            if live:live.observe_step()
        return result
    def wave(cut):
        nonlocal inflight
        with svc.lock:
            first=svc.last_request_id
            if cut:
                inflight=(live.begin_refill() if live and hasattr(live,"_counts") else
                          InFlightRefill(sched,len(requests)))
                cancel_armed.set()
        try:
            output=send_many(requests,refill=cut)
            with svc.lock:overlap=inflight.verify(output) if cut else None
        finally:
            with svc.lock:
                if inflight is not None:
                    inflight.originals_ready.set();inflight.refill_ready.set()
                inflight=None
        ids=[v["request_id"] for v in output]
        if None in ids or set(ids)!=set(range(first+1,first+len(ids)+1)):
            raise ValueError("missing, duplicated or unaccounted internal request ID")
        deadline=monotonic()+timeout
        while True:
            with sched._lock:terminal=dict(sched.recent)
            if all(rid in terminal for rid in ids):break
            if monotonic()>deadline:raise TimeoutError("missing scheduler retire evidence")
            time.sleep(.005)
        for i,v in enumerate(output):
            target=expected[v["sample_id"]];want="cancelled" if cut and i==0 else "finished"
            tokens=v["token_ids"]
            if (terminal[v["request_id"]]!=want or v["status"]!=want or not tokens or
                    (tokens!=target if want=="finished" else len(tokens)>=len(target) or tokens!=target[:len(tokens)])):
                raise ValueError("output owner, reference or terminal mismatch: "+str((i,v["status"],terminal[v["request_id"]],len(tokens))))
        if proof:proof.finish_wave(output,requests)
        if live and hasattr(live,"_counts"):live.accept_wave(output,cut)
        record({"event":"wave","cut":cut,"refill_evidence":overlap,"requests":[(v["sample_id"],v["request_id"],v["status"],v["token_ids"]) for v in output]})
        return len(output)
    # Keep the sampling history off the measured process heap. Reconstruct it
    # only AFTER the final RSS sample, including on real multi-hour runs.
    with tempfile.TemporaryFile(mode="w+",encoding="utf-8") as f:
        with ExitStack() as stack:
            for obj,name,fn in ((sched,"step",observed_step),(svc,"_enqueue",enqueue_and_cancel),
                                (svc,"submit",observed_submit),(svc,"pump",arrival_paced_pump),
                                (sched,"admit",observed_admit),(bs,"run_batch_work_item",completed_work)):
                stack.enter_context(patch.object(obj,name,new=fn))
            if proof:proof.install(stack)
            for r in requests:
                v=send(r)
                if v["status"]!="finished" or len(v["token_ids"])!=r["max_new_tokens"]:raise ValueError("serial reference incomplete")
                if proof:proof.finish_wave([v],[r])
                expected[r["id"]]=v["token_ids"]
            record({"event":"isolated_serial_reference","tokens":expected})
            # Warm both arms, and fill the fixed-size retirement/timing rings before
            # the first comparable drain. This depends only on declared capacities,
            # not on observed RSS or whether a run would pass the trend gate.
            history=max(sched.recent.maxlen,svc.completed_timings.maxlen)
            warm_count=0;warm_wave=0
            while (not short and warm_count<history) or warm_wave<2:
                warm_count+=wave(warm_wave%2==0);warm_wave+=1
            record({"event":"warmup_complete","requests":warm_count,"waves":warm_wave,"history_capacity":history})
            if live:live.begin_waves(expected,[r["id"] for r in requests],svc.last_request_id)
            proven.update(cross_page=False,mixed_lengths=False)
            first=drain();origin=last=first["time"];i=0
            def archive(s):
                f.write(json.dumps(s,allow_nan=False)+"\n")
            archive(first);del first
            while True:
                cut=i%2==0
                n=wave(cut)
                c["submitted"]+=n;c["finished"]+=n-int(cut);c["cancelled"]+=int(cut)
                c["replacements"]+=int(cut);i+=1
                for k in proven:c[k]=int(proven[k])
                done=(monotonic()-origin>=8*3600 and c["finished"]>=1000) if gpu else i>=cycles
                if short:
                    done = i == 2
                if done or (gpu and monotonic()-last>=3300) or (not gpu and i%100==0):
                    snap=drain();last=snap["time"];archive(snap);del snap
                if done:break
        f.seek(0);samples=[json.loads(line) for line in f]
    if short:
        from layer_streaming.resource_accounting import check_short_observation
        check_short_observation(samples,c,live)
        return {"status":"D1_SHORT_DIAGNOSTIC_ONLY","counters":c,"drains":samples}
    return {"status":validate_soak(samples,c,gpu=gpu,live_run=live),"counters":c,"drains":samples}


def exercise(server,svc,spec,*,gpu,cycles,timeout,record,manifest=None,binding=None,short=False):
    with clients(server.server_port,timeout) as send:
        return _exercise(server,svc,spec,gpu=gpu,cycles=cycles,timeout=timeout,record=record,send_many=send,
                         manifest=manifest,binding=binding,short=short)


def drive(start_service,spec,*,gpu=False,cycles=2,timeout=120,record=lambda x:None,manifest=None,short=False):
    binding=None
    if short:
        from layer_streaming.entry_manifest import SDPA
        if not gpu or getattr(manifest,"profile",None)!=SDPA or cycles!=2:
            raise ValueError("short diagnostic requires the explicit Native SDPA manifest")
    if gpu:
        from .soak_route_proof import authorize
        if manifest is None:raise ValueError("D1 CUDA requires a live manifest")
        binding=authorize(manifest)
    result=[]; errors=[]; threads=[]
    def ready(server,svc):
        def run():
            try:result.append(exercise(server,svc,spec,gpu=gpu,cycles=cycles,timeout=timeout,record=record,
                                       manifest=manifest,binding=binding,short=short))
            except BaseException as e:errors.append(e);record({"event":"failure","detail":repr(e)})
            finally:server.shutdown()
        t=threading.Thread(target=run);threads.append(t);t.start()
    start_service(ready)
    for t in threads:t.join(timeout)
    if errors:raise RuntimeError("D1 soak failed: "+str(errors[0])) from errors[0]
    if len(result)!=1 or any(t.is_alive() for t in threads):raise RuntimeError("service did not finish cleanly")
    return result[0]


def main(argv=None):
    from layer_streaming.entry_manifest import CPU,load_manifest,serve_manifest
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True);p.add_argument("--workload",required=True)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--allow-cuda",action="store_true")
    p.add_argument("--timeout",type=float,default=120);p.add_argument("--cpu-cycles",type=int,default=2)
    p.add_argument("--short-diagnostic",action="store_true",help="two measured waves, no soak qualification")
    a=p.parse_args(argv);m=load_manifest(a.manifest);gpu=m.profile!=CPU
    if gpu and not a.allow_cuda:p.error("CUDA manifest requires explicit --allow-cuda")
    if gpu and a.cpu_cycles!=2 or a.cpu_cycles<2 or a.timeout<=0:p.error("invalid soak bounds")
    with a.output.open("x",encoding="utf8") as f:
        def save(x):
            f.write(json.dumps(x,allow_nan=False)+"\n");f.flush()
        result=drive(lambda cb:serve_manifest(m,on_listening=cb),json.loads(Path(a.workload).read_text()),
                     gpu=gpu,cycles=a.cpu_cycles,timeout=a.timeout,record=save,manifest=m,short=a.short_diagnostic)
        save({"event":"finished",**result})


if __name__=="__main__":main()
