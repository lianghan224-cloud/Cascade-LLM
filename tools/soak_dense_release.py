"""D1 fail-closed manifest soak. No CUDA path without --allow-cuda; CPU is diagnostic only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import subprocess
from pathlib import Path
import threading
import time
from unittest.mock import patch

from layer_streaming.resource_accounting import capture_dense_resources, require_empty, validate_soak
from .d3_capture import workload, post
from .d3_observe import runtime_id
from .d3_benchmark import source_hash


def exercise(server,svc,spec,*,gpu,cycles,timeout,record):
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
    try:
        git=subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],cwd=root,text=True).splitlines()
        dirty=subprocess.check_output(["git","status","--porcelain"],cwd=root,text=True).splitlines()
    except (subprocess.CalledProcessError,OSError):
        git,dirty=None,None
    if gpu and (not git or dirty or identity["device_type"]!="cuda" or not identity["card"]):
        raise ValueError("real CUDA qualification requires a clean frozen checkout and device identity")
    record({"event":"identity","git":git,"dirty":dirty,
            "soak_driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"runtime":identity,"entry":getattr(svc,"entry_identity",None),"source_sha256":source_hash(),"workload":spec})
    url=f"http://127.0.0.1:{server.server_port}/v1/generate"
    if sum(r["input_ids"]==requests[0]["input_ids"] for r in requests)!=1:
        raise ValueError("cancel victim needs a distinct prompt")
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
    def send(r,barrier=None):
        return post(url,r,barrier or threading.Barrier(1),timeout)
    def drain():
        deadline=monotonic()+timeout
        while True:
            with svc.lock:
                if not svc.is_ready() or svc.cleanup_errors:
                    raise RuntimeError("unhealthy service or cleanup failure")
                s=capture_dense_resources(sched,sample_card=gpu)
            if not any(s["ownership"].values()):break
            if monotonic()>deadline:raise TimeoutError("drain did not release resources: "+str(s["ownership"]))
            time.sleep(.01)
        require_empty(s,gpu=gpu);record({"event":"drain","snapshot":s});return s
    expected={}
    for r in requests:
        v=send(r)
        if v["status"]!="finished" or len(v["token_ids"])!=r["max_new_tokens"]:raise ValueError("serial reference incomplete")
        expected[r["id"]]=v["token_ids"]
    record({"event":"isolated_serial_reference","tokens":expected})
    c=dict(submitted=0,finished=0,cancelled=0,failed=0,replacements=0,cross_page=0,mixed_lengths=0)
    proven={"cross_page":False,"mixed_lengths":False}
    step=sched.step
    def observed_step(*args,**kwargs):
        result=step(*args,**kwargs)
        with sched._lock:
            active=tuple(sched.active)
            if len(set(len(r.prompt) for r in active))>=2:proven["mixed_lengths"]=True
            if any(len(r.state.block_table.handles)>1 for r in active):proven["cross_page"]=True
        return result
    def wave(pool,cut):
        with svc.lock:first=svc.last_request_id
        barrier=threading.Barrier(len(requests))
        if cut:cancel_armed.set()
        futures=[pool.submit(send,r,barrier) for r in requests]
        output=[f.result(timeout*2) for f in futures]
        if cut:
            # A new request through the actual endpoint after the cancellation,
            # not a synthetic release or direct page allocation.
            output.append(send(requests[0]))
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
        record({"event":"wave","cut":cut,"requests":[(v["sample_id"],v["request_id"],v["status"],v["token_ids"]) for v in output]})
        return len(output)
    with patch.object(sched,"step",new=observed_step), patch.object(svc,"_enqueue",new=enqueue_and_cancel), ThreadPoolExecutor(max_workers=len(requests)) as pool:
        wave(pool,True);wave(pool,False)
        proven.update(cross_page=False,mixed_lengths=False)
        samples=[drain()];origin=samples[0]["time"];i=0
        while True:
            cut=i%2==0
            n=wave(pool,cut)
            c["submitted"]+=n;c["finished"]+=n-int(cut);c["cancelled"]+=int(cut)
            c["replacements"]+=int(cut);i+=1
            for k in proven:c[k]=int(proven[k])
            done=(monotonic()-origin>=8*3600 and c["finished"]>=1000) if gpu else i>=cycles
            if done or (gpu and monotonic()-samples[-1]["time"]>=3600) or (not gpu and i%100==0):
                samples.append(drain())
            if done:break
    return {"status":validate_soak(samples,c,gpu=gpu),"counters":c,"drains":samples}


def drive(start_service,spec,*,gpu=False,cycles=2,timeout=120,record=lambda x:None):
    result=[]; errors=[]; threads=[]
    def ready(server,svc):
        def run():
            try:result.append(exercise(server,svc,spec,gpu=gpu,cycles=cycles,timeout=timeout,record=record))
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
    a=p.parse_args(argv);m=load_manifest(a.manifest);gpu=m.profile!=CPU
    if gpu and not a.allow_cuda:p.error("CUDA manifest requires explicit --allow-cuda")
    if gpu and a.cpu_cycles!=2 or a.cpu_cycles<2 or a.timeout<=0:p.error("invalid soak bounds")
    with a.output.open("x",encoding="utf8") as f:
        def save(x):
            f.write(json.dumps(x,allow_nan=False)+"\n");f.flush()
        result=drive(lambda cb:serve_manifest(m,on_listening=cb),json.loads(Path(a.workload).read_text()),
                     gpu=gpu,cycles=a.cpu_cycles,timeout=a.timeout,record=save)
        save({"event":"finished",**result})


if __name__=="__main__":main()
