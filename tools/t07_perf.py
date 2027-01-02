"""G5 same-workload prefetch controls. The timed loop calls the normal scheduler.

One untimed DMA/consumer capture, one ordinary warmup and three ordinary
repetitions per depth. Records emissions at the scheduler, not HTTP latency.
"""
from collections import Counter
from pathlib import Path
import time
import os

from . import practical_kineto as kineto, t07_ordinary as gate
from .practical_bench import read, save, sha
from .practical_device import require
from .t07_selection import digest

REPEATS=3
DEPTHS=(0,2)


def _entry(spec,depth):
    e=spec["entry"]
    return dict(e,limits=dict(e["limits"],prefetch_depth=depth))


def _dma(trace,pid,sizes,count):
    """Count each actual transformer H2D from CUPTI, independent of software bytes."""
    launches={}
    for e in trace["traceEvents"]:
        if kineto._copy(e):
            c=kineto._corr(e)
            kineto._host(e,pid)
            require(c not in launches,"ambiguous weight copy submission")
            launches[c]=e
    witnessed=[]
    for e in trace["traceEvents"]:
        if not kineto._h2d(e):continue
        n=e["args"]["bytes"]
        if n not in sizes:continue
        launch=launches.pop(kineto._corr(e),None)
        require(launch is not None and kineto.positive(n),"orphan or duplicate weight DMA")
        witnessed.append(dict(kineto._gpu(e,launch),nbytes=n))
    require(Counter(x["nbytes"] for x in witnessed)==Counter(sizes*count)
            and len({x["stream"] for x in witnessed})==1,"missing or unexpected weight DMA")
    return dict(commands=len(witnessed),bytes=sum(x["nbytes"] for x in witnessed),
                activity_sha256=digest(witnessed),physical_pcie_bytes=None)


def _summary(trial,plan,requests):
    targets={i:r["tokens"] for i,r in enumerate(requests,1)}
    times={i:[] for i in targets}
    elapsed=0
    phase={"prefill":0,"decode":0}
    for tick,record in zip(plan.steps,trial["steps"],strict=True):
        now=record["elapsed_ns"]
        require(type(now) is int and now>elapsed,"non-monotonic multi-request delivery")
        phase[tick.phase]+=now-elapsed
        elapsed=now
        expected=[[rid,targets[rid][idx]] for rid,idx in tick.selected]
        require(digest(record["emitted"])==digest(expected),"timing tokens differ from formal ordinary result")
        for rid,_ in expected:
            times[rid].append(now)
    require(all(len(t)==4 for t in times.values()),"missing ordinary emissions")
    return dict(ttft_ns=[t[0] for t in times.values()],tpot_ns=[(t[-1]-t[0])/(len(t)-1) for t in times.values()],
                tokens_per_second=sum(map(len,times.values()))*1e9/elapsed,
                work_ns=phase,elapsed_ns=elapsed)


def _check_trial(trial,plan,spec,pid,turn):
    gate.workers(trial["workers"],pid,spec)
    width=len(spec["requests"])
    for i,(step,tick) in enumerate(zip(trial["workers"],plan.steps,strict=True)):
        actual=[step[k] for k in ("phase","owners","starts","lengths")]
        expected=[tick.phase,[rid+turn*width for rid in tick.owners],tick.starts,tick.lengths]
        require(digest(actual)==digest(expected),"timed operator ownership or schedule changed")
    sizes=[sum(part[3] for part in group) for _,group in plan.units]
    require(trial["work"]==len(plan.steps) and trial["weight_bytes"]==sum(sizes)*len(plan.steps)
            and trial["commands"]==len(sizes)*len(plan.steps) and trial["profiled"] is (turn==0)
            and len(trial["transfers"])==(len(plan.steps) if turn==0 else 0),
            "incorrect timing work or profiler state")
    summary=_summary(trial,plan,spec["requests"])
    require(digest(trial["summary"])==digest(summary),"incorrect ordinary performance")
    return summary


def _verify_arm(folder,arm,spec,pid,depth):
    from .t06_gemm_proof import plan_for_case,plan_receipt,_transfers
    entry=_entry(spec,depth)
    require(digest(read(folder/"arm.json"))==digest(arm),"altered standalone performance arm")
    gate.verify_identity(arm["identity"],entry,spec["service"])
    plan=plan_for_case(entry,spec["case"],role="free-ordinary")
    require(arm["plan_sha256"]==digest(plan_receipt(plan)) and type(arm["depth"]) is int and arm["depth"]==depth and
            read(folder/"entry.json")==entry and sha(folder/"dma.json")==arm["trace_sha256"],
            "changed prefetch, frozen geometry or DMA trace")
    sizes=[sum(part[3] for part in group) for _,group in plan.units]
    raw=read(folder/"dma.json")
    props,=raw["deviceProperties"]
    require(kineto.natural(props["id"]) and props["id"]==0 and props["name"]==spec["card"]["device_name"]
            and kineto.positive(props["computeMajor"]) and kineto.natural(props["computeMinor"])
            and f'sm{props["computeMajor"]}{props["computeMinor"]}'==spec["card"]["sm"], "DMA device changed")
    dma=_dma(raw,pid,sizes,len(plan.steps))
    generations=set()
    for tick,ledger in zip(plan.steps,arm["probe"]["transfers"],strict=True):
        copies=[{k:e[k] for k in ("unit","slot","commands","payload_bytes")}|
                dict(fragments=[e["payload_bytes"]]) for e in ledger["entries"]]
        generations.add(_transfers(dict(transfers=ledger,weight_copies=copies),tick,plan))
    require(len(generations)==1 and len(arm["runs"])==REPEATS,"unbound runtime or repeat count")
    rows=[_check_trial(t,plan,spec,pid,i) for i,t in enumerate([arm["probe"],arm["warmup"],*arm["runs"]])]
    peaks=arm["peaks"]
    require(all(type(peaks[k]) is int and peaks[k]>0 for k in
               ("allocated","reserved","process_rss_hwm")) and peaks["reserved"]>=peaks["allocated"]>=max(sizes)
            and peaks["process_rss_hwm"]>=max(sizes),
            "missing or inconsistent measured peaks")
    return dict(dma=dma,measured=rows[2:],peaks=peaks,runtime=next(iter(generations))[0],
                trial_ns=sum(sample["elapsed_ns"] for sample in rows))


def verify_saved(panel,out,formal,binding):
    spec=gate.source(panel,formal,binding)
    row=read(out/"record.json")
    gate.verify_record(row,spec,"perf")
    require(set(row["arms"])==set(map(str,DEPTHS)),"missing prefetch control")
    runs={str(d):_verify_arm(out/str(d),row["arms"][str(d)],spec,row["pid"],d) for d in DEPTHS}
    a,b=runs["0"],runs["2"]
    require(a["dma"]["bytes"]==b["dma"]["bytes"] and a["runtime"]!=b["runtime"]
            and a["dma"]["activity_sha256"]!=b["dma"]["activity_sha256"]
            and a["trial_ns"]+b["trial_ns"]<=row["ended_ns"]-row["started_ns"],
            "impossible duration, different DMA payload or reused depth control")
    return gate.summary(out,row,scope="ordinary_scheduler_submit_to_emission",arms=runs)


def _trial(service,plan,spec,turn):
    from layer_streaming.chat import SamplingConfig
    from .t06_control import _idle
    import torch
    s=service.scheduler
    rt=s.model_runtime
    width=len(spec["requests"])
    base=width*turn
    start=_idle(service)
    before=rt.transfer_stats()
    steps=[]
    transfers=[]
    if not turn:rt.enable_transfer_capture(True)
    try:
        with torch.inference_mode(),s.precision_policy.window() as workers:
            t0=time.perf_counter_ns()
            for rid,r in enumerate(spec["requests"],base+1):
                s.submit(rid,r["prompt"],SamplingConfig(temperature=0,top_k=1,max_new_tokens=len(r["tokens"])),
                         eos_token_ids=())
            for tick in plan.steps:
                result=s.step()
                now=time.perf_counter_ns()-t0
                steps.append(dict(elapsed_ns=now,emitted=[[rid-base,t] for rid,t in result.items() if t is not None]))
                if not turn:
                    transfers.append(rt.transfer_stats()["last_work_item"])
            for rid in range(base+1,base+width+1):
                require(s.retire(rid)=="finished","ordinary request unfinished")
    finally:
        if not turn:rt.enable_transfer_capture(False)
    work=_idle(service)-start
    after=rt.transfer_stats()
    def delta(k):return after[k]-before[k]
    sample=dict(work=work,workers=workers,steps=steps,transfers=transfers,profiled=not turn,
                commands=delta("cumulative_completed_copy_commands"),
                weight_bytes=delta("cumulative_completed_copy_payload_bytes"))
    sample["summary"]=_summary(sample,plan,spec["requests"])
    _check_trial(sample,plan,spec,os.getpid(),turn)
    return sample


def _measure(service,identity,entry,spec,folder):
    import torch
    from .d3_capture import KinetoSegments
    from .t06_gemm_proof import plan_for_case,plan_receipt
    from layer_streaming.dense_fusion import current
    gate.verify_identity(identity,entry,spec["service"])
    plan=plan_for_case(entry,spec["case"],role="free-ordinary")
    require(current() is None or current().observer is None,"unexpected fusion observer")
    class Archive:
        root=folder
        def segment(self,segment):
            save(folder/"dma.json",dict(deviceProperties=segment["deviceProperties"],
                traceEvents=[e for e in segment["traceEvents"] if kineto._copy(e) or kineto._h2d(e)]))
    trace=KinetoSegments(Archive())
    trace.start()
    try:probe=_trial(service,plan,spec,0)
    finally:trace.stop()
    warmup=_trial(service,plan,spec,1)
    torch.cuda.reset_peak_memory_stats(0)
    runs=[_trial(service,plan,spec,i+2) for i in range(REPEATS)]
    peak=next(int(x.split()[1])*1024 for x in Path("/proc/self/status").read_text().splitlines()
              if x.startswith("VmHWM:"))
    return dict(identity=identity,depth=service.scheduler.model_runtime.prefetch_depth,
                plan_sha256=digest(plan_receipt(plan)),probe=probe,warmup=warmup,runs=runs,
                trace_sha256=sha(folder/"dma.json"),peaks=dict(process_rss_hwm=peak,
                allocated=torch.cuda.max_memory_allocated(0),reserved=torch.cuda.max_memory_reserved(0)))


def main():
    args,binding,spec=gate.parse("perf")
    from layer_streaming.entry_manifest import load_manifest,serve_manifest
    from .t07_campaign import authorized
    row=gate.record(spec,"perf")
    row["arms"]={}
    for d in DEPTHS:
        require(authorized(**vars(args),action="perf")[0]==binding,"changed performance grant")
        folder=args.out/str(d)
        folder.mkdir()
        entry=_entry(spec,d)
        save(folder/"entry.json",entry)
        arm=serve_manifest(load_manifest(folder/"entry.json"),
                           on_ready=lambda svc,i:_measure(svc,i,entry,spec,folder))
        save(folder/"arm.json",arm)
        _verify_arm(folder,arm,spec,row["pid"],d)
        row["arms"][str(d)]=arm
    gate.finish(args,binding,row,verify_saved)


if __name__=="__main__":
    main()
