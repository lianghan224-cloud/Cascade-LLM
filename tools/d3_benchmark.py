"""D3 frozen workload runner. No CUDA probe on import/CPU. 'suite' starts fresh processes per arm/pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from .d3_capture import burst,workload
from .d3_observe import digest,runtime_id
from .d3_score import score,historical,validate_trial

def source_hash():
    root=Path(__file__).resolve().parents[1]
    paths=[p for p in (root/"layer_streaming").rglob("*") if p.suffix in (".py",".cu",".cuh",".c",".cc",".cpp",".h",".hpp")]+list((root/"tools").glob("d3_*.py"))
    paths.extend(root/"tools"/(x+".py") for x in ("serve_native_varlen_research","serve_gloo_pp_cpu",
        "native_varlen_http_capture","native_varlen_evidence","release_d2_routes","over_vram_qualification",
        "practical_device","replay_validation_service","practical_monitor","qualify_generic_decode"))
    for directory in ("csrc","kernels","cuda"):
        if (root/directory).exists():paths+=list((root/directory).rglob("*.cu"))+list((root/directory).rglob("*.cpp"))
    return digest([(p.relative_to(root).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(paths)])

def read(p):return json.loads(Path(p).read_text())
def save(p,data):
    with Path(p).open("x", encoding="utf-8") as f:json.dump(data,f,indent=2,allow_nan=False);f.write("\n")

def bind_sdpa(svc,ident,entry,binding):
    """Before warmup, join the actual loaded store and driver with the admitted entry."""
    import torch
    from .d3_observe import loaded_weights
    from .d3_score import card_source_identity,require
    from .over_vram_qualification import weight_inventory
    from .practical_device import active
    from .qualify_generic_decode import gpu_driver_id
    scheduler=svc.scheduler;kv=scheduler.kv_runtime;plan=kv.attention_backend.plan
    store=scheduler.model_runtime.store
    require(active(os.environ)==binding and torch.cuda.device_count()==1 and
            str(kv.device)==str(scheduler.model_runtime.device)=="cuda:0",
            "SDPA authorization or device changed")
    plan.check_device(kv.device)
    kv.attention_backend.verify_runtime_writer(kv)
    require(entry.identity(store.plan,scheduler,scheduler.executor.config)==ident["entry_identity"]
            and list(plan.geometry)==ident["attention_geometry"] and kv.layer_count==ident["layer_count"]
            and kv.dispatcher.provider_name==plan.provider==entry.profile=="native_practical_sdpa"
            and scheduler._schedule.capability.execution==plan.execution,
            "SDPA service differs from the frozen manifest")
    proof={k:binding[k] for k in ("session_id","node","mode","policy_sha256","sm","name","pci","uuid")}
    proof.update(scope="SHARED",driver=gpu_driver_id(),visible_count=torch.cuda.device_count())
    ident["device_authorization"]=proof
    ident["weight_inventory"]=weight_inventory(entry.checkpoint,entry=ident["entry_identity"])
    # Physical checkpoint names can differ from the canonical executor roles.
    if store.plan.source_names:
        ident["source_weights"]=loaded_weights((store.plan.source_name(k),store.view(k)) for k in store.plan.weights)
    card_source_identity(ident)

def measure(start_service,manifest,spec,arm,mode,pair,warmups,timeout,*,allow_cuda=False,binding=None,entry=None):
    workload(spec)
    if arm not in {"sequential","batch"} or mode not in {"timing","diagnostic"} or warmups<2:
        raise ValueError("invalid arm/mode or insufficient warmups")
    payload={"schema":"cascade.d3.receipt.v1","status":"failed","arm":arm,"mode":mode,"repeat_id":str(pair),
             "process_run_id":process_run_id(os.getpid()),"workload":spec,"warmups":[],"identity":None}
    if allow_cuda and (binding is not None or os.environ.get("CASCADE_DEVICE_BINDING")):
        payload["scope"]="SHARED"
    threads=[];calls=[]
    def listen(server,svc):
        if calls:raise RuntimeError("multiple service instances in a single arm")
        calls.append(1)
        import torch
        if torch.device(svc.scheduler.model_runtime.device).type=="cuda" and not allow_cuda:
            raise ValueError("not authorized for CUDA")
        ident=runtime_id(svc);ident["manifest_sha256"]=digest(manifest);ident["source_sha256"]=source_hash()
        ident["entry_identity"]=getattr(svc,"entry_identity",None)
        ident["layer_count"]=int(svc.scheduler.executor.config.num_hidden_layers)
        if ident["device_type"]=="cuda":
            kv=svc.scheduler.kv_runtime
            ident["attention_geometry"]=[int(getattr(kv,k)) for k in ("num_query_heads","num_kv_heads","head_dim")]
            cfg=svc.scheduler.executor.config
            ident["linear_geometry"]=[int(cfg.hidden_size),int(cfg.intermediate_size)]
        if binding is not None:
            bind_sdpa(svc,ident,entry,binding)
        rt=svc.scheduler.model_runtime
        # Stable loaded placement only; live high-water counters never enter the pairing identity.
        report=rt.stats() if callable(getattr(rt,"stats",None)) else {}
        ident["placement"]={k:report.get(k) for k in ("resident_bytes","resident_transformer_weight_bytes",
             "streamed_transformer_weight_bytes","device_transfer_slots_bytes","device_dequant_workspaces_bytes","weight_gpu_bytes")}
        payload["after_load"]={"host_process_lifetime_peak_bytes":__import__("resource").getrusage(0).ru_maxrss*1024,
                         "scope":"from process start through service readiness; excludes later inference"}
        if ident["device_type"]=="cuda":
            payload["after_load"].update(cuda_process_allocated_peak_bytes=torch.cuda.max_memory_allocated(rt.device),
                                         cuda_process_reserved_peak_bytes=torch.cuda.max_memory_reserved(rt.device))
        ident["thread_env"]={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","CUBLAS_WORKSPACE_CONFIG")}
        ident["torch_num_threads"]=torch.get_num_threads()
        payload["identity"]=ident
        gitroot=Path(__file__).resolve().parents[1]
        try:payload["git_provenance"]=subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],cwd=gitroot,text=True,stderr=subprocess.DEVNULL).splitlines()
        except (OSError,subprocess.CalledProcessError):payload["git_provenance"]=None
        if mode=="diagnostic" and ident["device_type"]=="cuda":
            from tools.native_varlen_http_capture import RouteSink
            svc.scheduler.kv_runtime.enable_attention_route_events(RouteSink())
        def clients():
            try:
                for _ in range(warmups):
                    payload["warmups"].append(burst(server,svc,spec,arm,"timing",ident,timeout))
                    validate_trial(payload["warmups"][-1],spec["requests"])
                payload["trial"]=burst(server,svc,spec,arm,mode,ident,timeout)
                validate_trial(payload["trial"],spec["requests"])
                if binding is not None:
                    from .practical_device import active
                    if active(os.environ)!=binding:raise ValueError("device authorization changed during trial")
                payload["status"]="ok"
            except Exception as e:payload.update(status="failed",error=type(e).__name__+": "+str(e))
            finally:server.shutdown()
        t=threading.Thread(target=clients);threads.append(t);t.start()
    try:
        start_service(listen)
        for t in threads:t.join()
        if not calls:raise ValueError("service never ready")
    except Exception as e:payload.update(status="failed",error=type(e).__name__+": "+str(e))
    return payload

def process_run_id(pid):
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    return f"{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}:{pid}:{stat}"


def planned_arms(repeats):
    for mode,count in (("diagnostic",1),("timing",repeats)):
        for i in range(count):
            for arm in (("sequential","batch") if i%2==0 else ("batch","sequential")):
                yield mode,str(i),arm


def arm_command(path,manifest,work,mode,pair,arm,*,gpu,warmups,timeout):
    return [sys.executable,"-m","tools.d3_benchmark","run","--manifest",str(manifest),
            "--workload",str(work),"--arm",arm,"--mode",mode,"--repeat-id",pair,
            "--warmups",str(warmups),"--timeout",str(float(timeout)),"--output",str(path),
            *(["--allow-cuda"] if gpu else [])]


def run_suite(args):
    """Observe each real child before waiting, leaving the first failure on disk."""
    from .practical_bench import sha
    args.output.mkdir(parents=True,exist_ok=False)
    paths = []
    with (args.output/"processes.jsonl").open("x") as stream:
        for mode,pair,arm in planned_arms(args.repeats):
            path=args.output/f"{mode}-{pair}-{arm}.json"
            paths.append(str(path))
            log=path.with_suffix(".log")
            cmd=arm_command(path,args.manifest,args.workload,mode,pair,arm,gpu=args.allow_cuda,
                            warmups=args.warmups,timeout=args.timeout)
            with log.open("xb") as dest:
                start=time.time()
                with subprocess.Popen(cmd,stdout=dest,stderr=subprocess.STDOUT) as proc:
                    actor=process_run_id(proc.pid)
                    rc=proc.wait()
                end=time.time()
            if not path.exists():
                save(path,{"schema":"cascade.d3.receipt.v1","status":"failed",
                     "error":"process failed before receipt","exit_code":rc,"log":log.name})
            row=dict(mode=mode,repeat_id=pair,arm=arm,pid=proc.pid,root=os.getpid(),exit_code=rc,
                     argv=cmd,start=start,end=end,process_run_id=actor,log_sha256=sha(log),
                     raw_sha256=sha(path),binding_file=os.environ.get("CASCADE_DEVICE_BINDING") if args.allow_cuda else None)
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            stream.flush()
            if rc or read(path).get("status")!="ok":
                save(args.output/"assessment.json",{"status":"incomparable_or_failed",
                     "failed_arm":path.name,"exit_code":rc})
                return 1
    return main(["score",*paths,"--output",str(args.output/"assessment.json"),
                 *(["--historical",str(args.historical)] if args.historical else [])])


def verify_suite(folder, suite_path, binding):
    """Recompute the fixed release matrix. CPU loopback passes its own manifest, never a device."""
    from .practical_bench import sha, require
    from .practical_monitor import supervised
    gpu = binding is not None
    rows = [json.loads(line) for line in (folder/"processes.jsonl").read_text().splitlines()]
    work = folder.parent/"workload.json"
    args = list(planned_arms(3))
    require(len(rows)==len(args),"incomplete D3 launch record")
    manifest = Path(rows[0]["argv"][5])
    if gpu:
        require(manifest == suite_path/folder.parent.parent.name/"dynamic"/"entry.json",
                "unexpected D3 release manifest")
    else:
        require(manifest == suite_path and read(manifest)["profile"]=="cpu_dense_reference",
                "CPU verification requires a CPU manifest")
    version = subprocess.check_output(["git","rev-parse","HEAD","HEAD^{tree}"],
                                      cwd=Path(__file__).resolve().parents[1],text=True).splitlines() if gpu else None
    source = source_hash()
    raw = []
    previous = 0
    pids = set()
    for step,row in zip(args,rows,strict=True):
        mode,pair,arm=step
        path = folder/f"{mode}-{pair}-{arm}.json"
        cmd = arm_command(path,manifest,work,*step,gpu=gpu,warmups=2,timeout=1200)
        require((row["mode"],row["repeat_id"],row["arm"])==step and row["argv"]==cmd
                and row["exit_code"]==0 and type(row["pid"]) is int and row["pid"]>0
                and row["pid"] not in pids and previous<=row["start"]<row["end"]
                and row["root"]==rows[0]["root"] and row["binding_file"]==rows[0]["binding_file"]
                and row["log_sha256"]==sha(path.with_suffix(".log")) and row["raw_sha256"]==sha(path),
                "changed D3 process order, arguments, output or log")
        previous=row["end"]
        pids.add(row["pid"])
        data=read(path)
        actor=data["process_run_id"].split(":")
        require(len(actor)==3 and actor[1]==str(row["pid"]) and actor[2].isdecimal()
                and row["process_run_id"]==data["process_run_id"] and len(data["warmups"])==2
                and (data["mode"],data["repeat_id"],data["arm"])==step
                and data["identity"]["source_sha256"]==source
                and data["identity"]["manifest_sha256"]==digest(read(manifest))
                and data["workload_file_sha256"]==sha(work) and data["workload"]==read(work)
                and (not gpu or data["git_provenance"]==version),"foreign D3 process or input")
        for trial in [*data["warmups"],data["trial"]]:
            validate_trial(trial,data["workload"]["requests"],require_summary=True)
        raw.append(data)
    result=score(raw)
    result["regression"]=historical(result,None)
    require(result["device_type"]==("cuda" if gpu else "cpu"),"D3 device mismatch")
    if gpu:
        receipt=Path(rows[0]["binding_file"])
        require(receipt.name=="binding.json","wrong binding reference")
        launch,_=supervised(receipt.parent,"d3",binding,result["identity"]["card"],actors=rows)
        require(launch["pid"]==rows[0]["root"],"D3 parent does not match launcher")
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="action",required=True)
    for k in ("suite","run"):
        s=subs.add_parser(k);s.add_argument("--manifest",required=True);s.add_argument("--workload",required=True)
        s.add_argument("--warmups",type=int,default=2);s.add_argument("--timeout",type=float,default=300)
        s.add_argument("--allow-cuda",action="store_true");s.add_argument("--output",required=True,type=Path)
        if k=="run":
            s.add_argument("--arm",choices=("sequential","batch"),required=True);s.add_argument("--mode",choices=("timing","diagnostic"),required=True)
            s.add_argument("--repeat-id",required=True)
        else:s.add_argument("--repeats",type=int,default=3);s.add_argument("--historical",type=Path)
    sc=subs.add_parser("score");sc.add_argument("receipts",type=Path,nargs="+");sc.add_argument("--historical",type=Path)
    sc.add_argument("--over-vram-checkpoint",type=Path,help="Offline BF16 tensor payload and physical card size qualification")
    sc.add_argument("--output",required=True,type=Path);sc.add_argument("--external",type=Path)
    a=p.parse_args(argv)
    if a.action=="score":
        try:
            records=[read(f) for f in a.receipts]
            r=score(records,over_vram_checkpoint=a.over_vram_checkpoint)
            if a.external:
                from .d3_external_score import compare
                r["external"]=compare(records,read(a.external))
            r["regression"]=historical(r,read(a.historical) if a.historical else None)
        except (ValueError,KeyError,TypeError,IndexError) as e:
            r={"status":"incomparable_or_failed","reason":str(e),"hardware_speedup_claim":False,"observed":[]}
            for path in a.receipts:
                raw=read(path);t=raw.get("trial",{});r["observed"].append({"file":path.name,"trial_status":raw.get("status"),
                    "requested":t.get("requested"),"completed":t.get("completed"),"completion_rate":t.get("completion_rate"),
                    "error":raw.get("error")})
        save(a.output,r);return int("reason" in r or (a.over_vram_checkpoint is not None and not r.get("over_vram_qualification",{}).get("claim")))
    cfg=read(a.manifest);spec=read(a.workload);workload(spec);wire_sha256=hashlib.sha256(Path(a.workload).read_bytes()).hexdigest()
    if cfg.get("profile")!="cpu_dense_reference" and not a.allow_cuda:
        p.error("non-CPU profile is disabled without --allow-cuda")
    if a.warmups<2 or a.timeout<=0:p.error("need at least 2 warmups, positive timeout")
    binding=None
    if cfg.get("profile")=="native_practical_sdpa":
        from .practical_device import active,visible_identity
        binding=active(os.environ)
        if binding["sm"]!=cfg["native"]["sm"]:p.error("SDPA manifest and allocated target differ")
        if a.action=="run":visible_identity(binding)
    if a.action=="run":
        from layer_streaming.entry_manifest import load_manifest,serve_manifest
        m=load_manifest(a.manifest)
        if m.profile!=cfg["profile"] or m.sha256!=cfg["checkpoint_sha256"] or read(a.manifest)!=cfg:
            p.error("execution manifest changed during admission")
        if a.output.exists():p.error("refuse to overwrite raw evidence")
        data=measure(lambda cb:serve_manifest(m,host="127.0.0.1",port=0,on_listening=cb),cfg,spec,
             a.arm,a.mode,a.repeat_id,a.warmups,a.timeout,allow_cuda=a.allow_cuda,binding=binding,entry=m)
        data["workload_file_sha256"]=wire_sha256;save(a.output,data);return int(data["status"]!="ok")
    if a.repeats<3:p.error("at least three independent pairs required")
    return run_suite(a)

if __name__=="__main__":raise SystemExit(main())
