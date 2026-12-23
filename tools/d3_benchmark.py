"""D3 frozen workload runner. No CUDA probe on import/CPU. 'suite' starts fresh processes per arm/pair."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid
from .d3_capture import burst,workload
from .d3_observe import digest,runtime_id
from .d3_score import score,historical,validate_trial

def source_hash():
    root=Path(__file__).resolve().parents[1]
    paths=[p for p in (root/"layer_streaming").rglob("*") if p.suffix in (".py",".cu",".cuh",".c",".cc",".cpp",".h",".hpp")]+list((root/"tools").glob("d3_*.py"))
    for directory in ("csrc","kernels","cuda"):
        if (root/directory).exists():paths+=list((root/directory).rglob("*.cu"))+list((root/directory).rglob("*.cpp"))
    return digest([(p.relative_to(root).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(paths)])

def read(p):return json.loads(Path(p).read_text())
def save(p,data):
    with Path(p).open("x", encoding="utf-8") as f:json.dump(data,f,indent=2,allow_nan=False);f.write("\n")

def measure(start_service,manifest,spec,arm,mode,pair,warmups,timeout,*,allow_cuda=False):
    workload(spec)
    if arm not in {"sequential","batch"} or mode not in {"timing","diagnostic"} or warmups<2:
        raise ValueError("invalid arm/mode or insufficient warmups")
    payload={"schema":"cascade.d3.receipt.v1","status":"failed","arm":arm,"mode":mode,"repeat_id":str(pair),
             "process_run_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip()+":"+str(os.getpid())+":"+Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19],"workload":spec,"warmups":[],"identity":None}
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
    if a.action=="run":
        from layer_streaming.entry_manifest import load_manifest,serve_manifest
        m=load_manifest(a.manifest)
        if a.output.exists():p.error("refuse to overwrite raw evidence")
        data=measure(lambda cb:serve_manifest(m,host="127.0.0.1",port=0,on_listening=cb),cfg,spec,
             a.arm,a.mode,a.repeat_id,a.warmups,a.timeout,allow_cuda=a.allow_cuda)
        data["workload_file_sha256"]=wire_sha256;save(a.output,data);return int(data["status"]!="ok")
    if a.repeats<3:p.error("at least three independent pairs required")
    a.output.mkdir(parents=True,exist_ok=False);paths=[]
    for mode,count in (("diagnostic",1),("timing",a.repeats)):
        for i in range(count):
            for arm in (("sequential","batch") if i%2==0 else ("batch","sequential")):
                path=a.output/f"{mode}-{i}-{arm}.json";paths.append(str(path))
                cmd=[sys.executable,"-m","tools.d3_benchmark","run","--manifest",a.manifest,"--workload",a.workload,
                  "--arm",arm,"--mode",mode,"--repeat-id",str(i),"--warmups",str(a.warmups),"--timeout",str(a.timeout),"--output",str(path)]
                if a.allow_cuda:cmd.append("--allow-cuda")
                with (a.output/(path.stem+".log")).open("x") as log:
                    proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
                if not path.exists():save(path,{"schema":"cascade.d3.receipt.v1","status":"failed","error":"process failed before receipt",
                    "exit_code":proc.returncode,"log":path.with_suffix(".log").name})
                if proc.returncode:
                    save(a.output/"assessment.json",{"status":"incomparable_or_failed","failed_arm":path.name,"exit_code":proc.returncode})
                    return 1 # retain failed evidence; no further OOM/invalid attempts
    return main(["score",*paths,"--output",str(a.output/"assessment.json"),*(["--historical",str(a.historical)] if a.historical else [])])

if __name__=="__main__":raise SystemExit(main())
