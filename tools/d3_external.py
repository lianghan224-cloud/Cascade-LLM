"""Independent HF/Accelerate B1 HTTP/SSE reference. Records errors/OOM and actual placement."""
import argparse
import hashlib
import os
import subprocess
import sys
import json
from pathlib import Path
import time
from .d3_benchmark import read,save
from .d3_capture import workload
from .d3_observe import digest

def bindings(model):
    # Bound parameters, not disk totals. Offload hooks must expose the exact backing view.
    import torch
    values=[]
    for name,t in sorted(model.named_parameters(remove_duplicate=False)):
        if t.device.type=="meta":
            owner,_,leaf=name.rpartition(".");hook=getattr(model.get_submodule(owner),"_hf_hook",None)
            mapping=getattr(hook,"weights_map",None)
            if mapping is None:raise ValueError("missing actual backing for "+name)
            t=mapping[leaf]
        if not t.is_contiguous():raise ValueError("noncontiguous actual parameter: "+name)
        buf=t.detach().reshape(-1).view(torch.uint8).cpu().numpy()
        values.append([name,hashlib.sha256(memoryview(buf)).hexdigest(),str(t.dtype),list(t.shape)])
    if not values:raise ValueError("empty external actual weights")
    return digest(values)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True);p.add_argument("--workload",required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--gpu-mib",type=int);p.add_argument("--host-mib",type=int);p.add_argument("--warmups",type=int,default=2)
    p.add_argument("--repeats",type=int,default=3);p.add_argument("--timeout",type=float,default=300);p.add_argument("--child",action="store_true",help=argparse.SUPPRESS);a=p.parse_args(argv)
    if a.output.exists():p.error("refuse to overwrite evidence")
    if not(a.warmups>=2 and a.repeats>=3):p.error("at least 2 warmups and 3 independent repeats")
    if a.mode=="cuda" and not(a.gpu_mib and a.host_mib and min(a.gpu_mib,a.host_mib)>0):p.error("specify GPU and host budgets")
    if not a.child:
        rounds=[]
        for i in range(a.repeats):
            path=a.output.with_name(a.output.name+".round-"+str(i)+".json")
            cmd=[sys.executable,"-m","tools.d3_external","--manifest",a.manifest,"--workload",a.workload,"--mode",a.mode,
                 "--warmups",str(a.warmups),"--timeout",str(a.timeout),"--child","--output",str(path)]
            if a.mode=="cuda":cmd+=["--gpu-mib",str(a.gpu_mib),"--host-mib",str(a.host_mib)]
            if path.exists():raise FileExistsError(path)
            proc=subprocess.run(cmd)
            if not path.exists():save(path,{"status":"failed","error":"child returned no receipt","exit_code":proc.returncode})
            rounds.append(read(path))
            if proc.returncode:break
        result=dict(rounds[0]);result.update(independent_process_ids=[r.get("pid_identity") for r in rounds],
            warmups=[t for r in rounds for t in r.get("warmups",[])],trials=[t for r in rounds for t in r.get("trials",[])])
        stable=("manifest_sha256","workload_sha256","device_mode","card","placement","torch","logical_content_sha256","gpu_budget_mib","host_budget_mib")
        if len(rounds)!=a.repeats or any(r.get("status")!="executed" or any(r.get(k)!=rounds[0].get(k) for k in stable) for r in rounds):
            result.update(status=rounds[-1].get("status","failed") if rounds[-1].get("status")!="executed" else "failed",
                          error=rounds[-1].get("error","different identities/incomplete repeats"))
        save(a.output,result);return int(result["status"]!="executed")
    spec=read(a.workload);rows=workload(spec);d={"schema":"cascade.d3.external.v1","implementation":"HF/Accelerate",
      "device_mode":a.mode,"manifest_sha256":digest(read(a.manifest)),"workload_sha256":digest(spec),"warmups":[],"trials":[],
      "comparison_status":"not_compared","scope":"http_sse_delivery_from_concurrent_clients","card":None,
      "pid_identity":Path("/proc/sys/kernel/random/boot_id").read_text().strip()+":"+str(os.getpid())+":"+Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19],
      "gpu_budget_mib":a.gpu_mib,"host_budget_mib":a.host_mib,"status":"failed"}
    try:
        import torch
        import transformers
        import accelerate
        from transformers import AutoModelForCausalLM
        from layer_streaming.entry_manifest import load_manifest
        # The manifest loader verifies its immutable checkpoint before either reference/model loads.
        m=load_manifest(a.manifest)
        raw=read(a.manifest);ck=Path(raw["checkpoint"])
        if not ck.is_absolute():ck=Path(a.manifest).resolve().parent/ck
        d.update(checkpoint_sha256=raw["checkpoint_sha256"],torch=str(torch.__version__),
                 transformers=transformers.__version__,accelerate=accelerate.__version__)
        opts={"torch_dtype":torch.bfloat16,"local_files_only":True,"trust_remote_code":False}
        if a.mode=="cuda":
            opts.update(device_map="auto",max_memory={0:f"{a.gpu_mib}MiB","cpu":f"{a.host_mib}MiB"})
            d["cuda_device_name"]=torch.cuda.get_device_name(0)
        start=time.perf_counter()
        model=AutoModelForCausalLM.from_pretrained(ck,**opts).eval()
        d["load_seconds"]=time.perf_counter()-start
        d["placement"]={k:str(v) for k,v in getattr(model,"hf_device_map",{"":"cpu"}).items()}
        if a.mode=="cuda" and not any(v in ("0","cuda","cuda:0") for v in d["placement"].values()):
            raise ValueError("Accelerate did not place any module on the requested GPU")
        try:d["logical_content_sha256"]=bindings(model)
        except (TypeError,RuntimeError,ValueError,KeyError) as e:d["weight_binding_error"]=str(e)
        if a.mode=="cuda":
            from .d3_observe import card_identity
            d["card"]=card_identity(torch.device("cuda:0"))
        from .d3_external_http import run_http
        d["warmups"],d["trials"]=run_http(model,"cuda:0" if a.mode=="cuda" else "cpu",rows,a.warmups,1,a.timeout)
        for group in ("warmups","trials"):
            for j,t in enumerate(d[group]):
                t.update(process_run_id=d["pid_identity"],measurement_kind=group,measurement_index=j)
        failed=[r for t in (d["warmups"]+d["trials"]) for r in t["requests"] if r["status"]!="finished"]
        if failed:raise ValueError("HTTP comparison failed: "+str(failed[0]["error"]))
        if len(d["trials"])!=1:raise ValueError("incomplete external repeats")
        d["status"]="executed"
    except Exception as e:
        d["error"]=type(e).__name__+": "+str(e)
        if "out of memory" in str(e).lower():d["status"]="oom"
    save(a.output,d);return int(d["status"]!="executed")

if __name__=="__main__":raise SystemExit(main())

