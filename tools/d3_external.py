"""Independent HF/Accelerate B1 HTTP/SSE reference. Records errors/OOM and actual placement."""
import argparse
import copy
import json
from pathlib import Path
import time
from .d3_benchmark import read,save
from .d3_capture import workload
from .d3_observe import digest

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True);p.add_argument("--workload",required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--mode",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--gpu-mib",type=int);p.add_argument("--host-mib",type=int);p.add_argument("--warmups",type=int,default=2)
    p.add_argument("--repeats",type=int,default=3);p.add_argument("--timeout",type=float,default=300);a=p.parse_args(argv)
    if a.output.exists():p.error("refuse to overwrite evidence")
    if not(a.warmups>=2 and a.repeats>=3):p.error("at least 2 warmups and 3 independent repeats")
    if a.mode=="cuda" and not(a.gpu_mib and a.host_mib and min(a.gpu_mib,a.host_mib)>0):p.error("specify GPU and host budgets")
    spec=read(a.workload);rows=workload(spec);d={"schema":"cascade.d3.external.v1","implementation":"HF/Accelerate",
      "device_mode":a.mode,"manifest_sha256":digest(read(a.manifest)),"workload_sha256":digest(spec),"warmups":[],"trials":[],
      "comparison_status":"not_compared","scope":"same real HTTP/SSE burst; HF model admission serial; compare raw tokens/card/placement first",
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
        from .d3_external_http import run_http
        d["warmups"],d["trials"]=run_http(model,"cuda:0" if a.mode=="cuda" else "cpu",rows,a.warmups,a.repeats,a.timeout)
        failed=[r for t in (d["warmups"]+d["trials"]) for r in t["requests"] if r["status"]!="finished"]
        if failed:raise ValueError("HTTP comparison failed: "+str(failed[0]["error"]))
        if len(d["trials"])!=a.repeats:raise ValueError("incomplete external repeats")
        d["status"]="executed"
    except Exception as e:
        d["error"]=type(e).__name__+": "+str(e)
        if "out of memory" in str(e).lower():d["status"]="oom"
    save(a.output,d);return int(d["status"]!="executed")

if __name__=="__main__":raise SystemExit(main())

