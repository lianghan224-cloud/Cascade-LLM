"""Run a selected CPU comparison. Never enters the CUDA launcher."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from .practical_device import require
from .practical_launch import digest,load,save
from .t07_scenes import ROLES
from .t07_selection import ARMS
from .t08_plan import evaluation_width, workload


def invoke(module, *args, timeout):
    options = ["-IB"] if sys.flags.isolated else ["-B"]
    subprocess.run([sys.executable,*options,"-m","tools."+module,*map(str,args)],
                   timeout=timeout,check=True)


def reference(path,case,out):
    # No candidate directory or tensors are provided to the reference process.
    import torch
    from transformers import AutoModelForCausalLM
    from .release_d2_capture import hf_capture
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa",trust_remote_code=False).eval()
    raw=hf_capture(model,load(case),"cpu")
    with out.open("xb") as f:
        torch.save(raw,f)


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["hf","compare"])
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--case",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,default="D")
    p.add_argument("--layers",nargs="+",type=int)
    p.add_argument("--seconds",type=int,default=120)
    p.add_argument("--roles",nargs="+",choices=ROLES,default=ROLES)
    return p.parse_args()


def main():
    import torch
    require(torch.version.cuda is None and torch.version.hip is None and
            os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU-only PyTorch and masked device required")
    args=arguments()
    root=args.checkpoint.resolve(strict=True)
    case=load(args.case)
    cfg=load(root/"config.json")
    from .release_d2_evidence import case_check
    from .t08_model import TOKEN_FILES, prepare, validate_trajectories
    width=evaluation_width(cfg)
    rows=case_check(case,cfg["vocab_size"])
    if any((root/name).exists() for name in TOKEN_FILES):
        teacher=any(not role.startswith("free") for role in args.roles)
        validate_trajectories(root,prepare(root),[(rows,teacher)])
    out=args.out.absolute()
    if args.action=="hf":
        return reference(root,args.case,out)
    require(args.layers and len(args.layers)>1 and all(x>0 for x in args.layers)
            and sum(args.layers)==cfg["num_hidden_layers"],"nonempty pipeline stages required")
    require(len(set(args.roles))==len(args.roles),"duplicate roles")
    out.mkdir(mode=0o700,parents=True)
    identity={p.name:digest(p) for p in root.iterdir()
              if p.name=="config.json" or p.name.endswith((".safetensors",".index.json"))}
    save(out/"inputs.json",dict(files=identity,case=digest(args.case),arm=args.arm,
                                layers=args.layers,roles=list(args.roles),qualification=False))
    invoke("t08_cpu","hf","--checkpoint",root,"--case",args.case,"--out",out/"hf.pt","--roles",*args.roles,timeout=args.seconds)
    from .practical_score import check_reference
    from .t08_physical import verify
    from .t08_score import compare,extract,score
    hf=torch.load(out/"hf.pt",map_location="cpu",weights_only=True)
    vocab=cfg["vocab_size"]
    check_reference(hf,{r["id"]:r for r in case["requests"]},vocab)
    captures={"single":{},"pp":{}}
    linear,attention=ARMS[args.arm]
    for role in args.roles:
        body,_=workload(case,role)
        for label,layers in (("single",[sum(args.layers)]),("pp",args.layers)):
            folder=out/label/role
            folder.parent.mkdir(exist_ok=True)
            spec=dict(body,layer_counts=layers,output=str(folder),checkpoint=str(root),max_inflight=1,
                      device="cpu",top_k=width,timeout_seconds=args.seconds,capture_activations=True,
                      options=dict(requestwise_linear=linear=="requestwise",attention_mode=attention,
                                   dense_compute_mode=linear if linear!="requestwise" else None))
            name=out/f"{label}-{role}.json"
            save(name,spec)
            invoke("t08_worker","--spec",name,timeout=args.seconds+30)
            require(load(folder/"result.json")["drained"] is True,"undrained rank")
            save(folder/"physical.json",verify(folder,spec))
            captures[label][role]=extract(folder,case,role,layers,vocab)
    require(identity=={name:digest(root/name) for name in identity} and
            load(out/"inputs.json")["case"]==digest(args.case),"changed inputs")
    a,b=captures["single"],captures["pp"]
    from .t08_score import score_roles
    summary=score_roles(case,hf,a,b,exact=True)
    if set(args.roles)!=set(ROLES):
        summary["entry_scope"]="CPU_DIAGNOSTIC_SUBSET"
    save(out/"score.json",summary)
    require(summary["passed"],"CPU discrepancy, preserve score and observations")


if __name__=="__main__":
    main()
