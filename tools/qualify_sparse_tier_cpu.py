"""Save operator traces and actual tiny-model quality; never asserts sparse == full HF."""
from pathlib import Path
import argparse
import json
import os


def strict_receipt(actual,ref,rows):
    """Separate the genuine CPU full-attention comparison from operator/collector exit status."""
    import torch
    if (actual.device.type!="cpu" or ref.device.type!="cpu" or actual.shape!=ref.shape
        or tuple(actual.shape)!=(96,97) or len(rows)!=96 or
        len({(r["id"],r["position"]) for r in rows})!=96 or not torch.isfinite(actual).all() or not torch.isfinite(ref).all()):
        raise ValueError("invalid sparse/full reference owner panel")
    close=torch.isclose(actual,ref,atol=.05,rtol=.05).all(dim=-1)
    greedy=actual.argmax(-1)==ref.argmax(-1)
    ordered=(actual.topk(10).indices==ref.topk(10).indices).all(dim=-1)
    stable=(torch.argsort(actual,dim=-1,descending=True,stable=True)[:,:10]==torch.argsort(ref,dim=-1,descending=True,stable=True)[:,:10]).all(dim=-1)
    gates={"allclose":close,"greedy":greedy,"ordered_top10":ordered,"stable_ordered_top10":stable}
    failures=[{"id":r["id"],"position":r["position"],"failed":[k for k,v in gates.items() if not v[i]]}
              for i,r in enumerate(rows) if not (close[i] and greedy[i] and ordered[i] and stable[i])]
    return dict(status="STRICT_FAIL" if failures else "STRICT_PASS_THIS_CPU_PANEL",
        scope="tiny CPU full-vocabulary last-position rows vs independently executed full HF; not production",
        real_gpu="NOT_RUN",production_qualified=False,rows=len(rows),
        passed={k:int(v.sum()) for k,v in gates.items()},failures=failures)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":p.error("requires CUDA_VISIBLE_DEVICES=-1")
    import torch
    torch.cuda.is_available=lambda:False
    torch.cuda.device_count=lambda:0
    def forbidden(*_,**__):raise RuntimeError("GPU access forbidden")
    torch.cuda._lazy_init=forbidden
    for key in ("_cuda_init","_cuda_getDeviceCount","_cuda_setDevice","_cuda_getDeviceProperties"):
        if hasattr(torch._C,key):setattr(torch._C,key,forbidden)
    torch.set_num_threads(1)
    from tests.test_sparse_tier_requests import witness
    from tests.test_sparse_tier_hf import compare
    from safetensors.torch import save_file
    args.out.mkdir(parents=True,exist_ok=False)
    for name in ("quest_headmean_research","rgkv_ragged_research"):
        op=witness(name)
        result,actual,ref=compare(name)
        result["full_hf_strict"]=strict_receipt(actual,ref,result["rows"])
        result["operator_success_is_model_acceptance"]=False
        (args.out/(name+"-operator.json")).write_text(json.dumps(op,indent=2))
        (args.out/(name+"-quality.json")).write_text(json.dumps(result,indent=2))
        save_file({"actual":actual,"reference":ref},args.out/(name+"-logits.safetensors"))

if __name__=="__main__": main()
