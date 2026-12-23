"""Save operator traces and actual tiny-model quality; never asserts sparse == full HF."""
from pathlib import Path
import argparse
import json
import os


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
        (args.out/(name+"-operator.json")).write_text(json.dumps(op,indent=2))
        (args.out/(name+"-quality.json")).write_text(json.dumps(result,indent=2))
        save_file({"actual":actual,"reference":ref},args.out/(name+"-logits.safetensors"))

if __name__=="__main__": main()
