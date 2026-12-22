"""Offline SASS identity or live W8A16 operator-only acceptance, never model qualification."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from layer_streaming.providers.cutlass.artifact import open_verified
from layer_streaming.providers.cutlass.provider import CutlassW8A16Provider
from layer_streaming.specs import WeightSpec, QuantizationSpec


def sample(m, group, dtype, scale_dtype):
    # Exactly representable scales separate quantization error from kernel error.
    n, k = 24, 128
    x = ((torch.arange(m*k, dtype=torch.int64).reshape(m,k)*3 % 13 - 6)/8).to(dtype)
    q = (torch.arange(n*k, dtype=torch.int64).reshape(n,k)*7 % 31 - 15).to(torch.int8)
    scales = ((torch.arange(n*(k//(group or k)), dtype=torch.int64).reshape(n,-1)%7+1)/32).to(scale_dtype)
    # Independent FP64 dequantization and GEMM. No call into provider/planner/dequantize.
    cols = torch.arange(k) // (group or k)
    ref = x.double() @ (q.double()*scales.double()[:,cols]).T
    return x,q,scales,ref


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True); p.add_argument("--out", required=True)
    p.add_argument("--cuda-device", type=int, default=None, help="explicit opt-in; without this only inspect bytes")
    a=p.parse_args(argv)
    out=Path(a.out)
    if out.exists(): raise FileExistsError(out)
    fd,_,r=open_verified(a.library)
    fd.close()
    result=dict(artifact=asdict(r), model_quality="NOT_RUN", gpu="NOT_RUN", rows=[])
    if a.cuda_device is not None:
        provider=CutlassW8A16Provider(a.library)
        device=torch.device("cuda",a.cuda_device)
        h=torch.cuda.get_device_properties(device)
        result.update(gpu="FAIL", device=str(device),sm=h.major*10+h.minor,
                      gpu_name=h.name, cuda=torch.version.cuda, torch=torch.__version__)
        for dt in (torch.bfloat16,torch.float16):
            for st in (torch.bfloat16,torch.float16):
                for group in (0,32,64,128):
                    for m in (1,2,7,16):
                        x,q,s,ref=sample(m,group,dt,st)
                        name=str(dt).split(".")[-1]
                        w=WeightSpec("proj",(24,128),(24,128),"int8",name,"attention_q",
                            QuantizationSpec(8,granularity="per_group" if group else "per_channel",
                                group_size=group or None,scale_dtype=str(st).split(".")[-1]))
                        reason=provider.unsupported_reason(w,m,sm=h.major*10+h.minor)
                        rec=dict(m=m,n=24,k=128,group=group,activation=str(dt),scale=str(st))
                        if group and m>1:
                            if not reason: raise RuntimeError("per-group M>1 was not refused")
                            rec.update(status="EXPECTED_REJECT",reason=reason)
                        else:
                            if reason: raise RuntimeError(reason)
                            y=provider.execute(x.to(device),q.to(device),
                                dict(weight_spec=w,scale=s.to(device)),None).cpu().double()
                            violations=int((~torch.isclose(y,ref,atol=.08,rtol=.04)).sum().item())
                            rec.update(max_abs=float((y-ref).abs().max()),violations=violations,
                                       status="PASS" if not violations else "FAIL")
                        result["rows"].append(rec)
        result["gpu"]="FAIL" if any(r["status"]=="FAIL" for r in result["rows"]) else "PASS_OPERATOR_ONLY"
    out.write_text(json.dumps(result,indent=2)+"\n")
    return int(result["gpu"]=="FAIL")

if __name__=="__main__":
    raise SystemExit(main())
