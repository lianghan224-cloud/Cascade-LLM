"""Qwen3 CPU sensitivity witness: real checkpoint config, synthetic Q/K and one ULP.
Does not read an historical Q/K trace and cannot assign the original failure's cause.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


OFFICIAL_CONFIG_SHA256 = "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30"


def witness(config_bytes,expected_sha):
    h=hashlib.sha256(config_bytes).hexdigest()
    if h!=expected_sha:
        raise ValueError("Qwen3 config digest mismatch")
    cfg=json.loads(config_bytes)
    if (cfg.get("model_type")!="qwen3" or cfg.get("head_dim")!=128 or
        cfg.get("rope_theta")!=1000000 or cfg.get("rope_scaling") is not None):
        raise ValueError("witness requires Qwen3-8B default RoPE geometry")
    d=cfg["head_dim"]
    inv=1.0/(cfg["rope_theta"]**(torch.arange(0,d,2,device="cpu").float()/d))
    alt=inv.clone()
    alt[18]=torch.nextafter(inv[18],torch.zeros_like(inv[18]))
    pos=torch.arange(2048,device="cpu").unsqueeze(-1).float()
    def coeff(v):
        theta=pos*v
        theta=torch.cat([theta,theta],-1)
        return theta.cos().bfloat16(),theta.sin().bfloat16()
    c,s=coeff(inv)
    cc,ss=coeff(alt)
    # No model payload nor HF attention. Nontrivial Q/K independently seeded on CPU.
    g=torch.Generator(device="cpu").manual_seed(202)
    def apply(x,c,s):
        a,b=x.chunk(2,dim=-1)
        return x*c+torch.cat((-b,a),dim=-1)*s
    results={}
    for name,heads in (("q",4),("k",2)):
        x=torch.randn((heads,len(pos),d),generator=g,device="cpu").bfloat16()
        ref=apply(x,c,s); changed=apply(x,cc,ss); mask=ref!=changed
        results[name]={"shape":list(x.shape),"unequal":int(mask.sum()),
                       "first_diff":torch.nonzero(mask)[0].tolist() if mask.any() else None}
    indices=((c!=cc)|(s!=ss)).any(-1).nonzero().flatten().tolist()
    return {"scope":("REAL_CONFIG_SYNTHETIC_PROJECTIONS" if h==OFFICIAL_CONFIG_SHA256
                     else "SYNTHETIC_CONFIG_AND_PROJECTIONS"),"historical_raw":"BLOCKED_FIXTURE",
            "config_sha256":h,"torch":torch.__version__,"seed":202,"origin":"synthetic single-ULP at index 18",
            "original_bits":hex(inv.view(torch.int32)[18].item()),
            "perturbed_bits":hex(alt.view(torch.int32)[18].item()),"changed_coefficient_positions":indices,
            "activations":results,"gpu":"NOT_RUN"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--config-sha256",required=True)
    args=p.parse_args()
    print(json.dumps(witness(args.config.read_bytes(),args.config_sha256),indent=2))
