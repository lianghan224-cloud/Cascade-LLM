"""Offline original-checkpoint expert slice witness; CPU, not GPU acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors import safe_open
from layer_streaming.qwen4_text_weights import Qwen4TextTensorStore
from layer_streaming.qwen4_transfer import IndexedWeights, plan_transfer, P

def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();root=a.checkpoint
    cfg=json.loads((root/"config.json").read_text())
    wm=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    c=cfg["text_config"];E=c["num_experts"];M=c["moe_intermediate_size"]
    result=[];plan=plan_transfer(cfg)
    with Qwen4TextTensorStore(root,cfg) as store:
        ix=IndexedWeights(store,cfg)
        for lid,e in ((0,0),(c["num_hidden_layers"]//2,E//2),(c["num_hidden_layers"]-1,E-1)):
            actual=dict(ix.expert(lid,e))
            for role in ("gate","up","down"):
                key=P+f"layers.{lid}.mlp.experts."+("down_proj" if role=="down" else "gate_up_proj")
                # Independent reference path uses safetensors slice API, no bindings.
                start=M if role=="up" else 0
                end=start+(c["hidden_size"] if role=="down" else M)
                with safe_open(root/wm[key],framework="pt",device="cpu") as f:
                    sliced=f.get_slice(key)
                    expected=sliced[e:e+1,start:end,:].squeeze(0)
                    wrong=sliced[(e+1)%E:(e+1)%E+1,start:end,:].squeeze(0)
                    if not torch.equal(actual[role],expected) or torch.equal(actual[role],wrong):
                        raise ValueError(f"slice identity failure {lid}/{e}/{role}")
                result.append(dict(layer=lid,expert=e,role=role,sha256=digest(actual[role]),
                                   bytes=actual[role].numel()*actual[role].element_size(),
                                   independent_equal=True,wrong_expert_rejected=True))
        receipt=dict(mode="CPU_real_checkpoint_slices",index_sha256=hashlib.sha256(
            (root/"model.safetensors.index.json").read_bytes()).hexdigest(),metadata=store.audit,
            plan=plan.as_dict(),comparisons=result,gpu="NOT_RUN")
    with a.output.open("x") as fp: json.dump(receipt,fp,indent=2)
if __name__=="__main__": main()
