"""Make a reproducible 4- or 40-layer text test fixture (NOT a real 35B model)."""
import argparse
import hashlib
import json
import re
from pathlib import Path

PIN = "0a43fc910c88c8761276cb09a8127961a1a621f1e698a890ba714f163e7f436f"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--layers",type=int,choices=(4,40),required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    from safetensors.torch import load_file,save_file
    src=a.fixture/"model.safetensors"
    if hashlib.sha256(src.read_bytes()).hexdigest()!=PIN:
        raise ValueError("source must be pinned tiny-random/qwen4-moe weights")
    if hashlib.sha256((a.fixture/"config.json").read_bytes()).hexdigest()!="d864ee062748b00ce306055bacb6abb1f9eee2d4d2d47e44cd2493c27b621c81":
        raise ValueError("pinned fixture config changed")
    cfg=json.loads((a.fixture/"config.json").read_text())
    tc=cfg["text_config"]
    if tc["layer_types"][:4]!=["linear_attention"]*3+["indexed_attention"] or tc["ple_layer_ids"]!=[2]:
        raise ValueError("unexpected tiny fixture")
    tc["layer_types"]=tc["layer_types"][:4]*(a.layers//4)
    tc["num_hidden_layers"]=a.layers
    # Use an explicitly synthetic 512-entry vocabulary for cheap full-vocab runs.
    tc.update(vocab_size=512,bos_token_id=510,eos_token_id=511)
    weights=load_file(str(src),device="cpu")
    out={}
    for key,v in weights.items():
        m=re.match(r"(model\.language_model\.layers\.)(\d+)(\..*)",key)
        if m:
            j=int(m[2])
            if j>=4:continue
            for i in range(j,a.layers,4):
                if i!=j and ".ple." in m[3]:continue
                out[m[1]+str(i)+m[3]]=v.clone()
        elif key in ("lm_head.weight","model.language_model.embed_tokens.weight"):
            out[key]=v[:512].clone()
        else:
            out[key]=v
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"config.json").write_text(json.dumps(cfg,indent=2))
    save_file(out,str(a.out/"model.safetensors"),metadata={"format":"pt"})
    info={"source_revision":"63b032856688b3841b0d968ef6ff6a2fab6c48dc","source_sha256":PIN,
          "layers":a.layers,"kind":"synthetic cut or repeated transformer blocks","vocab_size":512,
          "fixed_ids_only":True,"config_sha256":hashlib.sha256((a.out/"config.json").read_bytes()).hexdigest(),
          "weights_sha256":hashlib.sha256((a.out/"model.safetensors").read_bytes()).hexdigest()}
    (a.out/"fixture_identity.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info))


if __name__=="__main__":
    main()
