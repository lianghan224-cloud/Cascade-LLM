"""Prepare immutable tiny BF16 HF input rows in a CPU-only Transformers environment."""
import argparse
import hashlib
import json
import torch
from pathlib import Path
from safetensors.torch import save_file


def corpus():
    a=list(range(1,19)); b=[4,5]; c=[1,7,9]
    return [a,b,b+[8],a+[6],c,a+[6,10]]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",choices=["llama","qwen3"],required=True)
    p.add_argument("--layers",type=int,choices=(2,3),required=True)
    a=p.parse_args()
    if torch.version.cuda is not None: p.error("requires CPU-only torch")
    import transformers
    if a.model=="qwen3":
        from transformers import Qwen3ForCausalLM as Model, Qwen3Config as Config
    else:
        from transformers import LlamaForCausalLM as Model, LlamaConfig as Config
    torch.set_num_threads(1); torch.random.default_generator.manual_seed(224)
    meta=dict(model_type=a.model,hidden_size=24,intermediate_size=48,head_dim=8,num_attention_heads=3,
              num_key_value_heads=1,num_hidden_layers=a.layers,vocab_size=64,max_position_embeddings=256,
              tie_word_embeddings=False,attention_dropout=0.,rms_norm_eps=1e-6,rope_theta=10000.,
              attention_bias=False,mlp_bias=False,hidden_act="silu",rope_scaling=None,torch_dtype="bfloat16")
    cfg=Config(**meta); cfg._attn_implementation="eager"
    net=Model(cfg).to(torch.bfloat16).eval()
    a.out.mkdir(parents=True,exist_ok=False)
    with torch.no_grad():
        rows=torch.stack([net(torch.tensor([tokens]),use_cache=False).logits[0,-1,:].float() for tokens in corpus()])
    save_file(net.state_dict(),a.out/"weights.safetensors")
    save_file({"rows":rows},a.out/"reference.safetensors")
    (a.out/"config.json").write_text(json.dumps(meta,sort_keys=True))
    hashes={k:hashlib.sha256((a.out/k).read_bytes()).hexdigest() for k in ("config.json","weights.safetensors","reference.safetensors")}
    (a.out/"receipt.json").write_text(json.dumps(dict(torch=str(torch.__version__),hf=transformers.__version__,
        model=a.model,layers=a.layers,seed=224,dtype="BF16",provider="eager/cpu",tokens=corpus(),sha256=hashes),indent=2))

if __name__=="__main__": main()
