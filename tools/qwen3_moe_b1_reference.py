"""Pinned independent HF CPU exporter and offline G2 replay. No remote code/downloads."""
import argparse
import json
from pathlib import Path

from tools.qwen3_moe_artifacts import checkpoint_identity, compare


def export(checkpoint, output, prompt, forced, host_limit):
    import torch
    import transformers
    from safetensors.torch import save_file
    from transformers import Qwen3MoeForCausalLM, Qwen3MoeConfig
    if transformers.__version__ != "5.27.0":
        raise RuntimeError("independent reference requires the pinned transformers 5.27.0")
    c=Qwen3MoeConfig.from_pretrained(checkpoint,local_files_only=True)
    if (json.loads((checkpoint/"config.json").read_text()).get("model_type")!="qwen3_moe"
            or not prompt or any(type(x)!=int or not 0<=x<c.vocab_size for x in prompt+forced)
            or len(prompt)+len(forced)>c.max_position_embeddings):
        raise ValueError("reference config or tokens rejected")
    idx=checkpoint/"model.safetensors.index.json"
    names=set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
    if any(Path(n).name!=n for n in names): raise ValueError("invalid shard path")
    sz=sum((checkpoint/n).stat().st_size for n in names)
    # Shard conversion/full weight clone may coexist with live parameters.
    need=3*sz+(512<<20)+len(prompt)*c.vocab_size*8
    if need>host_limit: raise ValueError(f"reference CPU model budget inadequate: need >= {need} bytes")
    identity=checkpoint_identity(checkpoint)
    torch.manual_seed(20261221)
    model=Qwen3MoeForCausalLM.from_pretrained(checkpoint,local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation="eager",device_map=None).eval()
    if any(p.device.type!="cpu" for p in model.parameters()): raise RuntimeError("expected CPU-only HF reference")
    output.mkdir(parents=True,exist_ok=False)
    rows={}
    def collect(key,value):
        if key in rows: raise ValueError("duplicate stage: "+key)
        rows[key]=value.detach().reshape(-1,value.shape[-1]).contiguous().clone()
    for i,l in enumerate(model.model.layers):
        l.self_attn.register_forward_hook(lambda m,a,o,i=i:collect(f"{i}.attention",o[0]))
        l.mlp.register_forward_hook(lambda m,a,o,i=i:collect(f"{i}.experts",o))
        def gate(m,a,o,i=i):
            collect(f"{i}.ids",o[2]); collect(f"{i}.weights",o[1])
        l.mlp.gate.register_forward_hook(gate)
    with torch.inference_mode():
        cache=None
        for step,ids in enumerate([prompt]+[[x] for x in forced]):
            rows.clear()
            out=model(torch.tensor([ids]),past_key_values=cache,use_cache=True)
            cache=out.past_key_values
            collect("logits",out.logits[0].float())
            save_file(rows,str(output/f"step-{step:03}.safetensors"))
    if checkpoint_identity(checkpoint)!=identity: raise RuntimeError("checkpoint changed during export")
    inv=model.model.rotary_emb.inv_freq
    (output/"completed.json").write_text(json.dumps(dict(checkpoint_sha256=identity,
        inputs={"prompt":prompt,"forced":forced},rows=len(prompt)+len(forced),steps=1+len(forced),
        layers=len(model.model.layers),vocab_size=c.vocab_size,backend="HF CPU eager",
        torch=torch.__version__,transformers=transformers.__version__,seed=20261221,
        dtype="BF16",rope_inv_freq_dtype=str(inv.dtype),rope_inv_freq_device=str(inv.device),
        checkpoint_loader="from_pretrained", tokenizer_usage="fixed input IDs, no template"),indent=2))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="task",required=True)
    e=sub.add_parser("export");e.add_argument("--checkpoint",type=Path,required=True)
    e.add_argument("--output",type=Path,required=True);e.add_argument("--tokens",type=int,nargs="+",required=True)
    e.add_argument("--forced",type=int,nargs="*",default=[]);e.add_argument("--host-budget-gib",type=float,required=True)
    v=sub.add_parser("compare");v.add_argument("--reference",type=Path,required=True)
    v.add_argument("--observed",type=Path,required=True)
    a=p.parse_args(argv)
    if a.task=="compare": print(json.dumps(compare(a.reference,a.observed),indent=2))
    else: export(a.checkpoint,a.output,a.tokens,a.forced,int(a.host_budget_gib*(1<<30)))

if __name__=="__main__": main()
