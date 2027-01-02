"""Offline two-interpreter oracle. Export with transformers==5.27.0, verify with the project's runtime.

  python -m tests.qwen3_moe_oracle export EMPTY_DIR
  python -m tests.qwen3_moe_oracle verify SAME_DIR
"""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

PROMPTS = ([3, 7, 11], [5, 15, 2, 6, 9])
CONT = ([13, 19], [17, 23])


def export(root, loader):
    import transformers
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    if transformers.__version__ != "5.27.0":
        raise RuntimeError("pinned independent HF version: 5.27.0")
    root.mkdir(exist_ok=False)
    torch.manual_seed(20261221)
    cfg = dict(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"],
               hidden_size=32, head_dim=16, num_attention_heads=4, num_key_value_heads=2,
               intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=2,
               num_experts=8, num_experts_per_tok=3, norm_topk_prob=True, mlp_only_layers=[],
               decoder_sparse_step=1, vocab_size=97, max_position_embeddings=64,
               hidden_act="silu", rope_theta=1000000., rope_scaling=None,
               attention_bias=False, rms_norm_eps=1e-6, torch_dtype="bfloat16",
               tie_word_embeddings=False, sliding_window=None, use_sliding_window=False)
    c = Qwen3MoeConfig(**cfg)
    c._attn_implementation = "eager"
    model = Qwen3MoeForCausalLM(c).to(torch.bfloat16).eval()
    if loader == "checkpoint":
        # Match real loading: non-persistent RoPE inv_freq is constructed by HF
        # from the config, not cast to BF16 along with a seeded FP32 model.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=root.parent) as directory:
            model.save_pretrained(directory)
            model = Qwen3MoeForCausalLM.from_pretrained(
                directory, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager").eval()
    # Native HF parameter layout is packed in this reference version. Convert
    # only our seeded tiny fixture to the supported public split-expert layout.
    params = {}
    for k,v in model.state_dict().items():
        if k.endswith(".experts.gate_up_proj"):
            for i,x in enumerate(v):
                for name,p in zip(("gate_proj", "up_proj"), x.chunk(2, dim=0)):
                    params[k.rsplit(".",1)[0]+f".{i}.{name}.weight"] = p.clone()
        elif k.endswith(".experts.down_proj"):
            for i,x in enumerate(v):
                params[k.rsplit(".",1)[0]+f".{i}.down_proj.weight"] = x.clone()
        else:
            params[k] = v.contiguous()
    save_file(params, str(root/"model.safetensors"))
    (root/"config.json").write_text(json.dumps(cfg))
    ref = {}
    key = ""
    def save(name,x):
        ref[key+name] = x.detach().cpu().clone().contiguous()
    for i,l in enumerate(model.model.layers):
        l.self_attn.register_forward_hook(lambda m,a,o,i=i: save(f".{i}.attention",o[0][0]))
        l.mlp.register_forward_hook(lambda m,a,o,i=i: save(f".{i}.experts",o[0]))
        def gate(m,a,o,i=i):
            save(f".{i}.ids",o[2]); save(f".{i}.weights",o[1])
        l.mlp.gate.register_forward_hook(gate)
    with torch.inference_mode():
        for r, prompt in enumerate(PROMPTS):
            cache = None
            for t,ids in enumerate((prompt, *([x] for x in CONT[r]))):
                key = f"{r}.{t}"
                out = model(torch.tensor([ids]),past_key_values=cache,use_cache=True)
                cache = out.past_key_values
                save(".logits",out.logits[0].float())
    save_file(ref, str(root/"oracle.safetensors"))
    print(json.dumps({"torch":torch.__version__,"transformers":transformers.__version__,
                      "loader":loader,"inv_freq_dtype":str(model.model.rotary_emb.inv_freq.dtype),
                      "seed":20261221,"keys":len(ref),"attention":"eager","device":"cpu","dtype":"bf16"}))


def verify(root, provider):
    from layer_streaming.moe.research import TinyQwen3MoeReference
    ref = load_file(str(root/"oracle.safetensors"))
    stats = {}
    first = []
    def compare(group,x,y,*,location):
        if x.shape != y.shape or not x.numel():
            raise ValueError(f"missing output row or shape mismatch at {location} {group}: {x.shape} vs {y.shape}")
        s = stats.setdefault(group, {"values":0,"max_abs":0.,"violations":0,"different":0})
        s["rows"] = s.get("rows",0) + x.shape[0]
        a,b = x.float(),y.float()
        d = (a-b).abs()
        s["values"] += a.numel()
        s["different"] += (a!=b).sum().item()
        s["max_abs"] = max(s["max_abs"], d.max().item())
        s["violations"] += (~torch.isfinite(a) | ~torch.isfinite(b) | (d > .05 + .05*b.abs())).sum().item()
        bad = ~torch.isfinite(a) | ~torch.isfinite(b) | (d > .05 + .05*b.abs())
        if group == "b2_vs_b1" or group.endswith(".ids"):
            # Compare original bytes as well as numeric equality for frozen B1 witnesses.
            bytes_changed = x.dtype != y.dtype or not torch.equal(
                x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
            if bytes_changed:
                s["bit_mismatches"] = s.get("bit_mismatches",0) + 1
                bad |= a!=b
        if bad.any() and not first:
            ix = tuple(bad.nonzero()[0].tolist())
            first.append({"location":location, "module":group,"row_channel":ix,
                          "observed":float(a[ix]),"expected":float(b[ix])})
        if group.endswith(".logits"):
            s["top10_order_mismatches"] = s.get("top10_order_mismatches",0) + (a.topk(10).indices!=b.topk(10).indices).any(-1).sum().item()
            s["greedy_mismatches"] = s.get("greedy_mismatches",0) + (a.argmax(-1)!=b.argmax(-1)).sum().item()
            bad_rank = (a.topk(10).indices != b.topk(10).indices).any(-1)
            if bad_rank.any() and not first:
                row = int(bad_rank.nonzero()[0].item())
                first.append({"location":location,"module":group,"row":row,
                              "observed_top10":a[row].topk(10).indices.tolist(),
                              "expected_top10":b[row].topk(10).indices.tolist()})
    serial = {}
    for reqs in ((0,), (1,), (0,1)):
        mode = "b2" if len(reqs)>1 else "b1"
        obs = {}
        with TinyQwen3MoeReference(root, attention_backend=provider, observer=lambda l,k,x:obs.update({(l,k):x.detach()})) as model:
            for t in range(3):
                inp = {r:PROMPTS[r] if t==0 else [CONT[r][t-1]] for r in reqs}
                obs.clear()
                outputs = model.step(inp)
                expected_obs = {(l,k) for l in range(model.config.num_hidden_layers)
                                for k in ("attention","ids","weights","experts")}
                if set(outputs) != set(reqs) or set(obs) != expected_obs:
                    raise ValueError(f"missing/unexpected request or layer observations, tick={t}")
                off = 0
                for r,toks in inp.items():
                    key=f"{r}.{t}"
                    if outputs[r].shape != (len(toks),model.config.vocab_size):
                        raise ValueError(f"missing logits rows or channels: request/tick {key}")
                    if mode == "b1":
                        serial[key] = outputs[r].clone()
                    else:
                        compare("b2_vs_b1",outputs[r],serial[key], location=key)
                    for l in range(model.config.num_hidden_layers):
                        for k in ("attention","ids","weights","experts"):
                            x=obs[(l,k)].reshape(-1,obs[(l,k)].shape[-1])
                            compare(mode+f".layer{l}."+k,x[off:off+len(toks)],ref[f"{key}.{l}.{k}"],location=key)
                    compare(mode+".logits",outputs[r],ref[key+".logits"],location=key)
                    off+=len(toks)
    print(json.dumps({"torch":torch.__version__, "provider":provider, "results":stats,
                      "first_failure":first},sort_keys=True))
    expected_rows = sum(map(len,PROMPTS)) + sum(map(len,CONT))
    validate_strict(stats, expected_rows)
    return stats


def validate_strict(stats, expected_rows):
    keys = ("b1.logits","b2.logits","b2_vs_b1")
    if (any(stats.get(k,{}).get("rows") != expected_rows for k in keys)
            or any(s.get("rows") != expected_rows or s["violations"] or s.get("top10_order_mismatches",0)
                   or s.get("greedy_mismatches",0) or s.get("bit_mismatches",0)
                   or ((k.endswith(".ids") or k=="b2_vs_b1") and s["different"]) for k,s in stats.items())):
        raise ValueError("strict CPU reference comparison failed; do not promote")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("export","verify"))
    p.add_argument("root",type=Path)
    p.add_argument("--hf-loader",choices=("cast","checkpoint"),default="cast")
    p.add_argument("--provider", default="tiny_cpu_eager_bf16_reference")
    a=p.parse_args()
    export(a.root,a.hf_loader) if a.mode=="export" else verify(a.root, a.provider)
