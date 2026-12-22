"""Deterministic local fixture: generated randomly, contains no downloaded weights."""
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from layer_streaming.entry_manifest import checkpoint_digest,CPU,SCHEMA

def fixture(root, *, shape=(64,4,2), seed=550):
    Path(root).mkdir(parents=True, exist_ok=True)
    path=Path(root)/"tiny";path.mkdir()
    width,heads,kv=shape
    config=LlamaConfig(vocab_size=83,hidden_size=width,intermediate_size=width*2,
        num_hidden_layers=2,num_attention_heads=heads,num_key_value_heads=kv,
        max_position_embeddings=128,attention_dropout=0.,tie_word_embeddings=False,
        hidden_act="silu",bos_token_id=1,eos_token_id=82,pad_token_id=0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model=LlamaForCausalLM(config).to(dtype=torch.bfloat16).eval()
    from safetensors.torch import save_file
    config.architectures=["LlamaForCausalLM"];config.torch_dtype=torch.bfloat16
    config.save_pretrained(path)
    save_file(model.state_dict(),path/"model.safetensors",metadata={"format":"pt"})
    vocab={str(i):i for i in range(83)}
    tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab=vocab,unk_token="0")),
                                pad_token="0",bos_token="1",eos_token="82",unk_token="0")
    tok.save_pretrained(path)
    m=Path(root)/"manifest.json"
    m.write_text(json.dumps({"schema":SCHEMA,"checkpoint":"tiny","checkpoint_sha256":checkpoint_digest(path),
        "profile":CPU,"limits":{"page_count":24,"page_size":16,"max_active":3,"max_batch_size":3,
        "prefill_chunk_tokens":8,"max_queued":12}}))
    return model,m

def body(tokens,max_new=3): return {"prompt_tokens":tokens,"eos_token_ids":[],
                                     "sampling":{"top_k":1,"temperature":0.0,"max_new_tokens":max_new}}
def hf_ids(model,ids,n):
    out=[]
    with torch.inference_mode():
        for _ in range(n):
            step=int(model(torch.tensor([list(ids)+out])).logits[0,-1].argmax());out.append(step)
    return out


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description="Generate new tiny random weights, a tokenizer and independent HF greedy controls; never downloads a model.")
    p.add_argument("new_directory",type=Path);p.add_argument("--seed",type=int,default=550);a=p.parse_args()
    if a.new_directory.exists() and any(a.new_directory.iterdir()):p.error("refuse to overwrite a nonempty directory")
    model,m=fixture(a.new_directory,seed=a.seed)
    rows=[body([1,3,6]),body([3,5,9,15]),body([7,11])]
    (m.parent/"requests.json").write_text(json.dumps(rows)+"\n")
    (m.parent/"hf_expected.json").write_text(json.dumps([hf_ids(model,b["prompt_tokens"],3) for b in rows])+"\n")
    print(m)
