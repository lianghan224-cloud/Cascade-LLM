"""HF CPU worker. It deliberately imports no Cascade executor, cache or adapter."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import transformers

from tools.native_trace_io import Record, observe_sdpa, require, schedule, tokens


def check_env():
    require(torch.version.cuda is None and torch.version.hip is None, "requires CPU-only PyTorch")
    require(transformers.__version__ == "4.51.3", "requires Transformers 4.51.3")


def model_from(path):
    return transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval()


def hooks(stack, model, record):
    def capture(module, name, layer=None, *, use_input=False):
        def callback(mod, args, out):
            result = args[0] if use_input else out
            if isinstance(result, tuple):
                result = result[0]
            record.row(name, result[0], layer)

        stack.callback(module.register_forward_hook(callback).remove)

    capture(model.model.embed_tokens, "embedding")
    for i, block in enumerate(model.model.layers):
        capture(block.self_attn.o_proj, "attention", i)
        capture(block.post_attention_layernorm, "attention_hidden", i, use_input=True)
        capture(block.mlp, "mlp", i)
        capture(block, "hidden", i)
    capture(model.model.norm, "final_norm")
    if record.layer is None:
        return
    i = record.layer
    block = model.model.layers[i]
    attn = block.self_attn
    capture(block.input_layernorm, "norm_input", i, use_input=True)
    capture(block.input_layernorm, "norm", i)
    capture(block.post_attention_layernorm, "post_norm", i)
    for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm"):
        if hasattr(attn, name):
            capture(getattr(attn, name), name, i)
    capture(attn.o_proj, "pre_o", i, use_input=True)

    # Both families have a direct call to the module's own rotary function.
    current = [None]
    for j, layer in enumerate(model.model.layers):
        def enter(module, args, n=j):
            current[0] = n

        stack.callback(layer.self_attn.register_forward_pre_hook(enter).remove)
    module = sys.modules[type(attn).__module__]
    original = module.apply_rotary_pos_emb

    def rotate(*args, **kw):
        q, k = original(*args, **kw)
        if current[0] == i:
            record.row("rope_q", tokens(q), i)
            record.row("rope_k", tokens(k), i)
        return q, k

    stack.enter_context(patch.object(module, "apply_rotary_pos_emb", rotate))
    stack.enter_context(observe_sdpa(record, lambda: current[0] == i))


def forward(model, case, chunk, record=None):
    past = None
    logits = []
    for start, phase, ids in schedule(case, chunk):
        positions = torch.arange(start, start + len(ids))
        if record is not None:
            record.step(start, phase, ids)
            record.row("positions", positions)
        result = model(input_ids=torch.tensor([ids]), position_ids=positions[None],
                       past_key_values=past, use_cache=True)
        past = result.past_key_values
        logits.append(result.logits[0].float())
        if record is not None:
            record.row("logits", logits[-1])
    return torch.cat(logits)


@torch.inference_mode()
def collect(model, case, chunk, detail):
    clean = forward(model, case, chunk)
    record = Record(case["id"], "transformers/" + model.config._attn_implementation, detail)
    with ExitStack() as stack:
        hooks(stack, model, record)
        traced = forward(model, case, chunk, record)
    require(torch.equal(clean, traced), "HF instrumentation changed logits")
    if detail is not None:
        require(all("sdpa" in s for s in record.meta["steps"]), "HF SDPA was not observed")
    record.meta.update(transformers=transformers.__version__, hook_parity=True)
    return record


@torch.inference_mode()
def worker(root, detail):
    check_env()
    case = json.loads((root / "input.json").read_text())
    model = model_from(case["checkpoint"])
    prompt, forced = case["prompt_ids"], case["forced_ids"]
    require(model.config._attn_implementation == "sdpa", "unexpected reference provider")
    full = collect(model, case, len(prompt), detail)
    if detail is None:
        collect(model, case, case["chunk"], None).save(root / "hf_chunk")
        all_ids = prompt + forced
        one_shot = model(input_ids=torch.tensor([all_ids]), use_cache=False).logits[0].float()
        full.extra["one_shot"] = one_shot
        if case.get("greedy"):
            out = []
            for _ in range(len(forced) + 1):
                row = model(torch.tensor([prompt + out])).logits[0, -1]
                out.append(int(row.argmax()))
            full.meta["greedy"] = out
    full.save(root / ("hf_full" if detail is None else "hf_detail"))
    require("layer_streaming" not in sys.modules, "reference process imported Cascade")


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else None)
