"""CPU-only layer-zero replay on a real local BF16 Llama or Qwen3 checkpoint.

Run with python -B -m tools.practical_cpu_replay --checkpoint DIR --case
p128/case.json --out NEW_DIR. One prompt and three teacher inputs per owner
supply the actual post-RoPE operands for all subsequent attention experiments.
Use --case-schedule for the frozen non-dynamic panels (including long contexts).
Both modes exercise only the real first layer on CPU, with a synthetic page writer.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", ATEN_CPU_CAPABILITY="avx2",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1")

import torch
import torch.nn.functional as F
from safetensors import safe_open
import transformers
from transformers.cache_utils import DynamicCache

from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from tests.test_gather_sdpa_absolute_positions import fixture


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def same(actual, expected, label):
    require(actual.dtype == expected.dtype and actual.shape == expected.shape and
            torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)),
            "different operand bytes at " + label)


def compare(x, y, start):
    require(x.shape == y.shape and x.ndim == 3 and x.dtype == y.dtype == torch.bfloat16,
            "bad attention geometry")
    d = (x.float()-y.float()).abs()
    require(torch.isfinite(d).all(), "nonfinite attention")
    bits = x.view(torch.int16) != y.view(torch.int16)
    over = d > .05 + .05*y.float().abs()

    def first(mask):
        if not mask.any():
            return None
        t, h, j = mask.nonzero()[0].tolist()
        return dict(position=start+t, head=h, dim=j, actual=float(x[t,h,j]), reference=float(y[t,h,j]))

    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()), unequal=int((d != 0).sum()),
                unequal_bits=int(bits.sum()), first=first(bits), over=int(over.sum()),
                unequal_rows=int(bits.flatten(1).any(1).sum()), first_over=first(over))


def load_first_layer(root, ids, report):
    config_file = root / "config.json"
    cfg = transformers.AutoConfig.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    cfg._attn_implementation = "sdpa"
    if cfg.model_type == "llama":
        from transformers.models.llama.modeling_llama import (
            LlamaDecoderLayer as Layer, LlamaRotaryEmbedding as Rotary)
    elif cfg.model_type == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import (
            Qwen3DecoderLayer as Layer, Qwen3RotaryEmbedding as Rotary)
    else:
        raise ValueError("expected Llama or Qwen3")
    with torch.device("meta"):
        layer = Layer(cfg, layer_idx=0)
    rotary = Rotary(config=cfg, device=torch.device("cpu")).eval()
    report["model"] = dict(model_type=cfg.model_type, config_sha256=file_hash(config_file),
                           class_name=Layer.__name__, hf_source_sha256=file_hash(inspect.getfile(Layer)),
                           hidden=cfg.hidden_size, heads=cfg.num_attention_heads,
                           kv=cfg.num_key_value_heads, dim=layer.self_attn.head_dim)
    index = root / "model.safetensors.index.json"
    mapping = None
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        report["model"]["index_sha256"] = file_hash(index)

    def shard(name):
        filename = mapping[name] if mapping is not None else "model.safetensors"
        require(filename == Path(filename).name and filename.endswith(".safetensors"), "invalid shard")
        return root / filename

    tensors = {}
    sources = report["weights"] = {}
    for key, expected in layer.state_dict().items():
        full = "model.layers.0." + key
        path = shard(full)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            t = f.get_tensor(full)
            require(t.shape == expected.shape and t.dtype == torch.bfloat16, "bad BF16 weight " + full)
            tensors[key] = t
            sources[full] = dict(shard=path.name, shape=list(t.shape), sha256=digest(t))
    layer.load_state_dict(tensors, strict=True, assign=True)
    layer.eval()
    require(all(p.device.type == "cpu" and p.dtype == torch.bfloat16 for p in layer.parameters()),
            "first layer not on BF16 CPU")
    name = "model.embed_tokens.weight"
    path = shard(name)
    unique = sorted(set(ids))
    require(all(type(i) is int and 0 <= i < cfg.vocab_size for i in unique), "invalid token")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        slices = f.get_slice(name)
        require(tuple(slices.get_shape()) == (cfg.vocab_size, cfg.hidden_size), "embedding shape")
        table = torch.cat([slices[i:i+1] for i in unique])
    require(table.dtype == torch.bfloat16, "embedding must be BF16")
    sources[name] = dict(shard=path.name, selected_ids=unique, selected_sha256=digest(table))
    return layer, rotary, dict(zip(unique, table, strict=True))


def tokens(x):
    return x[0].transpose(0, 1).contiguous()


def profiled(q, k, v, params, record, op):
    record.update(shapes=[list(t.shape) for t in (q,k,v)], strides=[list(t.stride()) for t in (q,k,v)],
                  causal=bool(params.get("is_causal")), scale=params.get("scale"),
                  mask_shape=None if params.get("attn_mask") is None else list(params["attn_mask"].shape))
    with torch.autograd.profiler_legacy.profile(use_cuda=False) as prof:
        y = op(q,k,v,**params)
    record["ops"] = {event.key:int(event.count) for event in prof.key_averages()
                     if event.key.startswith("aten::_scaled_dot_product")}
    require(record["ops"], "missing ATen SDPA implementation")
    return y


def expand(t, heads):
    # Independent GQA mapping in token order. No use of the paged gather.
    require(heads % t.size(1) == 0, "invalid GQA")
    groups = torch.arange(heads) // (heads // t.size(1))
    return t.index_select(1, groups).transpose(0, 1).unsqueeze(0).contiguous()


def hf_capture(layer, rotary, embedding, row, info):
    prompt = row["prompt_ids"]
    ids = prompt + row["forced_ids"]
    hidden = torch.stack([embedding[i] for i in ids]).unsqueeze(0)
    attn = layer.self_attn
    module = sys.modules[type(attn).__module__]
    original_rope = module.apply_rotary_pos_emb
    original_sdpa = F.scaled_dot_product_attention
    cache = DynamicCache()
    steps = info["hf"] = []
    collected = {k:[] for k in ("q", "k", "v", "pre_o", "layer_out")}
    heads = layer.self_attn.config.num_attention_heads
    kv = layer.self_attn.config.num_key_value_heads
    dim = attn.head_dim

    def rope(*args, **kw):
        q, k = original_rope(*args, **kw)
        collected["q"].append(tokens(q).clone())
        collected["k"].append(tokens(k).clone())
        return q, k

    def value_hook(_module, _args, result):
        collected["v"].append(result[0].reshape(-1,kv,dim).clone())

    def pre_o(_module, args):
        collected["pre_o"].append(args[0][0].reshape(-1,heads,dim).clone())

    def sdpa(q,k,v,**kw):
        require("ops" not in step, "multiple HF SDPA calls in one layer")
        same(q, collected["q"][-1].transpose(0,1).unsqueeze(0), "HF Q")
        same(k, expand(torch.cat(collected["k"]), heads), "HF K")
        same(v, expand(torch.cat(collected["v"]), heads), "HF V")
        require(kw.get("attn_mask") is None and bool(kw["is_causal"]) == (begin == 0)
                and kw.get("dropout_p",0.) == 0., "unexpected HF masking")
        out = profiled(q,k,v,kw,step,original_sdpa)
        step["out_sha256"] = digest(tokens(out))
        return out

    with ExitStack() as stack:
        stack.callback(attn.v_proj.register_forward_hook(value_hook).remove)
        stack.callback(attn.o_proj.register_forward_pre_hook(pre_o).remove)
        stack.enter_context(patch.object(module, "apply_rotary_pos_emb", new=rope))
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", new=sdpa))
        begin = 0
        for end in range(len(prompt), len(ids)+1):
            step = dict(begin=begin, end=end)
            steps.append(step)
            pos = torch.arange(begin,end)
            x = hidden[:,begin:end]
            result = layer(x, attention_mask=None, position_ids=pos[None],
                           past_key_value=cache, use_cache=True, cache_position=pos,
                           position_embeddings=rotary(x,pos[None]))
            y = result[0] if isinstance(result, tuple) else result
            collected["layer_out"].append(y[0].clone())
            require(len(collected["pre_o"]) == len(steps) and cache.get_seq_length(0) == end
                    and step.get("out_sha256") == digest(collected["pre_o"][-1]),
                    "HF pre_o or cache trace mismatch")
            begin = end
    trace = {k:torch.cat(ts) for k,ts in collected.items()}
    require(all(len(t)==len(ids) and torch.isfinite(t).all() for t in trace.values()),
            "incomplete or nonfinite HF layer")
    trace.update(embedding=hidden[0], ids=torch.tensor(ids))
    info["hf_sha256"] = {key:digest(t) for key,t in trace.items()}
    return trace


def replay_call(label, phase, spans, traces, scale, report, raw):
    """One real packed Gather execution over private, reversed page spans."""
    specs = [(end,tuple(range(start,end)),tuple(range((end+15)//16))) for _,start,end in spans]
    t = traces[spans[0][0]]
    heads, dim = t["q"].shape[1:]
    kv = t["k"].size(1)
    req = fixture(*specs, heads=heads, kv_heads=kv, dim=dim)
    req = replace(req, softmax_scale=scale,
                  query=torch.cat([traces[owner]["q"][a:b] for owner,a,b in spans]))
    page_ids = req.flat_block_table.tolist()
    require(page_ids == list(reversed(range(len(page_ids)))), "expected reverse private pages")
    pools = (req.key_pool_view, req.value_pool_view)
    for pool in pools:
        pool.fill_(float("nan"))
    pointer = 0
    for owner, _, end in spans:
        for base in range(0,end,16):
            stop = min(base+16,end)
            for pool,key in zip(pools,("k","v")):
                pool[page_ids[pointer],:,:stop-base].copy_(traces[owner][key][base:stop].transpose(0,1))
            pointer += 1
    require(pointer == len(page_ids), "page count")
    saved = raw["calls"][label] = dict(physical=page_ids, spans=spans,
                                       key_pool=pools[0], value_pool=pools[1], query=req.query,
                                       dense=[], masks=[])
    initial = [digest(t) for t in (req.query,*pools)]
    provider = GatherSDPAPrefillBackend()
    budget = provider.estimate_ragged_prefill_bound(
        len(spans), max(end for _,_,end in spans), max(end-start for _,start,end in spans),
        len(req.query), heads, kv, dim, 2)
    execute = provider.prepare_budgeted_dense(req,budget,phase=phase)
    info = report["calls"][label] = dict(phase=phase, physical=page_ids, rows=[],
                                         operand_sha256=initial, budget=budget)
    original = F.scaled_dot_product_attention
    operands = []
    for owner,start,end in spans:
        t = traces[owner]
        q = t["q"][start:end].transpose(0,1).unsqueeze(0).contiguous()
        k, v = (expand(t[key][:end],heads) for key in ("k","v"))
        causal = start == 0 and end > 1
        mask = None
        if start and end-start > 1:
            # Independent terminal lower-right mask for a nonempty prefix.
            mask = torch.ones(end-start, end, dtype=torch.bool).tril_(diagonal=start)[None,None]
        row = dict(owner=owner, begin=start, end=end, dense={}, gather={})
        info["rows"].append(row)
        kw = dict(attn_mask=mask,is_causal=causal,dropout_p=0.,scale=scale)
        dense = profiled(q,k,v,kw,row["dense"],original)
        saved["dense"].append(tokens(dense))
        saved["masks"].append(mask)
        operands.append((q,k,v,kw))

    checked = 0
    def observe(q,k,v,**kw):
        nonlocal checked
        eq, ek, ev, params = operands[checked]
        same(q,eq,"Gather Q")
        same(k,ek,"Gather K")
        same(v,ev,"Gather V")
        expected = params["attn_mask"]
        if expected is None:
            require(kw.get("attn_mask") is None, "unexpected explicit mask")
        else:
            same(kw["attn_mask"], expected, "absolute suffix mask")
        require(kw["is_causal"] == params["is_causal"] and kw["dropout_p"] == 0.
                and kw["scale"] == scale, "wrong Gather SDPA policy")
        row = info["rows"][checked]
        checked += 1
        return profiled(q,k,v,kw,row["gather"],original)

    with patch.object(F,"scaled_dot_product_attention",new=observe):
        actual = execute()
    require(checked == len(spans), "missed actual Gather invocation")
    require([digest(t) for t in (req.query,*pools)] == initial, "modified query or physical page")
    saved["gather"] = actual.output
    info["metrics"] = actual.provider_metrics
    offset = 0
    for i,(owner,start,end) in enumerate(spans):
        part = actual.output[offset:offset+end-start]
        reference = traces[owner]["pre_o"][start:end]
        row = info["rows"][i]
        row.update(gather_vs_dense=compare(part,saved["dense"][i],start),
                   gather_vs_hf=compare(part,reference,start),
                   dense_vs_hf=compare(saved["dense"][i],reference,start))
        offset += end-start
    require(len(actual.output)==offset, "unexpected packed output width")


def case_calls(case):
    """Compare full and configured suffixes on identical captured operands."""
    chunk = case["limits"]["prefill_chunk_tokens"]
    owners = case["requests"]
    require(type(chunk) is int and chunk > 0 and case["limits"]["page_size"]==16
            and owners and len({r["id"] for r in owners}) == len(owners)
            and all(r["prompt_ids"] and r["forced_ids"] and "cancel_tick" not in r
                    and "admit_tick" not in r for r in owners),
            "expected non-dynamic prompt and teacher inputs with the fixture page size")
    ends = {r["id"]:len(r["prompt_ids"]) for r in owners}
    yield "full", "prefill", [(owner,0,n) for owner,n in ends.items()]
    for start in range(0,max(ends.values()),chunk):
        yield f"chunk_{start}", "prefill", [
            (owner,start,min(start+chunk,n)) for owner,n in ends.items() if start<n]
    for step in range(max(len(r["forced_ids"]) for r in owners)):
        yield f"teacher_{step+1}", "decode", [
            (r["id"],ends[r["id"]]+step,ends[r["id"]]+step+1)
            for r in owners if step < len(r["forced_ids"])]


def check_legacy_panel(requests, lengths):
    require(len(requests)==3 and sorted(lengths.values())==[127,128,129]
            and all(len(r["forced_ids"])==3 for r in requests), "expected original p128 panel")


@torch.no_grad()
def run(args, report, raw):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cpu = torch.backends.cpu.get_cpu_capability()
    report.update(torch=str(torch.__version__), transformers=transformers.__version__,
                  cpu=cpu, threads=torch.get_num_threads(), interop=torch.get_num_interop_threads())
    require(cpu.upper()=="AVX2" and report["threads"]==2, "requires AVX2 with two threads")
    require(transformers.__version__=="4.51.3" and torch.__version__.split("+")[0]=="2.4.1",
            "expected Transformers 4.51.3 and torch 2.4.1")
    report["case_sha256"] = file_hash(args.case)
    report["sources"] = {name:file_hash(path) for name,path in (
        ("script",__file__), ("fixture",inspect.getfile(fixture)),
        ("gather",inspect.getfile(GatherSDPAPrefillBackend)))}
    case = json.loads(args.case.read_text())
    requests = case["requests"]
    lengths = {r["id"]:len(r["prompt_ids"]) for r in requests}
    if args.case_schedule:
        from tools.release_d2_evidence import case_check
        case_check(case)
        schedule = list(case_calls(case))
        report.update(reference="HF full prompt and forced decode. All suffixes use frozen post-RoPE operands.",
                      case_id=case["case_id"], limits=case["limits"])
    else:
        check_legacy_panel(requests, lengths)
    ids = [i for r in requests for i in r["prompt_ids"]+r["forced_ids"]]
    layer, rotary, embedding = load_first_layer(args.checkpoint,ids,report)
    traces = raw["owners"]
    for row in requests:
        owner = row["id"]
        info = report["owners"][owner] = {}
        print("HF layer 0",owner,lengths[owner],flush=True)
        traces[owner] = hf_capture(layer,rotary,embedding,row,info)
    scale = float(layer.self_attn.scaling)
    require(math.isclose(scale,1/math.sqrt(layer.self_attn.head_dim)), "nonstandard attention scale")
    report["scale"] = scale
    del layer, rotary, embedding
    if args.case_schedule:
        for label,phase,spans in schedule:
            replay_call(label,phase,spans,traces,scale,report,raw)
    else:
        # Include every actual prompt and teacher-prefix length from 127 to 132.
        for step in range(4):
            ends = {owner:n+step for owner,n in lengths.items()}
            replay_call(f"full_{step}", "prefill", [(o,0,n) for o,n in ends.items()],
                        traces,scale,report,raw)
            for start in range(0,max(ends.values()),64):
                spans = [(o,start,min(start+64,n)) for o,n in ends.items() if start<n]
                replay_call(f"chunk_{step}_{start}", "prefill", spans,traces,scale,report,raw)
            if step:
                replay_call(f"teacher_{step}", "decode", [(o,n-1,n) for o,n in ends.items()],
                            traces,scale,report,raw)
    for owner,data in traces.items():
        require({k:digest(t) for k,t in data.items()} == report["owners"][owner]["hf_sha256"],
                "HF tensors changed during replay")
    rows = [row for entry in report["calls"].values() for row in entry["rows"]]
    report["summary"] = {}
    for key in ("gather_vs_dense","gather_vs_hf","dense_vs_hf"):
        report["summary"][key] = dict(owner_intervals=len(rows),
            nonidentical_intervals=sum(r[key]["unequal_bits"] != 0 for r in rows),
            max_abs=max(r[key]["max_abs"] for r in rows), over=sum(r[key]["over"] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ("checkpoint", "case", "out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--case-schedule",action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    report = dict(scope="CPU layer 0 only. No CUDA writer, service, performance or qualification result.",
                  reference="HF full prompt + three teacher steps. Longer full/chunk prefixes reuse captured operands.",
                  over_rule="abs(actual-reference)>0.05+0.05*abs(reference)", owners={},calls={},completed=False)
    raw = dict(owners={}, calls={})
    try:
        run(args,report,raw)
        report["completed"] = True
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        torch.save(raw,args.out/"raw.pt")
        report["raw_sha256"] = file_hash(args.out/"raw.pt")
        with (args.out/"report.json").open("x",encoding="utf8") as f:
            json.dump(report,f,allow_nan=False,indent=2)
            f.write("\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
