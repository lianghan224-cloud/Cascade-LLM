"""Independent text and stopping controls for the installed greedy service.

One uninterrupted HF cache trajectory per prompt. Natural and explicit stopping
policies consume those rows without changing a reference token. The extra stop
controls test delivery only and never enter the fixed-logit denominators.
"""
import argparse
from contextlib import ExitStack
import inspect
import os
from pathlib import Path

from .entry_probe import read, save
from .practical_bench import require, sha

TEXTS = (
    "The library closes at 18:40. A reader arrives at 18:05. The time remaining in minutes is",
    "请用一句话解释为什么雨后有时能看到彩虹。\n答：",
    "Complete this alternating sequence with four more entries.\nred, blue, red, blue,",
)
LIMIT = 12


def freeze_prompts(tokenizer, context):
    rows = [tokenizer.encode(text, add_special_tokens=True) for text in TEXTS]
    require(len({tuple(ids) for ids in rows}) == len(TEXTS)
            and all(ids and len(ids)+LIMIT <= context for ids in rows),
            "held-out texts collapse or exceed the entry context")
    return rows


def model_eos(root, tokenizer, vocab):
    """Read the independent checkpoint declaration, without the engine's resolver."""
    for filename in ("generation_config.json", "config.json"):
        if (root/filename).is_file():
            fields = read(root/filename)
            if "eos_token_id" in fields:
                eos = fields["eos_token_id"]
                source = filename
                break
    else:
        eos, source = tokenizer.eos_token_id, "tokenizer"
    ids = [] if eos is None else eos if isinstance(eos, list) else [eos]
    require(all(type(t) is int and 0 <= t < vocab for t in ids), "invalid model stop declaration")
    return source, sorted(set(ids))


def capture(model, prompts, device, *, cuda):
    import torch
    from .d2_reference_execution import observe, prepare, RESIDENT
    from .release_d2_capture import hf_layer_stack
    device = torch.device(device)
    require(device.type == ("cuda" if cuda else "cpu") and not model.training, "wrong HF device or mode")
    prepare(model, RESIDENT, device)
    records, ops = [], []
    with ExitStack() as stack, torch.inference_mode(), observe(model, RESIDENT, device) as placement:
        if cuda:
            hf_layer_stack(stack, model, ops)
        for prompt in prompts:
            cache, tokens, rows, calls = None, [], [], []
            for index in range(LIMIT):
                ids = list(prompt) if index == 0 else [tokens[-1]]
                ops.clear()
                out = model(input_ids=torch.tensor([ids], device=device), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                require(cache is not None and out.logits.device == device
                        and tuple(out.logits.shape) == (1,len(ids),model.config.vocab_size),
                        "truncated independent forward")
                lengths = [(cache[layer][0].shape[-2], cache[layer][1].shape[-2])
                           for layer in range(model.config.num_hidden_layers)]
                visible = len(prompt)+index
                require(lengths == [(visible,visible)] * model.config.num_hidden_layers,
                        "independent cache does not match the requested prefix")
                row = out.logits[0,-1].detach().float().cpu().clone()
                require(torch.isfinite(row).all().item(), "nonfinite independent logits")
                rows.append(row)
                tokens.append(int(row.argmax()))
                calls.append(dict(inputs=ids, visible=lengths[0][0], ops=list(ops)))
            records.append(dict(prompt=list(prompt), calls=calls, tokens=tokens, logits=torch.stack(rows)))
    return records, placement


def expected(records, checkpoint_sha256, stops, vocab, layers, *, cuda):
    import torch
    require(records and type(vocab) is int and vocab > 1 and type(layers) is int and layers > 0,
            "empty HF delivery evidence")
    requests, rows = [], []

    def deliver(seq, override=None):
        prompt, trail = seq["prompt"], seq["tokens"]
        policy = stops if override is None else override
        body = dict(prompt_tokens=prompt, sampling=dict(max_new_tokens=LIMIT))
        if override is not None:
            body["eos_token_ids"] = policy
        cut = next((n for n,t in enumerate(trail,1) if t in policy), None)
        rows.append(dict(token_ids=trail[:cut], finish_reason="eos" if cut else "length",
                         eos_token_ids=policy))
        requests.append(body)

    physical = [{"layer":i,"ops":{"aten::_scaled_dot_product_flash_attention":1}}
                for i in range(layers)] if cuda else []
    for seq in records:
        x, trail, prompt = seq["logits"], seq["tokens"], seq["prompt"]
        require(tuple(x.shape) == (LIMIT,vocab) and x.dtype == torch.float32 and x.device.type == "cpu"
                and torch.isfinite(x).all().item() and x.argmax(-1).tolist() == trail
                and all(type(t) is int and 0 <= t < vocab for t in [*prompt,*trail,*stops])
                and prompt and len(seq["calls"]) == LIMIT, "changed HF prediction or truncated trajectory")
        for i, call in enumerate(seq["calls"]):
            require(call == dict(inputs=prompt if not i else [trail[i-1]],
                                 visible=len(prompt)+i, ops=physical), "unbound HF work or operator")
        deliver(seq)

    # Preserve every natural row. The next two requests reuse the same prompt
    # to isolate empty override and a stop that occurs only during Decode.
    control = records[0]
    deliver(control, [])
    trail = control["tokens"]
    second = next((t for t in trail if t != trail[0]), None)
    require(second is not None, "held-out continuation cannot exercise a Decode-only stop")
    decoy = next((t for t in range(vocab) if t not in trail), None)
    require(decoy is not None, "cannot construct a distinct nonoccurring stop")
    deliver(control, [decoy, second])
    return dict(schema="cascade.natural.v1", checkpoint_sha256=checkpoint_sha256, requests=requests, rows=rows)


def run(manifest, folder, *, cpu_prompts=None):
    import torch
    import transformers
    from layer_streaming.entry_manifest import CPU, SDPA, load_manifest
    from .practical_device import active, visible_identity, verify_driver
    from .qualify_generic_decode import checked_sources, source_id
    entry = load_manifest(manifest)
    live = cpu_prompts is None
    binding = card = None
    if live:
        require(entry.profile == SDPA, "practical manifest required")
        binding = active(os.environ)
        visible_identity(binding)
        from layer_streaming.attention_target import AttentionTarget
        from tools.research_old_model_replay import research_hw
        sm = dict(entry.native)["sm"]
        card = research_hw(torch, AttentionTarget(sm))
        verify_driver(binding,card,sm,card["device_name"])
        version = source_id()
        require(checked_sources(version), "natural reference requires clean controller")
    else:
        require(entry.profile == CPU and torch.version.cuda is None and torch.version.hip is None
                and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "CPU fixture only")
        version = None
    folder.mkdir(parents=True, exist_ok=False)
    device = "cuda:0" if live else "cpu"
    path = entry.checkpoint
    tok = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map=device).eval()
    require(model.config._attn_implementation == "sdpa", "unqualified HF implementation")
    if live:
        prompts = freeze_prompts(tok, dict(entry.native)["max_context"])
    else:
        prompts = read(cpu_prompts)
    vocab, layers = model.config.vocab_size, model.config.num_hidden_layers
    source, stops = model_eos(path, tok, vocab)
    save(folder/"inputs.json", dict(prompts=prompts, texts=list(TEXTS) if live else None,
                                    limit=LIMIT,eos_source=source,eos_token_ids=stops))
    records, placement = capture(model,prompts,device,cuda=live)
    torch.save(records,folder/"raw.pt")
    doc = expected(records,entry.sha256,stops,vocab,layers,cuda=live)
    save(folder/"requests.json",doc["requests"])
    save(folder/"expected.json",doc)
    entry.verify()
    if live:
        require(active(os.environ) == binding and source_id() == version, "authorization or source changed")
    save(folder/"reference.json",dict(scope="SHARED" if live else "CPU_ONLY",
         card=card, version=version, source_sha256=sha(Path(__file__)), placement=placement,
         producer="transformers.independent.cache", model_class=type(model).__qualname__,
         hf_source=sha(Path(inspect.getfile(type(model)))),
         manifest_sha256=sha(manifest), checkpoint_sha256=entry.sha256,
         weights_sha256=entry.weights.weights_sha256, tokenizer_sha256=entry.tok, vocab=vocab, layers=layers,
         pid=os.getpid(), torch=str(torch.__version__), transformers=transformers.__version__,
         session_id=binding["session_id"] if binding else None,
         digests={k:sha(folder/k) for k in ("inputs.json","raw.pt","requests.json","expected.json")}))


def verify_execution(ref, checkpoint, steps, *, live):
    """Recheck the installed implementation and every parameter owner at each HF step."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from .d2_reference_execution import RESIDENT, verify_hf_implementation
    config = (checkpoint/"config.json").read_text(encoding="utf8")
    proof = {"producer":ref["producer"], "class":ref["model_class"], "hf_source":ref["hf_source"]}
    verify_hf_implementation(proof, config, ref["transformers"])
    cfg = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    require((ref["vocab"],ref["layers"]) == (cfg.vocab_size,cfg.num_hidden_layers),
            "wrong reference geometry")
    # No weights, CUDA context or checkpoint forward pass is needed to recover the owner set.
    with torch.device("meta"):
        skeleton = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa", trust_remote_code=False)
    owners = {}
    for name, module in skeleton.named_modules():
        count = sum(p.numel() for p in module.parameters(recurse=False))
        if count:
            owners[name] = count
    place = ref["placement"]
    require(steps > 0 and place["mode"] == RESIDENT and place["owners"] == owners and owners
            and place["execution_device"] == ("cuda:0" if live else "cpu")
            and place["idle_parameter_device"] == ("cuda" if live else "cpu")
            and set(place["calls"]) == set(owners)
            and all(type(v) is int and v == steps for v in place["calls"].values()),
            "missing or incorrect independent parameter execution")


def validate(folder, manifest, output, *, binding, identity):
    """Independently rebuild all expected deliveries from the saved full-vocabulary HF rows."""
    import torch
    from .entry_probe import compare_deliveries
    ref = read(folder/"reference.json")
    require(set(ref["digests"]) == {"inputs.json", "raw.pt", "expected.json", "requests.json"}
            and all(sha(folder/k) == v for k,v in ref["digests"].items())
            and ref["source_sha256"] == sha(Path(__file__))
            and ref["manifest_sha256"] == sha(manifest)
            and ref["checkpoint_sha256"] == read(manifest)["checkpoint_sha256"], "changed HF stopping evidence")
    inputs = read(folder/"inputs.json")
    records = torch.load(folder/"raw.pt", map_location="cpu", weights_only=True)
    live = binding is not None
    from transformers import AutoTokenizer
    entry = read(manifest)
    checkpoint = (manifest.parent/entry["checkpoint"]).resolve()
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    source, stops = model_eos(checkpoint,tok,ref["vocab"])
    verify_execution(ref,checkpoint,len(records)*LIMIT,live=live)
    require([r["prompt"] for r in records] == inputs["prompts"] and inputs["limit"] == LIMIT
            and inputs["eos_source"] == source and inputs["eos_token_ids"] == stops,
            "missing prompt or wrong EOS declaration")
    if live:
        from .qualify_generic_decode import source_id
        from .entry_probe import verify_installed_monitor
        verify_installed_monitor(output,binding)
        require(ref["scope"] == "SHARED" and inputs["texts"] == list(TEXTS)
                and freeze_prompts(tok,entry["native"]["max_context"]) == inputs["prompts"]
                and ref["card"] == identity["card"] and ref["version"] == source_id()
                and ref["torch"] == identity["torch"]
                and ref["transformers"] == identity["packages"]["transformers"]
                and ref["session_id"] == binding["session_id"], "unbound natural reference")
    else:
        require(ref["scope"] == "CPU_ONLY" and ref["card"] is None, "not a CPU reference")
    doc = expected(records, ref["checkpoint_sha256"], inputs["eos_token_ids"],
                   ref["vocab"], ref["layers"], cuda=live)
    require(doc == read(folder/"expected.json") and doc["requests"] == read(folder/"requests.json"),
            "reference deliveries differ from raw logits")
    run = read(output/"run.json")
    cli, http = read(output/"cli.json"), read(output/"http.json")
    from .entry_probe import verify_streams
    streams = verify_streams(output,doc["requests"],http)
    served = cli["identity"]
    require(run["requests"] == doc["requests"] and run["allocation"] == binding
            and run["manifest"] == read(manifest) and run["natural_expected"] == doc["rows"]
            and run["wheel"] == identity["wheel"] and served == http["identity"]
            and all(served[k] == ref[k] for k in ("checkpoint_sha256","weights_sha256","tokenizer_sha256"))
            and served["profile"] == read(manifest)["profile"] and served["production_admitted"] is False,
            "foreign installation, policy or checkpoint")
    result = compare_deliveries(doc["requests"], cli["results"], http,
                                [r["token_ids"] for r in doc["rows"]],
                                natural=doc["rows"],vocab=ref["vocab"])
    stored = read(output/"comparison.json")
    require(all(stored[k] == v for k,v in result.items()), "changed natural service comparison")
    # Each short text has fewer than 100 delivered predictions. A single
    # disagreement cannot meet the 99% Top-1 requirement on that text.
    status = "PASS" if result["hf_equal"] else "INVESTIGATE"
    detail = [dict(kind=("default" if "eos_token_ids" not in req else
                         "explicit_multi" if req["eos_token_ids"] else "empty"),
                   token_ids=actual, hf_token_ids=row["token_ids"], finish_reason=reason,
                   hf_finish_reason=row["finish_reason"], first_difference=next(
                       (i for i,(a,b) in enumerate(zip(actual,row["token_ids"])) if a!=b),
                       None if len(actual)==len(row["token_ids"]) else min(len(actual),len(row["token_ids"]))))
              for req,row,actual,reason in zip(doc["requests"],doc["rows"],http["rows"],
                                                http["finish_reasons"],strict=True)]
    save(output/"natural.json",dict(status=status, scope=ref["scope"], rows=detail, streams=streams,
         qualification=False, reference=sha(folder/"reference.json"),
         evidence={k:sha(output/k) for k in ("run.json","cli.json","http.json","comparison.json")}))
    return status == "PASS"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-prompts", type=Path, help="only for the installed tiny CPU fixture")
    args = parser.parse_args(argv)
    run(args.manifest, args.output, cpu_prompts=args.cpu_prompts)


if __name__ == "__main__":
    main()
