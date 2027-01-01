"""Independent, fixed-length HF greedy reference for one offloaded BF16 checkpoint."""
import argparse
from contextlib import ExitStack
import inspect
import os
from pathlib import Path
import time

from .practical_bench import binding_digest, check_binding, check_card, read, require, save, sha
from .d2_reference_execution import OFFLOAD, observe, prepare, verify_hf_implementation

MIB = 1 << 20
SCHEMA = "cascade.oversize.hf.v1"


def geometry_config(path):
    """Use upstream family defaults for the independent HF cache and budget."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    raw = cfg.to_dict()
    raw.update(num_key_value_heads=cfg.num_key_value_heads,
               head_dim=getattr(cfg,"head_dim",None) or cfg.hidden_size//cfg.num_attention_heads)
    return raw


def fixed_request(requests, config, context):
    require(type(requests) is list and len(requests) == 1, "one frozen oversize request required")
    body = requests[0]
    sampling = body["sampling"]
    prompt, count = body["prompt_tokens"], sampling["max_new_tokens"]
    require(set(body) <= {"prompt_tokens", "sampling", "eos_token_ids", "seed"}
            and body.get("eos_token_ids") == [] and set(sampling) <= {"max_new_tokens", "temperature", "top_k"}
            and type(sampling.get("top_k", 1)) is int and sampling.get("top_k", 1) == 1
            and type(sampling.get("temperature", 0)) in (float, int) and sampling.get("temperature", 0) == 0
            and type(count) is int and count >= 2 and type(prompt) is list and prompt
            and all(type(t) is int and 0 <= t < config["vocab_size"] for t in prompt)
            and len(prompt)+count <= min(context, config["max_position_embeddings"]),
            "expected fixed greedy Prefill and Decode, EOS disabled, in context")
    return prompt, count


def host_state():
    from layer_streaming.memory import linux_host_headroom
    from .d3_observe import rss
    available, free = linux_host_headroom()
    return dict(available=available, rss=rss(), cgroup_free=free)


def budget(manifest, config, prompt, count, headers, binding, state):
    """Bound CPU loading and the single active parameter owner plus cache and work space."""
    limits = manifest["limits"]
    host, gpu = limits["host_budget_mib"]*MIB, limits["gpu_weight_budget_mib"]*MIB
    allowed = binding["authorization"].get("host_memory_mib")
    payload = headers["bytes"]
    largest = max(f["payload_bytes"] for f in headers["files"])
    require(type(allowed) is int and 0 < host <= allowed*MIB and type(state["rss"]) is int and state["rss"] > 0,
            "missing or insufficient host allowance")
    vocab = config["vocab_size"]
    rows = len(prompt)+count
    host_need = payload+largest+state["rss"]+4*count*vocab+1024*MIB
    require(host >= host_need and state["available"]*4 > host*5
            and (state["cgroup_free"] is None or state["cgroup_free"] >= host_need-state["rss"]),
            "insufficient host or cgroup headroom for BF16 offload")
    h, kv = config["num_attention_heads"], config["num_key_value_heads"]
    d = config.get("head_dim") or config["hidden_size"]//h
    cache = 4*config["num_hidden_layers"]*kv*d*rows
    # Two KV generations during append, projection, dense activations and allocator slack.
    width = max(config["intermediate_size"], h*d, config["hidden_size"])
    work = 2*cache + len(prompt)*(8*vocab+32*width) + 512*MIB
    reserve = max(binding["limits"]["min_free_mib"], limits["safety_margin_mib"])*MIB
    require(0 < gpu and gpu+work+reserve <= state["free_cuda"] <= state["total_cuda"],
            "insufficient CUDA headroom for weights, cache and reserve")
    return dict(host=host, host_need=host_need, gpu_weights=gpu, work=work, reserve=reserve)


def backing_weights(model):
    """Read the BF16 CPU tensors Accelerate will fetch, never hash meta placeholders."""
    import torch
    for path, module in model.named_modules():
        params = list(module.named_parameters(recurse=False, remove_duplicate=False))
        if not params:
            continue
        hook = getattr(module, "_hf_hook", None)
        maps = [h.weights_map for h in getattr(hook, "hooks", (hook,))
                if getattr(h, "offload", False) and getattr(h, "weights_map", None) is not None]
        require(len(maps) == 1, "missing or ambiguous Accelerate CPU weight map")
        for name, param in params:
            source = maps[0][name]
            require(param.is_meta and source.device.type == "cpu" and source.shape == param.shape
                    and source.dtype == param.dtype == torch.bfloat16, "invalid offload backing weight")
            yield (path+"." if path else "")+name, source


def owner_elements(path):
    """Independent module ownership from checkpoint keys, without materializing the model."""
    from collections import Counter
    from math import prod
    from safetensors import safe_open
    index = path/"model.safetensors.index.json"
    files = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    counts = Counter()
    for filename in sorted(files):
        with safe_open(path/filename, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                counts[key.rpartition(".")[0]] += prod(shard.get_slice(key).get_shape())
    return dict(counts)


def capture(model, prompt, count, device, *, check_step=None, precision=False):
    import torch
    from .release_d2_capture import hf_layer_stack
    device = torch.device(device)
    config = model.config
    options = inspect.signature(type(model).forward).parameters
    keep = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in options), None)
    extra = {keep: 1} if keep else {}
    ops, rows, tokens, calls, projections = [], [], [], [], []

    def projected(module, inputs, value):
        require(value.device == device and value.dtype == torch.bfloat16 and value.ndim == 3,
                "HF output head device or precision changed")
        projections.append(value[0,-1])

    past = None
    with torch.inference_mode(), observe(model, OFFLOAD, device) as placement, ExitStack() as stack:
        placement["projection_argument"] = keep
        if precision:
            from layer_streaming.execution_precision import observe as observe_precision
            placement["forward_precision"] = []
            def policy(module, inputs):
                placement["forward_precision"].append(observe_precision())
            stack.enter_context(model.register_forward_pre_hook(policy))
        stack.enter_context(model.get_output_embeddings().register_forward_hook(projected))
        if device.type == "cuda":
            hf_layer_stack(stack, model, ops)
        for i in range(count):
            if check_step:
                check_step()
            ids = prompt if not i else [tokens[-1]]
            ops.clear()
            projections.clear()
            out = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                        past_key_values=past, use_cache=True, **extra)
            past = out.past_key_values
            visible = len(prompt)+i
            width = getattr(config, "head_dim", None) or config.hidden_size//config.num_attention_heads
            shape = [1, config.num_key_value_heads, visible, width]
            require(past is not None and len(past) == config.num_hidden_layers
                    and all(len(pair)==2 and all(t.device==device and t.dtype==torch.bfloat16
                        and list(t.shape)==shape for t in pair) for pair in past), "HF cache shape or placement")
            require(tuple(out.logits.shape) == (1, 1 if keep else len(ids), config.vocab_size)
                    and out.logits.device == device and out.logits.dtype in (torch.bfloat16, torch.float32)
                    and len(projections)==1 and torch.equal(projections[0].float(), out.logits[0,-1].float()),
                    "truncated or altered HF full-vocabulary projection")
            row = projections[0].detach().cpu().clone()
            require(torch.isfinite(row).all().item(), "nonfinite HF prediction")
            rows.append(row)
            tokens.append(int(row.float().argmax()))
            calls.append(dict(inputs=list(ids), visible=visible, cache_shape=shape, ops=list(ops)))
            del out
    return [dict(prompt=prompt, tokens=tokens, calls=calls, logits=torch.stack(rows))], placement


def check_records(records, placement, prompt, count, config, *, live, payload):
    import torch
    require(type(records) is list and len(records)==1, "wrong reference owner count")
    item = records[0]
    logits, trail = item["logits"], item["tokens"]
    require(logits.dtype == torch.bfloat16 and logits.device.type == "cpu"
            and logits.shape == (count, config["vocab_size"]) and torch.isfinite(logits).all().item()
            and item["prompt"] == prompt and len(item["calls"]) == count
            and trail == logits.float().argmax(-1).tolist() and all(type(t) is int for t in trail),
            "invalid HF raw rows or greedy trajectory")
    owners = placement["owners"]
    require(placement["mode"] == OFFLOAD and placement["idle_parameter_device"] == "meta"
            and placement["projection_argument"] in (None,"logits_to_keep","num_logits_to_keep")
            and placement["execution_device"] == ("cuda:0" if live else "cpu")
            and owners and all(type(v) is int and v>0 for v in owners.values()) and sum(owners.values())*2 == payload
            and placement["calls"] == dict.fromkeys(owners, count), "incomplete offloaded owner execution")
    ops = [dict(layer=i, ops={"aten::_scaled_dot_product_flash_attention":1})
           for i in range(config["num_hidden_layers"])] if live else []
    width = config.get("head_dim") or config["hidden_size"]//config["num_attention_heads"]
    for i, call in enumerate(item["calls"]):
        visible = len(prompt)+i
        shape = [1, config["num_key_value_heads"], visible, width]
        expected = dict(inputs=prompt if not i else [trail[i-1]], visible=visible, cache_shape=shape, ops=ops)
        require(binding_digest(call) == binding_digest(expected), "changed HF inputs, cache or operators")


def evidence_files(manifest, requests, headers):
    return dict(manifest_sha256=sha(manifest), requests_sha256=sha(requests),
                headers_sha256=sha(headers) if headers else None, source_sha256=sha(Path(__file__)))


def whole_card(card, physical, binding, payload):
    check_binding(binding, physical["uuid"])
    check_card(binding, card)
    require(physical["name"] == card["device_name"] and "sm%d%d"%tuple(physical["sm"]) == card["sm"]
            and payload > max(physical["physical_vram_bytes"], physical["nvidia_smi_mib"]*MIB),
            "checkpoint does not exceed the authorized physical card")


def verify_live(ref, manifest, config, prompt, count, headers, binding):
    from .over_vram_qualification import assess
    from .qualify_generic_decode import checked_sources, source_id
    physical = ref["physical_card"]
    inv, loaded = ref["inventory"], ref["loaded"]
    require(ref["scope"] == "SHARED" and ref["session_id"] == binding["session_id"]
            and ref["allocation_sha256"] == binding_digest(binding)
            and checked_sources(ref["version"]) and ref["version"] == source_id()
            and ref["card"]["torch"] == ref["torch"] and manifest["native"]["sm"] == binding["sm"],
            "foreign HF reference, source or authorization")
    whole_card(ref["card"], physical, binding, inv["payload_bytes"])
    assess(inv, loaded, physical, binding["uuid"], qualified=False)
    if binding.get("diagnostic", {}).get("run_large_plus") is True:
        from layer_streaming.execution_precision import verify_observations
        rows = ref["placement"]["forward_precision"]
        require(len(rows)==count and len({x["thread"] for x in rows})==1, "missing HF forward policy")
        verify_observations([dict(thread=x["thread"],precision=x) for x in rows],ref["card"],pid=ref["pid"])
    state = ref["before_load"]
    plan = budget(manifest, config, prompt, count, headers, binding, state)
    peaks = ref["peaks"]
    largest_owner = 2*max(ref["placement"]["owners"].values())
    require(plan == ref["budget"] and largest_owner <= plan["gpu_weights"]
            and largest_owner <= peaks["allocated"] <= peaks["reserved"] <= state["free_cuda"]-plan["reserve"]
            and state["total_cuda"] <= physical["physical_vram_bytes"]
            and peaks["allocated"] <= plan["gpu_weights"]+plan["work"]
            and 0 < peaks["host"] <= plan["host"], "oversize reference exceeded measured bounds")


def run(manifest, requests, headers, folder, *, cpu_fixture=False):
    import torch
    from .practical_device import active, visible_identity
    started_ns = time.time_ns()
    live = not cpu_fixture
    device = torch.device("cuda:0" if live else "cpu")
    files = evidence_files(manifest, requests, headers)
    cfg = read(manifest)
    if live:
        binding = active(os.environ)
        require(headers and cfg["profile"]=="native_practical_sdpa" and binding["sm"]==cfg["native"]["sm"],
                "explicit oversize checkpoint headers and matching SDPA target required")
        allowed = binding["authorization"].get("host_memory_mib")
        require(type(allowed) is int and 0 < cfg["limits"]["host_budget_mib"] <= allowed, "missing host allowance")
        visible_identity(binding)
    else:
        require(torch.version.cuda is None and torch.version.hip is None
                and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and cfg["profile"]=="cpu_dense_reference",
                "CPU fixture requires a CPU build with CUDA hidden")
    import accelerate
    import transformers
    from layer_streaming.entry_manifest import load_manifest
    from .d3_observe import card_identity, loaded_weights
    from .over_vram_qualification import weight_inventory
    from .practical_over_vram import inventory
    from .soak_route_proof import verify_weights
    entry = load_manifest(manifest)
    cfg["limits"] = dict(entry.limits)
    path = entry.checkpoint
    config = geometry_config(path)
    context = dict(entry.native)["max_context"] if live else config["max_position_embeddings"]
    prompt, count = fixed_request(read(requests), config, context)
    require(entry.profile==cfg["profile"] and entry.sha256==cfg["checkpoint_sha256"], "manifest drift")
    folder.mkdir(parents=True, exist_ok=False)
    ref = dict(schema=SCHEMA, started_ns=started_ns, scope="SHARED" if live else "CPU_ONLY", qualification=False,
               checkpoint_sha256=entry.sha256, weights_sha256=entry.weights.weights_sha256,
               model_config_sha256=entry.weights.model_config_sha256, tokenizer_sha256=entry.tok,
               vocab=config["vocab_size"], layers=config["num_hidden_layers"], pid=os.getpid(),
               torch=str(torch.__version__), transformers=transformers.__version__, accelerate=accelerate.__version__,
               card=None, physical_card=None, version=None, session_id=None, headers=None, **files)
    if live:
        from layer_streaming.attention_target import AttentionTarget
        from .qualify_generic_decode import checked_sources, source_id
        from .research_old_model_replay import research_hw
        version = source_id()
        require(checked_sources(version), "oversize HF run requires a clean source tree")
        report = read(headers)
        summary = inventory(path, report)
        card = research_hw(torch, AttentionTarget(binding["sm"]))
        physical = card_identity(device)
        whole_card(card, physical, binding, summary["bytes"])
        state = host_state()
        state["free_cuda"], state["total_cuda"] = torch.cuda.mem_get_info(device)
        plan = budget(cfg, config, prompt, count, report, binding, state)
        ref.update(card=card, physical_card=physical, version=version, session_id=binding["session_id"],
                   headers=summary, before_load=state, budget=plan, allocation_sha256=binding_digest(binding))
    save(folder/"admission.json", ref)
    ref["admission_sha256"] = sha(folder/"admission.json")
    if live:
        torch.cuda.set_per_process_memory_fraction((state["free_cuda"]-plan["reserve"])/state["total_cuda"], device)
        torch.cuda.reset_peak_memory_stats(device)
    inv = weight_inventory(path, entry=ref)
    if live:
        require(summary["bytes"]==inv["payload_bytes"] and summary["tensors"]==inv["tensors"]
                and active(os.environ)==binding, "changed weights or device before HF load")
    else:
        require(inv["payload_bytes"]<=64*MIB, "only tiny CPU reference fixtures")
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, output_loading_info=True,
        attn_implementation="sdpa")
    model.eval()
    require(model.config._attn_implementation=="sdpa" and not any(info.values()),
            "unqualified HF attention or incomplete model load")
    ref.update(producer="transformers.independent.cache", hf_source=sha(Path(inspect.getfile(type(model)))),
               **{"class":type(model).__qualname__})
    verify_hf_implementation(ref, (path/"config.json").read_text(encoding="utf8"), ref["transformers"])
    if live:
        largest = max(sum(p.numel()*p.element_size() for p in m.parameters(recurse=False)) for m in model.modules())
        require(largest <= plan["gpu_weights"] and active(os.environ)==binding,
                "largest HF parameter owner exceeds the GPU weight allowance or authorization changed")
    prepare(model, OFFLOAD, device)
    loaded = loaded_weights(backing_weights(model))
    verify_weights(inv, loaded)
    ref.update(inventory=inv, loaded=loaded)

    def check_step():
        require(active(os.environ)==binding and torch.cuda.mem_get_info(device)[0] >= plan["reserve"],
                "HF offload authorization changed or free memory below safety margin")

    records, placement = capture(model, prompt, count, device, check_step=check_step if live else None,
                                 precision=live and binding.get("diagnostic", {}).get("run_large_plus") is True)
    ref["placement"] = placement
    with (folder/"raw.pt").open("xb") as f:
        torch.save(records, f)
    ref["raw_sha256"] = sha(folder/"raw.pt")
    require(placement["owners"]==owner_elements(path), "HF module owners differ from the checkpoint")
    check_records(records, placement, prompt, count, config, live=live, payload=inv["payload_bytes"])
    if live:
        import resource
        check_step()
        ref["peaks"] = dict(host=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                            allocated=torch.cuda.max_memory_allocated(device), reserved=torch.cuda.max_memory_reserved(device))
        verify_live(ref, cfg, config, prompt, count, report, binding)
    entry.verify()
    require(files == evidence_files(manifest, requests, headers), "oversize inputs or controller changed")
    ref["ended_ns"] = time.time_ns()
    save(folder/"reference.json", ref)


def validate(folder, manifest, requests, headers=None, *, binding):
    """Offline replay of the raw HF evidence. This function never enumerates devices."""
    import torch
    import accelerate
    import transformers
    from layer_streaming.entry_manifest import frontend, GPU
    from .over_vram_qualification import weight_inventory
    from .practical_over_vram import inventory
    from .soak_route_proof import verify_weights
    cfg = read(manifest)
    path = (manifest.parent/cfg["checkpoint"]).resolve(strict=True)
    config = geometry_config(path)
    ref = read(folder/"reference.json")
    live = binding is not None
    require(ref["schema"] == SCHEMA and ref["qualification"] is False
            and ref["scope"] == ("SHARED" if live else "CPU_ONLY")
            and cfg["profile"] == ("native_practical_sdpa" if live else "cpu_dense_reference")
            and ref["torch"] == str(torch.__version__) and ref["transformers"] == transformers.__version__
            and ref["accelerate"] == accelerate.__version__ and ref["pid"] > 0
            and ref["raw_sha256"] == sha(folder/"raw.pt")
            and all(ref[k]==v for k,v in evidence_files(manifest, requests, headers).items()),
            "wrong reference scope, environment, raw data or frozen inputs")
    require(ref["vocab"]==config["vocab_size"] and ref["layers"]==config["num_hidden_layers"]
            and ref["tokenizer_sha256"]==frontend(path)
            and ref["checkpoint_sha256"]==cfg["checkpoint_sha256"]==binding_digest(
                dict(weights=ref["weights_sha256"], config=ref["model_config_sha256"], tokenizer=ref["tokenizer_sha256"])),
            "HF checkpoint identity changed")
    verify_hf_implementation(ref, (path/"config.json").read_text(encoding="utf8"), ref["transformers"])
    inv = weight_inventory(path, entry=ref)
    require(ref["inventory"] == inv, "HF checkpoint payload changed")
    verify_weights(inv, ref["loaded"])
    context = cfg["native"]["max_context"] if live else config["max_position_embeddings"]
    prompt, count = fixed_request(read(requests), config, context)
    records = torch.load(folder/"raw.pt", map_location="cpu", weights_only=True)
    require(ref["placement"]["owners"]==owner_elements(path), "HF module owners differ from the checkpoint")
    check_records(records, ref["placement"], prompt, count, config, live=live, payload=inv["payload_bytes"])
    acquired = {"raw_sha256","admission_sha256","inventory","loaded","placement","peaks",
                "class","hf_source","producer","ended_ns"}
    require(ref["admission_sha256"] == sha(folder/"admission.json")
            and type(ref["started_ns"]) is int and type(ref["ended_ns"]) is int
            and 0 < ref["started_ns"] < ref["ended_ns"]
            and read(folder/"admission.json") == {k:v for k,v in ref.items() if k not in acquired},
            "wrong oversize admission or observation interval")
    if live:
        cfg["limits"] = {**GPU, **cfg["limits"]}
        report = read(headers)
        require(ref["headers"] == inventory(path, report) and ref["headers"]["bytes"] == inv["payload_bytes"]
                and ref["headers"]["tensors"] == inv["tensors"], "wrong oversize headers")
        verify_live(ref, cfg, config, prompt, count, report, binding)
    else:
        require(ref["card"] is ref["physical_card"] is ref["session_id"] is None and inv["payload_bytes"]<=64*MIB,
                "CPU fixture cannot provide a hardware reference")
    return ref, records


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("manifest", "requests", "headers", "output"):
        p.add_argument("--"+key, type=Path, required=key!="headers")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--allow-cuda", action="store_true")
    mode.add_argument("--cpu-fixture", action="store_true")
    a = p.parse_args(argv)
    if a.allow_cuda != bool(a.headers):
        p.error("supply --headers only and always for --allow-cuda")
    run(a.manifest, a.requests, a.headers, a.output, cpu_fixture=a.cpu_fixture)


if __name__ == "__main__":
    main()
