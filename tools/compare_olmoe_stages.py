#!/usr/bin/env python3
"""Compare real OLMoE routing, Experts, aggregate and logits by layer."""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.olmoe import modeling_olmoe

from layer_streaming.moe import olmoe_engine
from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine
from layer_streaming.policy_resolution import resolve_execution_policy
from tools.compare_reference import compare, cpu_trace


def cascade_only_activation_patch(args):
    """Replay two Cascade arms against already captured HF tensors."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    contexts = load_file(str(args.activation_patch_layer0_context))
    root = args.output.parent
    hf_stages = load_file(str(root / "olmoe-layer0-attention-capture.safetensors"))
    hf_logits = load_file(str(root / "olmoe-two-step-final-logits.safetensors"))
    prior = json.loads((root / "olmoe-decode-attention-full.json").read_text())
    phases = ("prefill", "decode_0")
    for step in phases:
        for key, source in (("reference/" + step + "/sdpa_output", contexts),
                            ("reference/" + step + "/full_logits", hf_logits),
                            ("reference/" + step + "/attention_hidden", hf_stages),
                            ("reference/" + step + "/aggregate", hf_stages)):
            if key not in source:
                raise ValueError("Missing captured HF tensor: " + key)

    tensor_dir = root / (args.output.stem + "-tensors")
    tensor_dir.mkdir(parents=True, exist_ok=True)
    arm = ["original"]
    phase = ["prefill"]
    saved = {}

    def save(stage, tensor):
        key = arm[0] + "/" + phase[0] + "/" + stage
        value = cpu_trace(tensor).contiguous()
        path = tensor_dir / (key.replace("/", "__") + ".safetensors")
        temporary = path.with_suffix(".tmp")
        save_file({"value": value}, str(temporary))
        temporary.replace(path)
        saved[key] = path

    def capture(layer_id, stage, tensor):
        if layer_id == 0 and stage == "input":
            save("layer_0/post_attention_norm", tensor)
        elif layer_id == 0 and stage == "aggregate":
            hidden_key = arm[0] + "/" + phase[0] + "/layer_0/attention_hidden"
            if hidden_key in saved:
                hidden = load_file(str(saved[hidden_key]))["value"]
                save("layer_1/input", hidden.to(tensor.dtype) + cpu_trace(tensor))
        elif (layer_id == 2 and stage in {"router_logits", "expert_ids"}) or (
                layer_id == 3 and stage == "input"):
            save("layer_{}/{}".format(layer_id, stage), tensor)

    def capture_executor(stage, layer_id, tensor):
        if layer_id == 0 and stage == "attention_hidden":
            save("layer_0/attention_hidden", tensor)

    def capture_linear(key, hidden, weight, output):
        del hidden, weight
        if key == "model.layers.0.self_attn.o_proj.weight":
            save("layer_0/o_proj_output", output)

    policy = resolve_execution_policy(
        config, weight_store="pinned_staging", slots=2,
        embedding_mode="streamed", lm_head_mode="streamed",
        vocab_chunk_bytes=4 * 1024 ** 2)
    required = (
        "layer_0/o_proj_output", "layer_0/attention_hidden",
        "layer_0/post_attention_norm", "layer_1/input",
        "layer_2/router_logits", "layer_2/expert_ids",
        "layer_3/input", "full_logits",
    )
    run_error = None
    try:
        with OlmoeStreamingEngine(
            args.checkpoint, config, policy, device,
            max_batch_tokens=1, max_context_tokens=2, top_k=10,
            expert_cache_bytes=0, gpu_budget_bytes=8192 * 1024 ** 2,
            pinned_budget_bytes=512 * 1024 ** 2,
            diagnostic_callback=capture,
        ) as engine:
            engine.executor.return_full_logits = True
            engine.executor.trace_callback = capture_executor
            engine.executor.linear_trace_callback = capture_linear
            original_attention = engine.executor._attention_output

            def patched_attention(layer_index, state):
                computed = original_attention(layer_index, state)
                if layer_index != 0:
                    return computed
                context = contexts["reference/" + phase[0] + "/sdpa_output"]
                return context.to(device=computed.device, dtype=computed.dtype).transpose(
                    1, 2).reshape_as(computed).contiguous()

            with torch.inference_mode():
                for name in ("original", "patched"):
                    arm[0] = name
                    if name == "patched":
                        engine.executor.kv_cache.clear()
                        engine.executor._attention_output = patched_attention
                    for step, token_id in (("prefill", args.token_id),
                                           ("decode_0", args.decode_id)):
                        phase[0] = step
                        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
                        state = engine.executor.finish(
                            engine.run(engine.executor, engine.executor.begin(token)))
                        save("full_logits", state.logits)
    except Exception as error:
        run_error = "{}: {}".format(type(error).__name__, error)

    # Inventory files, including captures from a run that failed during report assembly.
    for name in ("original", "patched"):
        for step in phases:
            for stage in required:
                key = name + "/" + step + "/" + stage
                path = tensor_dir / (key.replace("/", "__") + ".safetensors")
                if path.exists():
                    saved[key] = path
    missing = [name + "/" + step + "/" + stage
               for name in ("original", "patched") for step in phases
               for stage in required if name + "/" + step + "/" + stage not in saved]

    def get(name, step, stage):
        key = name + "/" + step + "/" + stage
        return load_file(str(saved[key]))["value"] if key in saved else None

    def stats(actual, expected):
        if actual is None or expected is None:
            return None
        if actual.shape != expected.shape:
            return {"shape_equal": False, "actual_shape": list(actual.shape),
                    "expected_shape": list(expected.shape)}
        delta = (actual.float() - expected.float()).abs()
        integer = not torch.is_floating_point(expected)
        failures = ((actual != expected) if integer else
                    delta > 0.05 + 0.05 * expected.float().abs())
        return {"shape_equal": True, "max_abs_error": float(delta.max()),
                "unequal_elements": int((actual != expected).sum()),
                "failed_elements_atol_0_05": int((delta > 0.05).sum()),
                "failed_elements_atol_rtol_0_05": int(failures.sum()),
                "within_original_tolerance": not bool(failures.any())}

    def logits_topk(name, step):
        actual = get(name, step, "full_logits")
        if actual is None:
            return None
        expected = hf_logits["reference/" + step + "/full_logits"].float().reshape(-1)
        actual = actual.float().reshape(-1)
        reference_values, reference_ids = torch.topk(expected, 10)
        actual_values, actual_ids = torch.topk(actual, 10)
        del reference_values, actual_values
        same_id_error = (actual[reference_ids] - expected[reference_ids]).abs()
        return {
            "greedy_equal": int(actual_ids[0]) == int(reference_ids[0]),
            "topk_set_equal": set(actual_ids.tolist()) == set(reference_ids.tolist()),
            "topk_order_equal": torch.equal(actual_ids, reference_ids),
            "same_id_topk_max_abs_error": float(same_id_error.max()),
            "same_id_topk_over_atol_0_05": int((same_id_error > 0.05).sum()),
        }

    def topk(name, step):
        logits = get(name, step, "layer_2/router_logits")
        expert_ids = get(name, step, "layer_2/expert_ids")
        if logits is None or expert_ids is None:
            return None
        scores, ids = torch.topk(logits.float().reshape(-1),
                                 config.num_experts_per_tok + 1)
        ranked = [int(value) for value in expert_ids.reshape(-1).tolist()]
        return {"ranked_expert_ids": ranked, "expert_id_set": sorted(set(ranked)),
                "topk_logits": scores[:-1].tolist(),
                "next_expert_id": int(ids[-1]),
                "topk_boundary_margin": float(scores[-2] - scores[-1])}

    steps = {}
    for step in phases:
        hf_prefix = "reference/" + step + "/"
        hf_layer1 = hf_stages[hf_prefix + "attention_hidden"].to(
            hf_stages[hf_prefix + "aggregate"].dtype) + hf_stages[
                hf_prefix + "aggregate"]
        hf_by_stage = {
            "layer_0/o_proj_output": hf_stages[hf_prefix + "attention"],
            "layer_0/attention_hidden": hf_stages[hf_prefix + "attention_hidden"],
            "layer_0/post_attention_norm": hf_stages[hf_prefix + "input"],
            "layer_1/input": hf_layer1,
            "full_logits": hf_logits[hf_prefix + "full_logits"],
        }
        stage_results = {}
        for stage in required:
            original = get("original", step, stage)
            patched = get("patched", step, stage)
            reference = hf_by_stage.get(stage)
            stage_results[stage] = {
                "original_vs_hf": stats(original, reference),
                "patched_vs_hf": stats(patched, reference),
                "patched_vs_original": stats(patched, original),
            }
        prior_router = next((item for item in prior["routing"]
                             if item["step"] == step and item["layer"] == 2), None)
        hf_ids = prior_router["reference_ids"] if prior_router else None
        original_router = topk("original", step)
        patched_router = topk("patched", step)
        steps[step] = {
            "stages": stage_results,
            "logits_topk_original": logits_topk("original", step),
            "logits_topk_patched": logits_topk("patched", step),
            "router_layer_2": {
                "hf_ranked_expert_ids": hf_ids,
                "hf_expert_id_set": sorted(set(hf_ids)) if hf_ids else None,
                "hf_topk_boundary_margin": None,
                "original": original_router,
                "patched": patched_router,
                "original_set_equal_hf": (original_router["expert_id_set"] == sorted(set(hf_ids))
                                          if original_router and hf_ids else None),
                "patched_set_equal_hf": (patched_router["expert_id_set"] == sorted(set(hf_ids))
                                         if patched_router and hf_ids else None),
            },
        }
    report = {
        "complete": not missing and run_error is None,
        "diagnostic_only": True,
        "experiment": "two Cascade arms, HF context patched before layer-0 o_proj",
        "hf_reference_reexecuted": False,
        "input_ids": [args.token_id], "decode_ids": [args.decode_id],
        "atol": 0.05, "rtol": 0.05,
        "context_source": str(args.activation_patch_layer0_context),
        "capture_directory": str(tensor_dir),
        "missing_traces": missing, "run_error": run_error,
        "reference_gaps": ["Layer 2 HF router logits and margin were not captured",
                           "Layer 3 HF MoE input was not captured; its strict error is unavailable"],
        "steps": steps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"complete": report["complete"], "missing_traces": missing,
                      "run_error": run_error, "output": str(args.output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-id", type=int, default=12092)
    parser.add_argument("--decode-id", type=int)
    parser.add_argument("--capture-layer0", type=Path)
    parser.add_argument("--capture-logits", type=Path)
    parser.add_argument("--page-local-sdpa", action="store_true")
    parser.add_argument("--activation-patch-layer0-context", type=Path)
    parser.add_argument("--norm-report", type=Path)
    parser.add_argument("--cascade-only-activation-patch", action="store_true")
    args = parser.parse_args()
    if args.cascade_only_activation_patch:
        if args.decode_id is None or args.activation_patch_layer0_context is None:
            parser.error("Cascade-only patch requires --decode-id and --activation-patch-layer0-context")
        cascade_only_activation_patch(args)
        return
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    ids = torch.tensor([[args.token_id]], dtype=torch.long, device=device)
    phases = ("prefill", "decode_0") if args.decode_id is not None else ("prefill",)
    phase = ["prefill"]
    def stage_key(name):
        return (phase[0] + "/" if args.decode_id is not None else "") + name
    diagnostic_tensors = {}
    diagnostic_layouts = {}
    hf_meta = {}
    candidate_meta = {}
    def save_diagnostic(source, name, tensor):
        key = source + "/" + phase[0] + "/" + name
        diagnostic_layouts[key] = {
            "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype),
        }
        diagnostic_tensors[key] = cpu_trace(tensor).contiguous()

    reference = {}
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        low_cpu_mem_usage=True, local_files_only=True).eval()
    hooks = []
    hf_attention_class = type(model.model.layers[0].self_attn).__name__
    hooks.append(model.model.embed_tokens.register_forward_hook(
        lambda module, inputs, output: reference.__setitem__(
            stage_key("embedding"), cpu_trace(output))))
    hooks.append(model.model.norm.register_forward_hook(
        lambda module, inputs, output: reference.__setitem__(stage_key("final_norm"), cpu_trace(output))))
    for layer_id, layer in enumerate(model.model.layers):
        if layer_id == 1 and args.activation_patch_layer0_context is not None:
            def layer_input_pre(module, inputs):
                del module
                reference[stage_key("layer_1/layer_input")] = cpu_trace(inputs[0])
            hooks.append(layer.register_forward_pre_hook(layer_input_pre))
        if layer_id == 0:
            for name in ("q_norm", "k_norm"):
                def norm_output(module, inputs, output, operation=name):
                    del module, inputs
                    save_diagnostic("reference", operation, output)
                hooks.append(getattr(layer.self_attn, name).register_forward_hook(
                    norm_output))
            for operation in ("q_proj", "k_proj", "v_proj"):
                def projection_post(module, inputs, output, name=operation):
                    del module, inputs
                    reference[stage_key("layer_0/" + name)] = cpu_trace(output)
                hooks.append(getattr(layer.self_attn, operation).register_forward_hook(
                    projection_post))
            def o_proj_pre(module, inputs):
                del module
                reference[stage_key("layer_0/o_proj_input")] = cpu_trace(inputs[0])
            def o_proj_post(module, inputs, output):
                del module, inputs
                reference[stage_key("layer_0/o_proj_output")] = cpu_trace(output)
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(o_proj_pre))
            hooks.append(layer.self_attn.o_proj.register_forward_hook(o_proj_post))
            def attention_pre(module, inputs, kwargs):
                del module
                hidden = kwargs.get("hidden_states", inputs[0] if inputs else None)
                reference[stage_key("layer_0/self_attn_input")] = cpu_trace(hidden)
                meta = hf_meta.setdefault(phase[0], {})
                for name in ("attention_mask", "position_ids", "cache_position"):
                    value = kwargs.get(name)
                    meta[name + "_is_none"] = value is None
                    if isinstance(value, torch.Tensor):
                        save_diagnostic("reference", name, value)
            def attention_post(module, inputs, output):
                del module, inputs
                reference[stage_key("layer_0/attention")] = cpu_trace(output[0])
            def norm_pre(module, inputs):
                del module
                hidden = inputs[0]
                reference[stage_key("layer_0/attention_hidden")] = cpu_trace(hidden)
            def norm_post(module, inputs, output):
                del module, inputs
                reference[stage_key("layer_0/post_attention_norm")] = cpu_trace(
                    output.reshape(-1, output.shape[-1]))
            hooks.append(layer.self_attn.register_forward_pre_hook(
                attention_pre, with_kwargs=True))
            hooks.append(layer.self_attn.register_forward_hook(attention_post))
            hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(norm_pre))
            hooks.append(layer.post_attention_layernorm.register_forward_hook(norm_post))
        def pre(module, inputs, index=layer_id):
            del module
            reference[stage_key("layer_{}/input".format(index))] = cpu_trace(
                inputs[0].reshape(-1, inputs[0].shape[-1]))
        def post(module, inputs, output, index=layer_id):
            del module, inputs
            reference[stage_key("layer_{}/aggregate".format(index))] = cpu_trace(output[0])
            reference[stage_key("layer_{}/router_logits".format(index))] = cpu_trace(output[1])
        hooks.append(layer.mlp.register_forward_pre_hook(pre))
        hooks.append(layer.mlp.register_forward_hook(post))
        for expert_id, expert in enumerate(layer.mlp.experts):
            def expert_post(module, inputs, output, index=layer_id, selected=expert_id):
                del module, inputs
                if output.numel():
                    reference[stage_key("layer_{}/expert_{}".format(index, selected))] = cpu_trace(output)
            hooks.append(expert.register_forward_hook(expert_post))
    original_rope = modeling_olmoe.apply_rotary_pos_emb
    original_sdpa = F.scaled_dot_product_attention
    hf_rope_calls = {}
    hf_sdpa_calls = {}
    def capture_hf_rope(query, key, cos, sin, *rest, **kwargs):
        first = hf_rope_calls.get(phase[0], 0) == 0
        hf_rope_calls[phase[0]] = hf_rope_calls.get(phase[0], 0) + 1
        if first:
            for name, tensor in (("clipped_q", query), ("clipped_k", key),
                                 ("cos", cos), ("sin", sin)):
                save_diagnostic("reference", name, tensor)
        rotated_q, rotated_k = original_rope(query, key, cos, sin, *rest, **kwargs)
        if first:
            save_diagnostic("reference", "rotated_q", rotated_q)
            save_diagnostic("reference", "rotated_k", rotated_k)
        return rotated_q, rotated_k
    def capture_hf_sdpa(query, key, value, *rest, **kwargs):
        first = hf_sdpa_calls.get(phase[0], 0) == 0
        hf_sdpa_calls[phase[0]] = hf_sdpa_calls.get(phase[0], 0) + 1
        if first:
            for name, tensor in (("sdpa_q", query), ("sdpa_k", key),
                                 ("sdpa_v", value)):
                save_diagnostic("reference", name, tensor)
            mask = kwargs.get("attn_mask", rest[0] if rest else None)
            hf_meta.setdefault(phase[0], {})["sdpa_is_causal"] = bool(
                kwargs.get("is_causal", False))
            hf_meta[phase[0]]["sdpa_mask_is_none"] = mask is None
            if isinstance(mask, torch.Tensor):
                save_diagnostic("reference", "sdpa_mask", mask)
        result = original_sdpa(query, key, value, *rest, **kwargs)
        if first:
            save_diagnostic("reference", "sdpa_output", result)
        return result
    modeling_olmoe.apply_rotary_pos_emb = capture_hf_rope
    F.scaled_dot_product_attention = capture_hf_sdpa
    try:
        with torch.inference_mode():
            output = model(ids, use_cache=args.decode_id is not None)
            def record_reference(output):
                ref_values, ref_indices = torch.topk(output.logits[:, -1:, :].float(), 10, dim=-1)
                reference[stage_key("full_logits")] = cpu_trace(output.logits)
                reference[stage_key("topk_values")] = cpu_trace(ref_values)
                reference[stage_key("topk_indices")] = cpu_trace(ref_indices)
                if args.decode_id is not None:
                    cache_k, cache_v = output.past_key_values[0][:2]
                    save_diagnostic("reference", "cache_k", cache_k)
                    save_diagnostic("reference", "cache_v", cache_v)
                else:
                    save_diagnostic("reference", "cache_k", diagnostic_tensors[
                        "reference/" + phase[0] + "/rotated_k"])
                    raw_v = reference[stage_key("layer_0/v_proj")]
                    clip = getattr(config, "clip_qkv", None)
                    value = raw_v if clip is None else raw_v.clamp(-float(clip), float(clip))
                    value = value.view(1, value.shape[1], config.num_key_value_heads, -1)
                    save_diagnostic("reference", "cache_v", value.transpose(1, 2))
            record_reference(output)
            if args.decode_id is not None:
                cache = output.past_key_values
                phase[0] = "decode_0"
                output = model(torch.tensor([[args.decode_id]], device=device),
                               past_key_values=cache, use_cache=True)
                record_reference(output)
    finally:
        modeling_olmoe.apply_rotary_pos_emb = original_rope
        F.scaled_dot_product_attention = original_sdpa
    for handle in hooks:
        handle.remove()
    del hooks, model, output
    gc.collect()
    torch.cuda.empty_cache()
    for step in phases:
        phase[0] = step
        for layer_id in range(config.num_hidden_layers):
            logits = reference[stage_key("layer_{}/router_logits".format(layer_id))].to(device)
            weights, expert_ids = torch.topk(
                torch.softmax(logits.float(), dim=-1), config.num_experts_per_tok, dim=-1)
            if config.norm_topk_prob:
                weights = weights / weights.sum(dim=-1, keepdim=True)
            reference[stage_key("layer_{}/expert_ids".format(layer_id))] = cpu_trace(expert_ids)
            reference[stage_key("layer_{}/routing_weights".format(layer_id))] = cpu_trace(weights.to(torch.bfloat16))
    candidate = {}
    patched_candidate = None
    def capture(layer_id, stage, tensor):
        candidate[stage_key("layer_{}/{}".format(layer_id, stage))] = cpu_trace(tensor)
        if layer_id == 0 and stage == "input":
            candidate[stage_key("layer_0/post_attention_norm")] = cpu_trace(tensor)
    def capture_executor(stage, layer_id, tensor):
        if stage == "final_norm":
            candidate[stage_key("final_norm")] = cpu_trace(tensor)
        elif stage == "embedding":
            candidate[stage_key("embedding")] = cpu_trace(tensor)
        elif layer_id == 0 and stage in {"attention", "attention_hidden"}:
            candidate[stage_key("layer_0/{}".format(stage))] = cpu_trace(tensor)
        elif stage == "hidden" and layer_id == 0 and args.activation_patch_layer0_context is not None:
            candidate[stage_key("layer_1/layer_input")] = cpu_trace(tensor)
    def capture_linear(key, hidden, weight, output):
        del weight
        if key == "model.layers.0.self_attn.q_proj.weight":
            candidate[stage_key("layer_0/self_attn_input")] = cpu_trace(hidden)
        if key.startswith("model.layers.0.self_attn."):
            operation = key.split(".")[-2]
            if operation in {"q_proj", "k_proj", "v_proj"}:
                candidate[stage_key("layer_0/" + operation)] = cpu_trace(output)
                save_diagnostic("candidate", "raw_" + operation[0], output)
            elif operation == "o_proj":
                candidate[stage_key("layer_0/o_proj_input")] = cpu_trace(hidden)
                candidate[stage_key("layer_0/o_proj_output")] = cpu_trace(output)
    policy = resolve_execution_policy(
        config, weight_store="pinned_staging", slots=2,
        embedding_mode="streamed", lm_head_mode="streamed",
        vocab_chunk_bytes=4 * 1024 ** 2)
    with OlmoeStreamingEngine(
        args.checkpoint, config, policy, device,
        max_batch_tokens=1, max_context_tokens=2, top_k=10,
        expert_cache_bytes=0, gpu_budget_bytes=8192 * 1024 ** 2,
        pinned_budget_bytes=512 * 1024 ** 2,
        diagnostic_callback=capture,
    ) as engine:
        if args.page_local_sdpa:
            dispatcher = engine.executor._owned_kv_manager.dispatcher
            dispatcher.provider_name = "page_local_sdpa"
            dispatcher.prefill_provider_name = "page_local_sdpa"
        engine.executor.return_full_logits = True
        engine.executor.trace_callback = capture_executor
        engine.executor.linear_trace_callback = capture_linear
        norm_pointers = {
            engine.resident["model.layers.0.self_attn.{}_norm.weight".format(name)].data_ptr(): name
            for name in ("q", "k")
        }
        original_norm = olmoe_engine._rms_norm
        original_matrix = engine.executor._execute_matrix
        original_candidate_rope = engine.executor._apply_rotary_pos_emb
        original_append = engine.executor.kv_cache.append_only
        original_dispatch = engine.executor._owned_kv_manager.dispatcher.execute
        candidate_rope_calls = {}
        candidate_dispatch_calls = {}
        def capture_candidate_norm(hidden, weight, epsilon):
            result = original_norm(hidden, weight, epsilon)
            name = norm_pointers.get(weight.data_ptr())
            if name is not None:
                save_diagnostic("candidate", name + "_norm", result)
            return result
        def capture_candidate_matrix(layer_index, operation, weight, state):
            result = original_matrix(layer_index, operation, weight, state)
            if layer_index == 0 and operation in {"q_proj", "k_proj", "v_proj"}:
                name = operation[0]
                value = result.layer_values[name]
                heads = (config.num_attention_heads if name == "q"
                         else config.num_key_value_heads)
                batch_size, tokens, _ = value.shape
                shaped = value.view(batch_size, tokens, heads, -1).transpose(1, 2)
                save_diagnostic("candidate", "clipped_" + name, shaped)
            return result
        def capture_candidate_rope(query, key, cos, sin):
            first = candidate_rope_calls.get(phase[0], 0) == 0
            candidate_rope_calls[phase[0]] = candidate_rope_calls.get(phase[0], 0) + 1
            if first:
                for name, value in (("rope_input_q", query), ("rope_input_k", key),
                                    ("cos", cos), ("sin", sin)):
                    save_diagnostic("candidate", name, value)
            rotated_q, rotated_k = original_candidate_rope(query, key, cos, sin)
            if first:
                save_diagnostic("candidate", "rotated_q", rotated_q)
                save_diagnostic("candidate", "rotated_k", rotated_k)
            return rotated_q, rotated_k
        def capture_append(layer_index, key, value):
            if layer_index == 0:
                save_diagnostic("candidate", "append_k", key)
                save_diagnostic("candidate", "append_v", value)
            mapping = original_append(layer_index, key, value)
            if layer_index == 0:
                save_diagnostic("candidate", "slot_page_ids", mapping.page_ids)
                save_diagnostic("candidate", "slot_offsets", mapping.offsets)
                key_pool, value_pool = engine.executor._owned_kv_manager.store.layer_view(0)
                pages = mapping.page_ids.tolist()
                offsets = mapping.offsets.tolist()
                for name, pool in (("written_k", key_pool), ("written_v", value_pool)):
                    written = torch.stack(
                        [pool[page, :, offset, :] for page, offset in zip(pages, offsets)],
                        dim=1,
                    ).unsqueeze(0)
                    save_diagnostic("candidate", name, written)
            return mapping
        def capture_dispatch(request, *call_args, **call_kwargs):
            first = candidate_dispatch_calls.get(phase[0], 0) == 0
            candidate_dispatch_calls[phase[0]] = candidate_dispatch_calls.get(phase[0], 0) + 1
            if first:
                meta = candidate_meta.setdefault(phase[0], {})
                meta.update({
                    "page_size": int(request.page_size),
                    "gqa_groups": int(request.num_query_heads // request.num_kv_heads),
                    "softmax_scale": float(request.softmax_scale),
                    "causal": bool(request.causal),
                    "provider": engine.executor._owned_kv_manager.dispatcher.provider_name,
                })
                fields = (
                    "query", "flat_block_table", "logical_block_ids",
                    "page_valid_tokens", "block_table_indptr", "sequence_lengths",
                    "query_positions", "query_indptr",
                )
                for name in fields:
                    save_diagnostic("candidate", name, getattr(request, name))
                physical = request.flat_block_table.tolist()
                logical = request.logical_block_ids.tolist()
                valid = request.page_valid_tokens.tolist()
                bounds = request.block_table_indptr.tolist()
                query_bounds = request.query_indptr.tolist()
                sequence = request.sequence_lengths.tolist()
                positions = request.query_positions.tolist()
                all_visible = []
                for query_index, query_position in enumerate(positions):
                    batch_index = next(i for i in range(len(bounds) - 1)
                                       if query_bounds[i] <= query_index < query_bounds[i + 1])
                    visible = []
                    page_tokens = []
                    for block in range(bounds[batch_index], bounds[batch_index + 1]):
                        for page_token in range(request.page_size):
                            logical_position = logical[block] * request.page_size + page_token
                            if (page_token < valid[block]
                                and logical_position < sequence[batch_index]
                                and (not request.causal or logical_position <= query_position)):
                                visible.append(logical_position)
                                page_tokens.append((physical[block], page_token))
                    all_visible.append(visible)
                    for name, pool in (("read_k", request.key_pool_view),
                                       ("read_v", request.value_pool_view)):
                        values = torch.stack(
                            [pool[page, :, offset, :] for page, offset in page_tokens],
                            dim=1,
                        ).unsqueeze(0)
                        save_diagnostic("candidate", name + "_query_{}".format(query_index), values)
                meta["visible_positions"] = all_visible
            result = original_dispatch(request, *call_args, **call_kwargs)
            if first:
                decision = engine.executor._owned_kv_manager.dispatcher.last_decision
                meta["selected_provider"] = decision.get("selected") if decision else None
            return result
        olmoe_engine._rms_norm = capture_candidate_norm
        engine.executor._execute_matrix = capture_candidate_matrix
        engine.executor._apply_rotary_pos_emb = capture_candidate_rope
        engine.executor.kv_cache.append_only = capture_append
        engine.executor._owned_kv_manager.dispatcher.execute = capture_dispatch
        try:
            with torch.inference_mode():
                for step in phases:
                    phase[0] = step
                    token = (ids if step == "prefill" else
                             torch.tensor([[args.decode_id]], device=device))
                    state = engine.executor.finish(engine.run(engine.executor, engine.executor.begin(token)))
                    candidate[stage_key("full_logits")] = cpu_trace(state.logits)
                    candidate[stage_key("topk_values")] = cpu_trace(state.topk_values)
                    candidate[stage_key("topk_indices")] = cpu_trace(state.topk_indices)
                if args.activation_patch_layer0_context is not None:
                    contexts = load_file(str(args.activation_patch_layer0_context))
                    original_candidate = candidate
                    original_diagnostic_tensors = diagnostic_tensors
                    original_diagnostic_layouts = diagnostic_layouts
                    original_attention_output = engine.executor._attention_output
                    candidate = {}
                    diagnostic_tensors = {}
                    diagnostic_layouts = {}
                    engine.executor.kv_cache.clear()
                    def patched_attention_output(layer_index, state):
                        computed = original_attention_output(layer_index, state)
                        if layer_index != 0:
                            return computed
                        context = contexts["reference/" + phase[0] + "/sdpa_output"]
                        context = context.to(device=computed.device, dtype=computed.dtype)
                        return context.transpose(1, 2).reshape_as(computed).contiguous()
                    engine.executor._attention_output = patched_attention_output
                    try:
                        for step in phases:
                            phase[0] = step
                            token = (ids if step == "prefill" else
                                     torch.tensor([[args.decode_id]], device=device))
                            state = engine.executor.finish(
                                engine.run(engine.executor, engine.executor.begin(token)))
                            candidate[stage_key("full_logits")] = cpu_trace(state.logits)
                            candidate[stage_key("topk_values")] = cpu_trace(state.topk_values)
                            candidate[stage_key("topk_indices")] = cpu_trace(state.topk_indices)
                        patched_candidate = candidate
                    finally:
                        engine.executor._attention_output = original_attention_output
                        candidate = original_candidate
                        diagnostic_tensors = original_diagnostic_tensors
                        diagnostic_layouts = original_diagnostic_layouts
        finally:
            olmoe_engine._rms_norm = original_norm
            engine.executor._execute_matrix = original_matrix
            engine.executor._apply_rotary_pos_emb = original_candidate_rope
            engine.executor.kv_cache.append_only = original_append
            engine.executor._owned_kv_manager.dispatcher.execute = original_dispatch
    if patched_candidate is not None:
        # OlmoeStreamingEngine adds the MoE output after the block callback;
        # reconstruct that exact BF16 boundary from the captured operands.
        for values in (candidate, patched_candidate):
            for step in phases:
                prefix = step + "/" if args.decode_id is not None else ""
                residual = values[prefix + "layer_0/attention_hidden"]
                aggregate = values[prefix + "layer_0/aggregate"]
                values[prefix + "layer_1/layer_input"] = cpu_trace(
                    residual.to(aggregate.dtype) + aggregate)
    def tensor_difference(actual, expected):
        if actual.shape != expected.shape:
            return {"shape_equal": False, "actual_shape": list(actual.shape),
                    "expected_shape": list(expected.shape)}
        difference = (actual.float() - expected.float()).abs()
        return {"shape_equal": True, "max_abs_error": float(difference.max()),
                "mean_abs_error": float(difference.mean()),
                "unequal_elements": int((actual != expected).sum())}
    def stored(source, step, name):
        return diagnostic_tensors[source + "/" + step + "/" + name]
    diagnosis = {}
    for step in phases:
        phase[0] = step
        for name, operation in (("raw_q", "q_proj"), ("raw_k", "k_proj"),
                                ("raw_v", "v_proj")):
            save_diagnostic("reference", name,
                            reference[stage_key("layer_0/" + operation)])
        clip = getattr(config, "clip_qkv", None)
        raw_v = stored("reference", step, "raw_v")
        clipped_v = raw_v if clip is None else raw_v.clamp(-float(clip), float(clip))
        save_diagnostic("reference", "clipped_v", clipped_v.view(
            1, raw_v.shape[1], config.num_key_value_heads, -1).transpose(1, 2))
        cache_k = stored("reference", step, "cache_k")
        cache_v = stored("reference", step, "cache_v")
        token_count = stored("candidate", step, "append_k").shape[2]
        save_diagnostic("reference", "current_k", cache_k[:, :, -token_count:, :])
        save_diagnostic("reference", "current_v", cache_v[:, :, -token_count:, :])
        mask_key = "reference/" + step + "/sdpa_mask"
        mask = diagnostic_tensors.get(mask_key)
        sdpa_query_length = stored("reference", step, "sdpa_q").shape[2]
        key_length = stored("reference", step, "sdpa_k").shape[2]
        hf_visible = []
        for query_index in range(sdpa_query_length):
            if mask is not None:
                row = mask[0, 0, query_index if mask.shape[-2] > 1 else 0, :key_length]
                visible = torch.nonzero(
                    row if row.dtype == torch.bool else row >= 0,
                ).flatten().tolist()
            elif hf_meta[step]["sdpa_is_causal"]:
                visible = list(range(min(query_index + 1, key_length)))
            else:
                visible = list(range(key_length))
            hf_visible.append(visible)
        hf_meta[step]["visible_positions"] = hf_visible
        for name in ("position_ids", "cache_position"):
            key = "reference/" + step + "/" + name
            if key in diagnostic_tensors:
                hf_meta[step][name] = diagnostic_tensors[key].tolist()
        comparisons = {}
        names = ("raw_q", "raw_k", "raw_v", "q_norm", "k_norm",
                 "clipped_q", "clipped_k", "clipped_v", "cos", "sin",
                 "rotated_q", "rotated_k")
        for name in names:
            comparisons[name] = tensor_difference(
                stored("candidate", step, name), stored("reference", step, name))
        for name in ("k", "v"):
            comparisons["append_" + name + "_vs_hf_cache"] = tensor_difference(
                stored("candidate", step, "append_" + name),
                stored("reference", step, "current_" + name))
            comparisons["written_" + name + "_vs_append"] = tensor_difference(
                stored("candidate", step, "written_" + name),
                stored("candidate", step, "append_" + name))
            comparisons["written_" + name + "_vs_hf_cache"] = tensor_difference(
                stored("candidate", step, "written_" + name),
                stored("reference", step, "current_" + name))
            visible = candidate_meta[step]["visible_positions"][0]
            hf_cache = stored("reference", step, "cache_" + name)
            comparisons["read_" + name + "_vs_hf_cache"] = tensor_difference(
                stored("candidate", step, "read_" + name + "_query_0"),
                hf_cache[:, :, visible, :])
        query = stored("candidate", step, "query")
        query = query.transpose(0, 1).unsqueeze(0)
        comparisons["request_q_vs_rotated_q"] = tensor_difference(
            query, stored("candidate", step, "rotated_q"))
        comparisons["request_q_vs_hf_q"] = tensor_difference(
            query, stored("reference", step, "rotated_q"))
        comparisons["o_proj_input"] = tensor_difference(
            candidate[stage_key("layer_0/o_proj_input")],
            reference[stage_key("layer_0/o_proj_input")])
        mask_equal = candidate_meta[step]["visible_positions"] == hf_visible
        replay = {"mask_equal": mask_equal}
        key = stored("candidate", step, "read_k_query_0").to(device)
        value = stored("candidate", step, "read_v_query_0").to(device)
        groups = candidate_meta[step]["gqa_groups"]
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
        query_cuda = query.to(device)
        scale = candidate_meta[step]["softmax_scale"]
        with torch.inference_mode():
            scores = torch.matmul(query_cuda.float(), key.float().transpose(-1, -2)) * scale
            weights = torch.softmax(scores, dim=-1)
            fp32_output = torch.matmul(weights, value.float()).to(query_cuda.dtype)
            try:
                with torch.backends.cuda.sdp_kernel(
                    enable_flash=True, enable_math=False, enable_mem_efficient=False,
                ):
                    flash_output = F.scaled_dot_product_attention(
                        query_cuda, key, value, dropout_p=0.0, is_causal=False,
                        scale=scale,
                    )
                replay["flash_success"] = True
                save_diagnostic("candidate", "same_input_flash", flash_output)
            except RuntimeError as error:
                replay["flash_success"] = False
                replay["flash_error"] = str(error)
                flash_output = None
        save_diagnostic("candidate", "same_input_fp32", fp32_output)
        heads = config.num_attention_heads
        head_dim = config.hidden_size // heads
        def attention_heads(source):
            flat = (candidate if source == "candidate" else reference)[
                stage_key("layer_0/o_proj_input")]
            return flat.view(1, flat.shape[1], heads, head_dim).transpose(1, 2)
        generic_output = attention_heads("candidate")
        hf_output = attention_heads("reference")
        replay["generic_vs_hf_actual"] = tensor_difference(generic_output, hf_output)
        replay["generic_vs_fp32_same_input"] = tensor_difference(generic_output, fp32_output.cpu())
        if flash_output is not None:
            replay["generic_vs_flash_same_input"] = tensor_difference(
                generic_output, flash_output.cpu())
            replay["flash_vs_hf_actual"] = tensor_difference(
                flash_output.cpu(), hf_output)
        first_different = next((name for name in names
                                if comparisons[name].get("unequal_elements", 0)), None)
        diagnosis[step] = {
            "hf_attention_class": hf_attention_class,
            "hf": hf_meta[step], "candidate_kernel": candidate_meta[step],
            "visible_positions_equal": mask_equal,
            "comparisons": comparisons,
            "same_input_replay": replay,
            "first_upstream_nonzero": first_different,
        }
    tensor_path = args.output.with_suffix(".safetensors")
    tensor_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(diagnostic_tensors, str(tensor_path))
    if args.capture_logits is not None:
        args.capture_logits.parent.mkdir(parents=True, exist_ok=True)
        save_file({source + "/" + key: values[key].contiguous()
                   for source, values in (("reference", reference), ("candidate", candidate))
                   for key in (("full_logits", "final_norm") if args.decode_id is None else
                               ("prefill/full_logits", "prefill/final_norm",
                                "decode_0/full_logits", "decode_0/final_norm"))}, str(args.capture_logits))
    if args.capture_layer0 is not None:
        captured = {}
        for source, values in (("reference", reference), ("candidate", candidate)):
            for step in phases:
                prefix = step + "/" if args.decode_id is not None else ""
                for key, value in values.items():
                    if key.startswith(prefix + "layer_0/"):
                        captured[source + "/" + prefix + key.removeprefix(
                            prefix + "layer_0/")] = value.contiguous().clone()
        args.capture_layer0.parent.mkdir(parents=True, exist_ok=True)
        save_file(captured, str(args.capture_layer0))
    comparable = {key: value for key, value in candidate.items()
                  if key in reference or "/expert_" in key and not key.endswith("expert_ids")}
    stage_ok, comparisons = compare(reference, comparable, 0.05, 0.05, 10)
    steps = []
    for step in phases:
        prefix = step + "/" if args.decode_id is not None else ""
        wanted_ids = reference[prefix + "topk_indices"].reshape(-1).tolist()
        actual_ids = candidate[prefix + "topk_indices"].reshape(-1).tolist()
        wanted_values = dict(zip(wanted_ids, reference[prefix + "topk_values"].reshape(-1).tolist()))
        actual_values = dict(zip(actual_ids, candidate[prefix + "topk_values"].reshape(-1).tolist()))
        common = set(wanted_values) & set(actual_values)
        aligned_error = max((abs(wanted_values[i] - actual_values[i]) for i in common), default=None)
        full_error = (reference[prefix + "full_logits"].float()
                      - candidate[prefix + "full_logits"].float()).abs()
        steps.append({"step": step, "top1_equal": wanted_ids[:1] == actual_ids[:1],
                      "topk_set_equal": set(wanted_ids) == set(actual_ids),
                      "topk_order_equal": wanted_ids == actual_ids,
                      "same_id_topk_max_abs_error": aligned_error,
                      "topk_atol_only": len(common) == len(wanted_ids)
                      and aligned_error <= 0.05,
                      "full_logits_atol_only": bool((full_error <= 0.05).all()),
                      "full_logits_max_abs_error": float(full_error.max()),
                      "full_logits_over_atol": int((full_error > 0.05).sum())})
    routing = []
    for step in phases:
        prefix = step + "/" if args.decode_id is not None else ""
        for layer_id in range(config.num_hidden_layers):
            key = prefix + "layer_{}/expert_ids".format(layer_id)
            routing.append({"step": step, "layer": layer_id,
                            "reference_ids": reference[key].reshape(-1).tolist(),
                            "candidate_ids": candidate[key].reshape(-1).tolist(),
                            "ids_equal": bool(torch.equal(reference[key], candidate[key]))})
    ok = stage_ok and all(item["topk_atol_only"] and item["topk_order_equal"]
                          and item["full_logits_atol_only"] for item in steps)
    report = {"ok": ok, "checkpoint": str(args.checkpoint.resolve()),
              "candidate_attention_backend": (
                  "page_local_sdpa_diagnostic" if args.page_local_sdpa else "original_default"),
              "input_ids": [args.token_id], "decode_ids": (
                  [] if args.decode_id is None else [args.decode_id]),
              "atol": 0.05, "rtol": 0.05,
              "scope": "real_weights_per_layer_diagnostic_no_performance",
              "steps": steps, "routing": routing,
              "comparisons": comparisons,
              "attention_diagnosis": diagnosis,
              "attention_tensors": str(tensor_path),
              "attention_tensor_layouts": diagnostic_layouts}
    if args.norm_report is not None:
        report["rmsnorm_independent"] = json.loads(args.norm_report.read_text())
    if patched_candidate is not None:
        stages = (
            "layer_0/o_proj_output", "layer_0/attention_hidden",
            "layer_0/post_attention_norm", "layer_1/layer_input",
            "layer_1/input", "layer_2/router_logits",
            "layer_2/expert_ids", "layer_3/input", "full_logits",
        )
        def patch_comparison(actual, expected):
            result = tensor_difference(actual, expected)
            if result["shape_equal"]:
                difference = (actual.float() - expected.float()).abs()
                integer = not torch.is_floating_point(expected)
                failed = (actual != expected) if integer else (
                    difference > 0.05 + 0.05 * expected.float().abs())
                result["failed_elements_original_tolerance"] = int(failed.sum())
            return result
        patch_steps = {}
        for step in phases:
            prefix = step + "/" if args.decode_id is not None else ""
            values = {}
            for stage in stages:
                key = prefix + stage
                values[stage] = {
                    "original_vs_hf": patch_comparison(candidate[key], reference[key]),
                    "patched_vs_hf": patch_comparison(patched_candidate[key], reference[key]),
                    "patched_vs_original": patch_comparison(patched_candidate[key], candidate[key]),
                }
            def router_topk(source):
                logits = source[prefix + "layer_2/router_logits"].float().reshape(-1)
                scores, indices = torch.topk(logits, config.num_experts_per_tok + 1)
                ranked = source[prefix + "layer_2/expert_ids"].reshape(-1).tolist()
                return {
                    "topk_logits": scores[:-1].tolist(),
                    "topk_logit_ids": indices[:-1].tolist(),
                    "boundary_next_id": int(indices[-1]),
                    "boundary_next_logit": float(scores[-1]),
                    "topk_boundary_margin": float(scores[-2] - scores[-1]),
                    "ranked_expert_ids": ranked,
                    "expert_id_set": sorted(set(ranked)),
                }
            patch_steps[step] = {
                "stages": values,
                "router_layer_2": {
                    "hf": router_topk(reference),
                    "original": router_topk(candidate),
                    "patched": router_topk(patched_candidate),
                },
            }
        report["activation_patching"] = {
            "diagnostic_only": True,
            "injection": "HF layer-0 SDPA context replaces Cascade o_proj input after the original paged KV attention call",
            "context_source": str(args.activation_patch_layer0_context),
            "original_production_strict_ok": bool(ok),
            "steps": patch_steps,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": ok, "failed": [key for key, value in comparisons.items()
                                      if not value["ok"]], "output": str(args.output)}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
