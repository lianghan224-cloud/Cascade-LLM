#!/usr/bin/env python3
"""Compare real OLMoE routing, Experts, aggregate and logits by layer."""

import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine
from layer_streaming.policy_resolution import resolve_execution_policy
from tools.compare_reference import compare, cpu_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-id", type=int, default=12092)
    parser.add_argument("--decode-id", type=int)
    parser.add_argument("--capture-layer0", type=Path)
    parser.add_argument("--capture-logits", type=Path)
    parser.add_argument("--page-local-sdpa", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    ids = torch.tensor([[args.token_id]], dtype=torch.long, device=device)
    phases = ("prefill", "decode_0") if args.decode_id is not None else ("prefill",)
    phase = ["prefill"]
    def stage_key(name):
        return (phase[0] + "/" if args.decode_id is not None else "") + name
    reference = {}
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        low_cpu_mem_usage=True, local_files_only=True).eval()
    hooks = []
    hooks.append(model.model.norm.register_forward_hook(
        lambda module, inputs, output: reference.__setitem__(stage_key("final_norm"), cpu_trace(output))))
    for layer_id, layer in enumerate(model.model.layers):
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
    with torch.inference_mode():
        output = model(ids, use_cache=args.decode_id is not None)
        def record_reference(output):
            ref_values, ref_indices = torch.topk(output.logits[:, -1:, :].float(), 10, dim=-1)
            reference[stage_key("full_logits")] = cpu_trace(output.logits)
            reference[stage_key("topk_values")] = cpu_trace(ref_values)
            reference[stage_key("topk_indices")] = cpu_trace(ref_indices)
        record_reference(output)
        if args.decode_id is not None:
            cache = output.past_key_values
            phase[0] = "decode_0"
            output = model(torch.tensor([[args.decode_id]], device=device),
                           past_key_values=cache, use_cache=True)
            record_reference(output)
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
    def capture(layer_id, stage, tensor):
        candidate[stage_key("layer_{}/{}".format(layer_id, stage))] = cpu_trace(tensor)
    def capture_executor(stage, layer_id, tensor):
        if stage == "final_norm":
            candidate[stage_key("final_norm")] = cpu_trace(tensor)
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
        with torch.inference_mode():
            for step in phases:
                phase[0] = step
                token = (ids if step == "prefill" else
                         torch.tensor([[args.decode_id]], device=device))
                state = engine.executor.finish(engine.run(engine.executor, engine.executor.begin(token)))
                candidate[stage_key("full_logits")] = cpu_trace(state.logits)
                candidate[stage_key("topk_values")] = cpu_trace(state.topk_values)
                candidate[stage_key("topk_indices")] = cpu_trace(state.topk_indices)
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
            for key, value in values.items():
                if key.startswith("layer_0/"):
                    captured[source + "/" + key.removeprefix("layer_0/")] = value.contiguous()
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
              "comparisons": comparisons}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": ok, "failed": [key for key, value in comparisons.items()
                                      if not value["ok"]], "output": str(args.output)}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
