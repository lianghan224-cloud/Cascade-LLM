#!/usr/bin/env python3
"""Compare real OLMoE one-token routing, Experts and aggregate by layer."""

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine
from layer_streaming.policy_resolution import resolve_execution_policy
from tools.compare_reference import compare, cpu_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-id", type=int, default=12092)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    ids = torch.tensor([[args.token_id]], dtype=torch.long, device=device)
    reference = {}
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        low_cpu_mem_usage=True, local_files_only=True).eval()
    hooks = []
    for layer_id, layer in enumerate(model.model.layers):
        def pre(module, inputs, index=layer_id):
            del module
            reference["layer_{}/input".format(index)] = cpu_trace(
                inputs[0].reshape(-1, inputs[0].shape[-1]))
        def post(module, inputs, output, index=layer_id):
            del module, inputs
            reference["layer_{}/aggregate".format(index)] = cpu_trace(output[0])
            reference["layer_{}/router_logits".format(index)] = cpu_trace(output[1])
        hooks.append(layer.mlp.register_forward_pre_hook(pre))
        hooks.append(layer.mlp.register_forward_hook(post))
        for expert_id, expert in enumerate(layer.mlp.experts):
            def expert_post(module, inputs, output, index=layer_id, selected=expert_id):
                del module, inputs
                if output.numel():
                    reference["layer_{}/expert_{}".format(index, selected)] = cpu_trace(output)
            hooks.append(expert.register_forward_hook(expert_post))
    with torch.inference_mode():
        output = model(ids, use_cache=False)
        ref_values, ref_indices = torch.topk(output.logits[:, -1:, :].float(), 10, dim=-1)
        reference["topk_values"] = cpu_trace(ref_values)
        reference["topk_indices"] = cpu_trace(ref_indices)
    for handle in hooks:
        handle.remove()
    del hooks, model, output
    gc.collect()
    torch.cuda.empty_cache()
    for layer_id in range(config.num_hidden_layers):
        logits = reference["layer_{}/router_logits".format(layer_id)]
        weights, expert_ids = torch.topk(
            torch.softmax(logits.float(), dim=-1), config.num_experts_per_tok, dim=-1)
        if config.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        reference["layer_{}/expert_ids".format(layer_id)] = expert_ids
        reference["layer_{}/routing_weights".format(layer_id)] = weights.to(torch.bfloat16)
    candidate = {}
    def capture(layer_id, stage, tensor):
        candidate["layer_{}/{}".format(layer_id, stage)] = cpu_trace(tensor)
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
        with torch.inference_mode():
            state = engine.executor.finish(engine.run(engine.executor, engine.executor.begin(ids)))
            candidate["topk_values"] = cpu_trace(state.topk_values)
            candidate["topk_indices"] = cpu_trace(state.topk_indices)
    stage_ok, comparisons = compare(reference, candidate, 0.05, 0.05, 10)
    topk_atol_only = bool(torch.all(
        (reference["topk_values"].float() - candidate["topk_values"].float()).abs() <= 0.05))
    routing = []
    for layer_id in range(config.num_hidden_layers):
        key = "layer_{}/expert_ids".format(layer_id)
        routing.append({"layer": layer_id,
                        "reference_ids": reference[key].reshape(-1).tolist(),
                        "candidate_ids": candidate[key].reshape(-1).tolist(),
                        "ids_equal": bool(torch.equal(reference[key], candidate[key]))})
    ok = stage_ok and topk_atol_only
    report = {"ok": ok, "checkpoint": str(args.checkpoint.resolve()),
              "input_ids": [args.token_id], "atol": 0.05, "rtol": 0.05,
              "scope": "one_token_real_weights_per_layer_diagnostic_no_performance",
              "topk_atol_only": topk_atol_only, "routing": routing,
              "comparisons": comparisons}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": ok, "failed": [key for key, value in comparisons.items()
                                      if not value["ok"]], "output": str(args.output)}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
