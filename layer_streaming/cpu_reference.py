"""Explicit, checkpoint-validated CPU reference generation for tiny fixtures."""

import torch
from transformers import AutoModelForCausalLM

from .adapter import ExecutionPolicy, adapter_for_config


def run_cpu_reference(checkpoint, config, tokenizer, prompt, *, max_new_tokens,
                      top_k):
    """Run the HF equation on CPU; never report this as workstation streaming."""
    model_type = getattr(config, "model_type", None)
    if model_type not in {"llama", "olmoe"}:
        raise ValueError("CPU reference supports Llama and OLMoE only")
    adapter = adapter_for_config(config)
    policy = ExecutionPolicy.from_config(config)
    plan = adapter.build_execution_plan(config, policy)
    adapter.validate_checkpoint(checkpoint, config, policy).raise_for_error()
    if not 1 <= top_k <= plan.geometry.vocab_size:
        raise ValueError("top_k is outside vocabulary range")
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded.input_ids
    if input_ids.numel() < 1:
        raise ValueError("tokenizer produced an empty prompt")
    if input_ids.shape[1] + max_new_tokens > plan.geometry.max_position_embeddings:
        raise ValueError("CPU reference request exceeds model context")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, torch_dtype=torch.bfloat16,
    ).cpu().eval()
    generated = []
    topk = []
    cache = None
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                output = model(input_ids=input_ids, past_key_values=cache,
                               use_cache=True)
                logits = output.logits[:, -1].float()
                values, indices = torch.topk(logits, top_k, dim=-1)
                token = int(indices[0, 0])
                generated.append(token)
                topk.append({"indices": indices[0].tolist(),
                             "values": values[0].tolist()})
                input_ids = torch.tensor([[token]], dtype=torch.long)
                cache = output.past_key_values
    finally:
        del model
    return {
        "backend": "cpu_reference_hf",
        "model_type": model_type,
        "prompt": prompt,
        "generated_token_ids": generated,
        "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
        "topk_per_step": topk,
        "plan": {"host_weight_bytes": plan.host_arena_bytes,
                 "transfer_units": len(plan.units)},
    }
