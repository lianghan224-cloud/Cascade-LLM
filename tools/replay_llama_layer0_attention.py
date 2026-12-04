#!/usr/bin/env python3
"""Replay Llama layer-0 attention on fixed real weights without the full model."""

import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

from layer_streaming.kv.api import RequestKVCacheV1
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.llama31 import _rms_norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--attention-backend", default="generic_cuda")
    parser.add_argument("--prefill-backend", default="reference_paged_exact")
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    captured = {}
    def load(name, rows=None):
        with safe_open(str(args.checkpoint / index["weight_map"][name]),
                       framework="pt", device="cpu") as source:
            value = source.get_tensor(name)
            if rows is not None:
                value = value[rows]
            return value.to(device)
    embedding = load("model.embed_tokens.weight", [128000, 9906, 11])
    norm_weight = load("model.layers.0.input_layernorm.weight")
    weights = {op: load("model.layers.0.self_attn.{}.weight".format(op))
               for op in ("q_proj", "k_proj", "v_proj")}
    head_dim = config.hidden_size // config.num_attention_heads
    groups = config.num_attention_heads // config.num_key_value_heads
    rotary = LlamaRotaryEmbedding(config=config, device=device)
    def save(name, value):
        captured[name] = value.detach().cpu().contiguous().clone()
    def project(rows, positions, phase):
        hidden = embedding[rows].unsqueeze(0)
        normalized = _rms_norm(hidden, norm_weight, config.rms_norm_eps)
        save(phase + "/input_norm", normalized)
        values = {}
        for op, heads in (("q_proj", config.num_attention_heads),
                          ("k_proj", config.num_key_value_heads),
                          ("v_proj", config.num_key_value_heads)):
            projected = F.linear(normalized, weights[op])
            value = projected.view(1, len(rows), heads, head_dim).transpose(1, 2)
            save(phase + "/" + op, value)
            values[op] = value
        position_ids = torch.tensor([positions], dtype=torch.long, device=device)
        cos, sin = rotary(values["v_proj"], position_ids)
        query, key = apply_rotary_pos_emb(values["q_proj"], values["k_proj"], cos, sin)
        for name, value in (("position_ids", position_ids), ("cos", cos),
                            ("sin", sin), ("rotated_q", query),
                            ("rotated_k", key), ("value", values["v_proj"])):
            save(phase + "/" + name, value)
        return query, key, values["v_proj"], position_ids
    def stats(a, b):
        delta = (a.float() - b.float()).abs()
        return {"max_abs_error": float(delta.max()),
                "unequal_elements": int((a != b).sum())}
    def layout(value):
        return {"shape": list(value.shape), "stride": list(value.stride()),
                "dtype": str(value.dtype)}
    def explicit(q, k, v, positions):
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(head_dim)
        valid = torch.arange(k.shape[-2], device=device)[None, :] <= positions[:, None]
        scores.masked_fill_(~valid[None, None, :, :], -float("inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, v.float()).to(q.dtype)
    report = {"input_ids": [128000, 9906], "decode_ids": [11],
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "hf_attention": "LlamaSdpaAttention/torch.scaled_dot_product_attention",
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "reduced_bf16": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
              "flash_sdpa_enabled": torch.backends.cuda.flash_sdp_enabled(),
              "mem_efficient_sdpa_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
              "math_sdpa_enabled": torch.backends.cuda.math_sdp_enabled(),
              "phases": {}}
    runtime = PagedKVRuntime(
        layer_count=1, num_query_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads, head_dim=head_dim,
        page_count=1, page_size=16, dtype=torch.bfloat16, device=device,
        policy=KVPolicy(attention_backend=args.attention_backend, page_size=16, dtype="bf16"),
        prefill_backend=args.prefill_backend,
        allow_reference=args.attention_backend in {
            "reference_paged_exact", "legacy_gather_sdpa_reference"})
    cache = RequestKVCacheV1(runtime, runtime.create_request(3))
    try:
        report["kv_capability"] = runtime.capability()
        for phase, rows, positions in (("prefill", [0, 1], [0, 1]),
                                       ("decode_0", [2], [2])):
            with torch.inference_mode():
                q, k, v, pos = project(rows, positions, phase)
                past = cache.sequence_length()
                cache.append_only(0, k, v)
                page = cache.state.block_table.physical_page_ids()[0]
                key_pool, value_pool = runtime.store.layer_view(0)
                length = past + len(rows)
                read_k = key_pool[page, :, :length, :].unsqueeze(0)
                read_v = value_pool[page, :, :length, :].unsqueeze(0)
                save(phase + "/read_k", read_k)
                save(phase + "/read_v", read_v)
                wanted_k = (k if past == 0 else torch.cat((previous_k, k), dim=2))
                wanted_v = (v if past == 0 else torch.cat((previous_v, v), dim=2))
                previous_k, previous_v = wanted_k, wanted_v
                repeated_k = wanted_k.repeat_interleave(groups, dim=1)
                repeated_v = wanted_v.repeat_interleave(groups, dim=1)
                hf = F.scaled_dot_product_attention(
                    q, repeated_k, repeated_v, dropout_p=0.0,
                    is_causal=(past == 0 and len(rows) > 1))
                cascade = cache.attend(0, q, kv_groups=groups, position_ids=pos)
                fp32 = explicit(q, repeated_k, repeated_v, pos[0])
                for name, value in (("hf", hf), ("cascade", cascade), ("fp32", fp32)):
                    save(phase + "/attention_" + name, value)
                report["phases"][phase] = {
                    "position_ids": positions, "past_length": past,
                    "effective_kv_length": length, "page_id": page,
                    "gqa_groups": groups, "scale": 1 / math.sqrt(head_dim),
                    "mask": "causal" if past == 0 else "all history visible",
                    "q_layout": layout(q), "k_layout": layout(k),
                    "v_layout": layout(v), "read_k_layout": layout(read_k),
                    "read_v_layout": layout(read_v),
                    "write_read_k": stats(read_k, wanted_k),
                    "write_read_v": stats(read_v, wanted_v),
                    "cascade_vs_hf_same_input": stats(cascade, hf),
                    "fp32_vs_hf_same_input": stats(fp32, hf),
                    "cascade_vs_fp32_same_input": stats(cascade, fp32),
                }
    finally:
        cache.close()
        runtime.close()
    args.tensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(captured, str(args.tensors))
    report["tensors"] = str(args.tensors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phases": report["phases"], "tensors": str(args.tensors)}, indent=2))


if __name__ == "__main__":
    main()
