#!/usr/bin/env python3
"""Replay resident and captured streamed OLMoE LM Head on identical final states."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from layer_streaming.providers.generic_cuda import deterministic_lm_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", default="prefill")
    args = parser.parse_args()
    captured = load_file(str(args.capture), device="cpu")
    prefix = "" if "candidate/final_norm" in captured else args.phase + "/"
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    name = "lm_head.weight"
    with safe_open(str(args.checkpoint / index["weight_map"][name]),
                   framework="pt", device="cpu") as source:
        weight = source.get_tensor(name).to("cuda:0")
    logits_name = "full_logits" if not prefix else "logits"
    reference_input = captured["reference/" + prefix + "final_norm"].to("cuda:0")
    candidate_input = captured["candidate/" + prefix + "final_norm"].to("cuda:0")
    reference_logits = captured["reference/" + prefix + logits_name].to("cuda:0")
    streamed_logits = captured["candidate/" + prefix + logits_name].to("cuda:0")
    with torch.inference_mode():
        resident = deterministic_lm_head(candidate_input, weight)
        hf_same_input = F.linear(reference_input, weight)

    def stats(actual, wanted):
        error = (actual.float() - wanted.float()).abs()
        return {"max_abs_error": float(error.max()), "unequal_elements": int((actual.float() != wanted.float()).sum()),
                "over_0_05": int((error > 0.05).sum())}

    row_bytes = weight.shape[1] * weight.element_size()
    chunk_rows = 4 * 1024 ** 2 // row_bytes
    boundaries = sorted({i for boundary in range(chunk_rows, weight.shape[0], chunk_rows)
                         for i in (boundary - 1, boundary)})
    boundary_error = (resident.float() - streamed_logits.float()).abs()[..., boundaries]
    report = {"checkpoint": str(args.checkpoint.resolve()), "capture": str(args.capture),
              "reference_logits_dtype": str(reference_logits.dtype),
              "streamed_logits_dtype": str(streamed_logits.dtype),
              "resident_output_dtype": str(resident.dtype),
              "weight_dtype": str(weight.dtype), "chunk_rows": chunk_rows,
              "chunk_boundary_count": len(boundaries),
              "chunk_boundary_max_abs_error": float(boundary_error.max()),
              "resident_vs_streamed_same_input": stats(resident, streamed_logits),
              "resident_vs_hf_same_input": stats(resident, hf_same_input),
              "hf_linear_vs_reference_same_input": stats(hf_same_input, reference_logits),
              "final_norm_input_difference": stats(candidate_input, reference_input)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
