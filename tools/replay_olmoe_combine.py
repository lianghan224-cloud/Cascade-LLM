#!/usr/bin/env python3
"""Replay captured OLMoE aggregation without loading a model."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from layer_streaming.moe.dispatch import ExpertDispatcher


def hf_ordered(outputs, expert_ids, token_ids, routing_slots, weights, token_count):
    """Transformers 4.45.2: expert ID order, BF16 multiply, BF16 index_add_."""
    result = torch.zeros((token_count, outputs.shape[-1]), dtype=outputs.dtype,
                         device=outputs.device)
    for expert_id in sorted(set(expert_ids.tolist())):
        rows = (expert_ids == expert_id).nonzero().flatten().tolist()
        rows.sort(key=lambda row: (int(routing_slots[row]), int(token_ids[row])))
        selected = torch.tensor(rows, dtype=torch.long, device=outputs.device)
        weighted = outputs.index_select(0, selected) * weights.index_select(0, selected)[:, None]
        result.index_add_(0, token_ids.index_select(0, selected), weighted.to(result.dtype))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    values = load_file(str(args.capture), device="cpu")
    required = ("candidate/assignment_expert_ids", "candidate/assignment_token_ids",
                "candidate/assignment_routing_slots", "candidate/assignment_weights",
                "candidate/assignment_outputs", "candidate/weighted_outputs",
                "candidate/aggregate_flat", "reference/aggregate")
    missing = set(required) - values.keys()
    if missing:
        raise ValueError("capture missing " + ", ".join(sorted(missing)))
    device = torch.device(args.device)
    ids = values["candidate/assignment_expert_ids"].to(device)
    token_ids = values["candidate/assignment_token_ids"].to(device)
    slots = values["candidate/assignment_routing_slots"].to(device)
    weights = values["candidate/assignment_weights"].to(device)
    outputs = values["candidate/assignment_outputs"].to(device)
    reference = values["reference/aggregate"].reshape(-1, outputs.shape[-1]).to(device)
    token_count = int(reference.shape[0])
    plan = SimpleNamespace(assignment_count=int(ids.numel()), assignment_weights=weights,
                           assignment_expert_ids=ids,
                           assignment_token_ids=token_ids,
                           assignment_routing_slots=slots, token_count=token_count)
    with torch.inference_mode():
        current = ExpertDispatcher.combine(outputs, plan, output_dtype=outputs.dtype)
        production_ordered = ExpertDispatcher.combine_olmoe_ordered(
            outputs, plan, ids.tolist(), output_dtype=outputs.dtype)
        ordered = hf_ordered(outputs, ids, token_ids, slots, weights, token_count)
        fp32 = torch.zeros_like(reference, dtype=torch.float32)
        fp32.index_add_(0, token_ids, outputs.float() * weights.float()[:, None])
        fp32 = fp32.to(outputs.dtype)
    def difference(a, b):
        delta = (a.float() - b.float()).abs()
        return {"max_abs_error": float(delta.max()),
                "unequal_elements": int((a != b).sum()),
                "shape": list(a.shape), "dtype": str(a.dtype)}
    mapping = []
    for row in range(ids.numel()):
        token, slot, expert = int(token_ids[row]), int(slots[row]), int(ids[row])
        if int(values["candidate/expert_ids"][token, slot]) != expert:
            raise AssertionError("expert ID mapping differs at assignment {}".format(row))
        if values["candidate/routing_weights"][token, slot] != values["candidate/assignment_weights"][row]:
            raise AssertionError("routing weight mapping differs at assignment {}".format(row))
        mapping.append({"row": row, "token": token, "slot": slot, "expert": expert,
                        "weight": float(weights[row])})
    report = {"capture": str(args.capture), "device": str(device), "mapping": mapping,
              "captured_weighted_vs_replay": difference(
                  values["candidate/weighted_outputs"].to(device), outputs * weights[:, None]),
              "captured_current_vs_replay": difference(
                  values["candidate/aggregate_flat"].to(device), current),
              "current_vs_hf": difference(current, reference),
              "production_ordered_vs_hf": difference(production_ordered, reference),
              "production_ordered_vs_independent": difference(production_ordered, ordered),
              "ordered_vs_hf": difference(ordered, reference),
              "fp32_vs_hf": difference(fp32, reference),
              "current_vs_ordered": difference(current, ordered)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "mapping"}, indent=2))


if __name__ == "__main__":
    main()
