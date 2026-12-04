#!/usr/bin/env python3
"""Compare captured Cascade logits at sampled steps with independent HF logits."""

import argparse
import json
import math
from pathlib import Path


def compare(cascade, reference, atol):
    checkpoint = cascade.get("checkpoint") or cascade.get("model", {}).get("checkpoint")
    input_ids = cascade.get("input_ids") or cascade.get("generation", {}).get("input_ids")
    if not checkpoint or str(Path(checkpoint).resolve()) != str(Path(reference["checkpoint"]).resolve()):
        raise ValueError("checkpoint paths differ")
    if not input_ids or input_ids != reference["input_ids"]:
        raise ValueError("raw input token IDs differ")
    generated = (cascade.get("generated_token_ids") or
                 cascade.get("generation", {}).get("generated_token_ids"))
    if generated is not None and list(reference.get("decode_ids", ())) != generated[:-1]:
        raise ValueError("reference decode token IDs differ from Cascade generation")
    steps = cascade.get("diagnostic_step_topk")
    expected = reference.get("diagnostic_step_topk")
    if not steps or not expected or len(steps) != len(expected):
        raise ValueError("matching per-step Top-k logits are required")
    records = []
    for index, (actual, wanted) in enumerate(zip(steps, expected)):
        if (len(actual["values"]) != len(wanted["values"])
                or len(actual["indices"]) != len(wanted["indices"])):
            raise ValueError("Top-k width differs at step {}".format(index))
        if (len(set(actual["indices"])) != len(actual["indices"])
                or len(set(wanted["indices"])) != len(wanted["indices"])):
            raise ValueError("duplicate Top-k token ID at step {}".format(index))
        if not all(math.isfinite(value) for value in actual["values"] + wanted["values"]):
            raise ValueError("non-finite Top-k logit at step {}".format(index))
        actual_by_id = dict(zip(actual["indices"], actual["values"]))
        wanted_by_id = dict(zip(wanted["indices"], wanted["values"]))
        shared = sorted(actual_by_id.keys() & wanted_by_id.keys())
        errors = [abs(actual_by_id[token] - wanted_by_id[token]) for token in shared]
        records.append({"step": index,
                        "top1_equal": actual["indices"][0] == wanted["indices"][0],
                        "ordered_topk_equal": actual["indices"] == wanted["indices"],
                        "shared_token_ids": shared,
                        "max_topk_abs_error": max(errors) if errors else None,
                        "within_atol": len(shared) == len(actual["indices"])
                        and max(errors) <= atol})
    return {"checkpoint": checkpoint, "input_ids": input_ids,
            "compared_steps": len(records), "topk_width": len(steps[0]["values"]),
            "atol": atol, "ok": all(item["ordered_topk_equal"] and item["within_atol"]
                                    for item in records), "steps": records,
            "scope": "sampled_topk_logits_only_not_full_vocabulary"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cascade", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.atol < 0:
        parser.error("atol must be nonnegative")
    report = compare(json.loads(args.cascade.read_text()),
                     json.loads(args.reference.read_text()), args.atol)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "compared_steps": report["compared_steps"],
                      "output": str(args.output)}))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
