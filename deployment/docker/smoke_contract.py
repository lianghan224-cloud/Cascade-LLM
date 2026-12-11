"""Validate only observable base-smoke facts; this is not a logits qualification."""
import math


def validate_smoke_report(report, outputs=4, vocab_size=128256):
    if not isinstance(report, dict) or not isinstance(report.get("generation"), dict):
        raise ValueError("missing generation report")
    generation = report["generation"]
    prompt = generation.get("input_ids")
    tokens = generation.get("generated_token_ids")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("missing input IDs")
    if not isinstance(tokens, list) or len(tokens) != outputs:
        raise ValueError("wrong generated token count")
    if any(type(x) is not int or not 0 <= x < vocab_size for x in prompt + tokens):
        raise ValueError("invalid token ID")
    steps = report.get("diagnostic_step_topk")
    if not isinstance(steps, list) or len(steps) != outputs:
        raise ValueError("missing per-step Top-K evidence")
    for token, step in zip(tokens, steps):
        if not isinstance(step, dict):
            raise ValueError("invalid step evidence")
        ids, values = step.get("indices"), step.get("values")
        if (not isinstance(ids, list) or len(ids) != 1
                or type(ids[0]) is not int or ids[0] != token
                or not isinstance(values, list) or len(values) != 1):
            raise ValueError("greedy Top-1 evidence mismatch")
        if type(values[0]) not in (int, float) or not math.isfinite(values[0]):
            raise ValueError("non-finite sampled logits")
    return "BASE_MODEL_SMOKE_PASS_ONLY"
