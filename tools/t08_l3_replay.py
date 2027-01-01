"""Verify externally pinned, offline full-vocabulary HF/Cascade CUDA captures.

This process never starts a model or authenticates the live device. The caller
also reviews the original tokenizer, execution and delivery evidence.
"""
import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import re

from . import t08_l3_score as score
from .practical_device import require
from .t07_selection import digest
from .t08_l3 import save
from .t08_model import _object
from .t08_policy import VERSION, limits, row_check
from .practical_quality import PHASES, summarize


ACTORS = ("hf", "candidate")
SCHEMA = "cascade.t08.l3.replay.v1"


def _read(path, pin):
    require(path.is_file() and not path.is_symlink(), "missing or linked evidence")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "different capture or registration")
    return _object(raw)


def _hash(path):
    require(path.is_file() and not path.is_symlink(), "missing or linked input")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identity():
    package = Path(__file__).parent
    modules = ("t08_l3_replay", "t08_l3_score", "t08_l3", "t08_model", "practical_device",
               "practical_score", "practical_quality", "t08_policy", "t07_selection")
    return digest(dict(policy=VERSION, modules={m: _hash(package / (m + ".py")) for m in modules}))


def _ids(values, vocab):
    return type(values) is list and all(type(i) is int and 0 <= i < vocab for i in values)


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_plan(plan):
    v, n = plan["vocab_size"], plan["max_new_tokens"]
    stops, target = plan["eos_ids"], plan["target_ids"]
    require(plan["schema"] == SCHEMA and plan["policy"] == VERSION and plan["dtype"] == "bf16"
            and all(type(plan[k]) is str and plan[k].strip() for k in ("id", "prompt"))
            and _pin(plan["model_sha256"]) and _pin(plan["tokenizer_sha256"])
            and type(v) is type(n) is int and v >= 10 and n > 0
            and _ids(plan["prompt_ids"], v) and plan["prompt_ids"]
            and _ids(stops, v) and len(stops) == len(set(stops))
            and _ids(target, v) and not set(target[:-1]).intersection(stops)
            and (plan["answer"] is None or type(plan["answer"]) is str and plan["answer"].strip())
            and ((plan["mode"] == "teacher" and len(target) == n)
                 or (plan["mode"] == "greedy" and not target)), "wrong L3 capture protocol")


def check_actor(plan, pin, actor, raw):
    v = plan["vocab_size"]
    values = raw["tokens"]
    require(raw["actor"] == actor and raw["plan_sha256"] == pin
            and all(raw[k] == plan[k] for k in ("model_sha256", "tokenizer_sha256", "dtype"))
            and _ids(raw["prompt_ids"], v) and raw["prompt_ids"] == plan["prompt_ids"]
            and _ids(values, v) and _pin(raw["logits_sha256"]) and type(raw["text"]) is str
            and type(raw["device"]) is str and re.fullmatch("cuda:(0|[1-9][0-9]*)", raw["device"])
            and type(raw["backend"]) is str and raw["backend"].strip(), "wrong actor or input")
    if plan["mode"] == "greedy":
        if plan["eos_ids"]:
            obs = score.delivered(values, plan["eos_ids"], plan["max_new_tokens"], v)
        else:
            require(len(values) == plan["max_new_tokens"], "incomplete fixed-length delivery")
            obs = dict(length=len(values), reason="length", empty_eos=False,
                       repeated_bigrams=len(values)-1-len(set(zip(values, values[1:]))))
        n = len(values)
        expected = plan["answer"]
        obs["answer_match"] = None if expected is None else raw["text"].strip() == expected.strip()
    else:
        require(values == plan["target_ids"][:-1] and raw["text"] == "", "wrong teacher input")
        n = len(values) + 1
        obs = dict(length=n, reason="teacher", answer_match=None)
    start = len(plan["prompt_ids"]) - 1
    positions = raw["positions"]
    require(raw["stop"] == obs["reason"] and type(positions) is list
            and all(type(i) is int for i in positions) and positions == list(range(start, start+n)),
            "wrong next-token alignment, count or stop")
    if "predicted_ids" in raw:
        require(_ids(raw["predicted_ids"], v) and len(raw["predicted_ids"]) == n, "wrong prediction count")
    return obs


def _rows(x, info, i, plan):
    import torch
    value = x.get_tensor(str(i))
    require(value.shape == (plan["vocab_size"],) and value.dtype == torch.float32
            and value.device.type == "cpu" and torch.isfinite(value).all().item(), "invalid logit row")
    observed = int(value.argmax())
    if plan["mode"] == "greedy":
        require(info["tokens"][i] == observed, "delivered token differs from greedy prediction")
    if "predicted_ids" in info:
        require(info["predicted_ids"][i] == observed, "wrong recorded prediction")
    return value


def _compare(plan, raw, files):
    from .practical_score import measure
    greedy = plan["mode"] == "greedy"
    labels = raw["hf"]["tokens"] if greedy else plan["target_ids"]
    counts = {k: len(raw[k]["positions"]) for k in ACTORS}
    rows, suffix, losses = [], [], {k: [] for k in ACTORS}
    split = None
    for i in range(max(counts.values())):
        pair = {k: _rows(files[k], raw[k], i, plan) for k in ACTORS if i < counts[k]}
        if split is not None:
            suffix.append(dict(index=i, predictions={k: int(t.argmax()) for k, t in pair.items()}))
            continue
        require(len(pair) == 2, "incomplete delivery before first divergence")
        metric = measure(pair["candidate"], pair["hf"], evidence=True)
        metric.update(index=i, position=raw["hf"]["positions"][i], label=labels[i],
                      policy=VERSION, phase="prefill" if not i else "decode")
        row_check(metric)
        rows.append(metric)
        if greedy and metric["hf"] != metric["candidate"]:
            split = i
        for k in ACTORS:
            losses[k].append(score.loss(pair[k].tolist(), labels[i], plan["vocab_size"]))
    phases = {}
    for phase in PHASES:
        group = [r for r in rows if r["phase"] == phase]
        stats = summarize(group)
        bad = sum(r["outside64"] for r in group)
        phases[phase] = dict(stats=stats, outside=bad, reasons=limits(stats, bad) if stats else ["missing"])
    result = {k: dict(score.summary(losses[k]), nll=losses[k]) for k in ACTORS}
    result["candidate_minus_hf"] = score.paired(result["hf"], result["candidate"])
    result["labels"] = "hf_next_token_same_prefix" if greedy else "registered_teacher"
    return dict(phases=phases, rows=rows, different_prefix=suffix, first_split=split, loss=result)


def replay(root, plan_sha256, hf_sha256, candidate_sha256, scorer_sha256):
    require(not root.is_symlink() and root.is_dir() and identity() == scorer_sha256,
            "unapproved reader or root")
    pins = dict(hf=hf_sha256, candidate=candidate_sha256)
    plan = _read(root / "plan.json", plan_sha256)
    check_plan(plan)
    raw, observations, sources = {}, {}, {}
    for k in ACTORS:
        folder = root / k
        require(folder.is_dir() and not folder.is_symlink(), "missing or linked capture")
        raw[k] = _read(folder / "raw.json", pins[k])
        observations[k] = check_actor(plan, plan_sha256, k, raw[k])
        sources[k] = folder / "logits.safetensors"
        require(_hash(sources[k]) == raw[k]["logits_sha256"], "unapproved logits")
    from safetensors import safe_open
    with ExitStack() as stack:
        files = {}
        for k in ACTORS:
            files[k] = stack.enter_context(safe_open(str(sources[k]), framework="pt", device="cpu"))
            require(set(files[k].keys()) == {str(i) for i in range(observations[k]["length"])},
                    "missing, repeated, or extra prediction row")
        data = _compare(plan, raw, files)
    for k in ACTORS:
        require(_hash(sources[k]) == raw[k]["logits_sha256"]
                and _hash(root / k / "raw.json") == pins[k], "capture changed during replay")
    require(_hash(root / "plan.json") == plan_sha256 and identity() == scorer_sha256,
            "registration or reader changed during replay")
    return dict(schema=SCHEMA, policy=VERSION, plan=plan, plan_sha256=plan_sha256, actor_sha256=pins,
                scorer_sha256=scorer_sha256, qualification=False, quality_decision=None,
                scope="offline numerical and label replay only", raw=raw, observations=observations, **data)


def main():
    app = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = app.add_subparsers(dest="action", required=True)
    actions.add_parser("identity", allow_abbrev=False)
    review = actions.add_parser("review", allow_abbrev=False)
    review.add_argument("--root", type=Path, required=True)
    for key in ("plan", *ACTORS, "scorer"):
        review.add_argument("--" + key + "-sha256", required=True)
    review.add_argument("--out", type=Path, required=True)
    args = app.parse_args()
    if args.action == "identity":
        print(identity())
    else:
        require(not args.out.exists(), "new result required")
        result = replay(args.root, args.plan_sha256, args.hf_sha256, args.candidate_sha256, args.scorer_sha256)
        save(args.out, result)
        print(_hash(args.out))


if __name__ == "__main__":
    main()
