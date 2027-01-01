"""T08 L3 descriptive CPU study. No CUDA launcher or qualification path.

Register inputs before capture. Reference and candidate processes are separate.
Recompute the registration from approved inputs for every action. Review uses
full observations, never reads earlier scores, and always reports L3 pending.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

from .practical_device import require
from .t07_selection import digest
from .t08_model import _object, prepare, validate_ids
from . import t08_l3_score as score


def load(path):
    require(path.is_file() and not path.is_symlink(), "missing or linked evidence")
    return _object(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def panel(data):
    require(set(data) == {"schema", "split", "items", "page_size", "prefill_chunk_tokens",
                          "max_new_tokens", "temperature", "seeds", "top_k"}
            and data["schema"] == "cascade.t08.l3.panel.v1"
            and data["split"] in ("public", "holdout")
            and type(data["temperature"]) is float and 0 < data["temperature"] < math.inf
            and all(type(data[k]) is int and data[k] > 0 for k in
                    ("page_size", "prefill_chunk_tokens", "max_new_tokens", "top_k"))
            and data["top_k"] > 1, "invalid quality protocol")
    rows = data["items"]
    require(type(rows) is list and rows and type(data["seeds"]) is list and data["seeds"]
            and all(type(s) is int and 0 <= s < 2**63 for s in data["seeds"])
            and len(set(data["seeds"])) == len(data["seeds"]), "missing cases, invalid or duplicate seeds")
    ids, prompts = set(), set()
    for row in rows:
        require(type(row) is dict and set(row) - {"max_new_tokens"} == {"id", "kind", "turns", "target"}
                and type(row["turns"]) is list and len(row["turns"]) % 2 == 1
                and all(type(x) is str and x.strip()
                        for x in [row["id"], row["kind"], *row["turns"], row["target"]]),
                "empty, malformed or unsupported task")
        length = row.get("max_new_tokens", data["max_new_tokens"])
        require(row["id"] not in ids and tuple(row["turns"]) not in prompts
                and type(length) is int and length > 0, "duplicate case or invalid length")
        prompts.add(tuple(row["turns"]))
        ids.add(row["id"])
    return data


def check_capabilities(data, config):
    """Guard the actual CPU worker contract before accepting a registration."""
    from layer_streaming.attention.paged.reference import LegacyGatherSDPAReferenceBackend
    capability = LegacyGatherSDPAReferenceBackend().capability()
    require(data["page_size"] in capability.page_sizes, "CPU Gather reference does not support this page size")
    require(data["top_k"] <= config["vocab_size"], "sampling width exceeds model vocabulary")


def encode(checkpoint, model, data, tokenizer):
    cfg = model["config"]
    generation = model["generation_config"] or {}
    stop = generation.get("eos_token_id", cfg.get("eos_token_id"))
    stops = stop if type(stop) is list else [stop]
    require(tokenizer.is_fast and tokenizer.chat_template and type(tokenizer.eos_token_id) is int
            and tokenizer.eos_token_id in stops and len(set(stops)) == len(stops)
            and data["top_k"] <= cfg["vocab_size"], "need local template, EOS and legal sampling")
    members = list(stops)
    rows = []
    for row in data["items"]:
        turns = [dict(role="user" if i % 2 == 0 else "assistant", content=text)
                 for i, text in enumerate(row["turns"])]
        kw = dict(add_generation_prompt=True, enable_thinking=False)
        text = tokenizer.apply_chat_template(turns, tokenize=False, **kw)
        ids = tokenizer.apply_chat_template(turns, tokenize=True, **kw)
        target = tokenizer.encode(row["target"], add_special_tokens=False, truncation=False)
        maximum = row.get("max_new_tokens", data["max_new_tokens"])
        require(ids and ids == tokenizer.encode(text, add_special_tokens=False, truncation=False)
                and not (len(ids) > 1 and ids[0] == ids[1] == tokenizer.bos_token_id)
                and target and not set(stops).intersection(target)
                and tokenizer.decode(target, clean_up_tokenization_spaces=False) == row["target"]
                and len(ids) + max(maximum, len(target)+1) <= cfg["max_position_embeddings"],
                "inconsistent template, label, truncation or context")
        labels = target + [tokenizer.eos_token_id]
        members.extend(ids + labels)
        rows.append(dict(key=row["id"], task=row["kind"], prompt=ids, rendered=text, labels=labels,
                         expected=row["target"], limit=maximum))
    require(len({tuple(r["prompt"]) for r in rows}) == len(rows), "duplicate encoded inputs")
    return dict(rows=rows, eos=stops, tokenizer=validate_ids(checkpoint, model, members),
                template=digest(tokenizer.chat_template), thinking=False)


def protocols(reg):
    rows, stops, data = reg["rows"], reg["eos"], reg["panel"]
    teacher, free = [], []
    for rid, r in enumerate(rows, 1):
        shared = dict(id=rid, prompt=r["prompt"], seed=0, sampling=dict(temperature=0., top_k=1))
        teacher.append(dict(**shared, forced_ids=r["labels"][:-1], max_new_tokens=len(r["labels"]),
                            eos_token_ids=[]))
        free.append(dict(**shared, max_new_tokens=r["limit"], eos_token_ids=stops))
    samples = [dict(id=i, prompt=rows[0]["prompt"], seed=seed, max_new_tokens=1,
                    eos_token_ids=stops, sampling=dict(temperature=data["temperature"], top_k=data["top_k"]))
               for i, seed in enumerate(data["seeds"], 1)]
    return dict(teacher=teacher, free=free, reverse=free[::-1], samples=samples)


def specification(reg, batch, checkpoint, out):
    data = reg["panel"]
    page, chunk = data["page_size"], data["prefill_chunk_tokens"]
    width = len(batch)
    context = max(len(r["prompt"]) + r["max_new_tokens"] for r in batch)
    chunk = min(chunk, context)
    return dict(requests=batch, max_active=width, max_batch_size=width, max_work_item_tokens=chunk*width,
                layer_counts=[reg["layers"]], capture_logits=True, observe=True, diagnostic=False,
                device="cpu", output=str(out), checkpoint=str(checkpoint), page_size=page,
                prefill_chunk_tokens=chunk, top_k=data["top_k"], max_context_tokens=context,
                page_count=width * ((context + page - 1)//page), max_inflight=1,
                options=dict(requestwise_linear=False, dense_compute_mode="packed_live_rows",
                             attention_mode="bucketed_sdpa"))


def _check_cpu():
    import torch
    require(torch.version.cuda is None and torch.version.hip is None
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
            and os.environ.get("NVIDIA_VISIBLE_DEVICES") == "void", "isolated masked CPU only")
    return torch


def draw(values, request):
    torch = _check_cpu()
    sampling = request["sampling"]
    if not sampling["temperature"]:
        return int(values.argmax())
    ids = torch.argsort(values, descending=True, stable=True)[:sampling["top_k"]]
    p = (values[ids]/sampling["temperature"]).softmax(0)
    gen = torch.Generator().manual_seed(request["seed"])
    return int(ids[torch.multinomial(p, 1, generator=gen).item()])


def reference(checkpoint, reg, root):
    torch = _check_cpu()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa", trust_remote_code=False).eval()
    require(all(p.dtype == torch.bfloat16 and p.device.type == "cpu" for p in model.parameters()),
            "unexpected reference precision or device")
    with torch.inference_mode():
        for name, requests in protocols(reg).items():
            if name == "reverse":  # HF is independent per request, both orders share the same reference.
                continue
            raw = {}
            for r in requests:
                feed = r["prompt"]
                emitted, observations, cache, seen = [], [], None, []
                for step in range(r["max_new_tokens"]):
                    seen += feed
                    out = model(input_ids=torch.tensor([feed]), past_key_values=cache,
                                use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values
                    v = out.logits[0, -1].float().clone()
                    require(v.shape == (reg["vocab"],) and torch.isfinite(v).all().item(), "invalid HF row")
                    observations.append(v)
                    token = draw(v, r)
                    emitted.append(token)
                    if token in r["eos_token_ids"] or len(emitted) == r["max_new_tokens"]:
                        break
                    feed = [r["forced_ids"][step] if "forced_ids" in r else token]
                raw[r["id"]] = dict(inputs=seen, tokens=emitted, logits=torch.stack(observations))
            with (root/(name+".pt")).open("xb") as f:
                torch.save(raw, f)


def candidate(checkpoint, reg, root):
    from .t08_cpu_group import main as worker
    for name, requests in protocols(reg).items():
        path = root/(name+".json")
        save(path, specification(reg, requests, checkpoint, root/name))
        worker(["--spec", str(path)])


def _read_candidate(checkpoint, reg, root, name, requests):
    from .t08_physical import verify
    from .t08_score import tensor
    torch = _check_cpu()
    base = root/name
    spec = load(root/(name+".json"))
    # Only the result location and verified input root are relocatable.
    require(digest(dict(spec, checkpoint=str(checkpoint), output=str(base))) ==
            digest(specification(reg, requests, checkpoint, base)), "unregistered candidate specification")
    evidence = verify(base, dict(spec, checkpoint=str(checkpoint), output=str(base)))
    result = load(base/"result.json")
    data = {r["id"]: dict(tokens=r["tokens"], logits=[]) for r in result["requests"]}
    require(all(r["status"] == "finished" for r in result["requests"]) and
            set(data) == {r["id"] for r in requests}, "missing or cancelled output")
    require({p.name for p in base.glob("logits-*.pt")} ==
            {f"logits-{j['microbatch']}.pt" for j in evidence["work"]}, "extra or missing full rows")
    for j in evidence["work"]:
        logits = tensor(base/f"logits-{j['microbatch']}.pt")
        require(j["head_rows"] == j["delivered"] and logits.dtype == torch.float32 and
                logits.shape == (len(j["head_rows"]), reg["vocab"]), "unexpected Head rows")
        for rid, end, start, length in zip(j["ids"], j["input_end_rows"], j["starts"], j["lengths"], strict=True):
            if end in j["head_rows"]:
                r = next(row for row in requests if row["id"] == rid)
                entries = data[rid]["logits"]
                require(start + length == len(r["prompt"]) + len(entries), "shifted logit")
                entries.append(logits[j["head_rows"].index(end)])
    for row in data.values():
        row["logits"] = torch.stack(row["logits"])
    return data, dict(session=evidence["session"], delivered=evidence["delivered"],
                      batch_ids=[j["ids"] for j in evidence["work"]])


def validate(row, r, reg, *, hf):
    torch = _check_cpu()
    tokens, values = row["tokens"], row["logits"]
    length = r["max_new_tokens"]
    require(type(tokens) is list and tokens and all(type(t) is int and 0 <= t < reg["vocab"] for t in tokens)
            and type(values) is torch.Tensor and values.dtype == torch.float32
            and values.shape == (len(tokens), reg["vocab"]) and torch.isfinite(values).all().item(),
            "invalid capture, shape or nonfinite element")
    if "forced_ids" in r:
        require(len(tokens) == length, "missing teacher row")
    if hf:
        require(digest(row["inputs"]) == digest(r["prompt"] + r.get("forced_ids", tokens[:-1])),
                "incorrect HF prefix")
    for token, v in zip(tokens, values, strict=True):
        if hf:
            require(token == draw(v, r), "wrong HF token or seed")
        else:
            # Keep BF16 ties. The actual product top-k order is retained in the trace.
            k = r["sampling"]["top_k"]
            require(int((v > v[token]).sum()) < k, "delivered token outside legal top-k")


def _free(row, r, reg, tokenizer):
    delivered = row["tokens"]
    result = score.delivered(delivered, reg["eos"], r["max_new_tokens"], reg["vocab"])
    body = delivered[:-1] if result["reason"] == "eos" else delivered
    expected = reg["rows"][r["id"]-1]["expected"]
    text = tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(result, tokens=delivered, text=text, exact=text.strip() == expected.strip(),
                matched_before_stop=text.strip() == expected.strip() and result["reason"] == "eos")


def review(checkpoint, reg, root, tokenizer):
    torch = _check_cpu()
    result = dict(registration=digest(reg), qualification=False, decision=None,
                  reason="No independent acceptance margin, repeat baseline or sufficient sample size",
                  evidence={}, samples={}, cases={r["key"]:dict(task=r["task"]) for r in reg["rows"]})
    totals = [[], []]
    for name, requests in protocols(reg).items():
        ref = root/"hf"/(("free" if name == "reverse" else name)+".pt")
        data = torch.load(ref, map_location="cpu", weights_only=True)
        require(all(type(i) is int for i in data) and set(data) == {r["id"] for r in requests}, "HF owners")
        cand, facts = _read_candidate(checkpoint, reg, root/"candidate", name, requests)
        result["evidence"][name] = facts
        for r in requests:
            rid = r["id"]
            pair = [data[rid], cand[rid]]
            for i, row in enumerate(pair):
                validate(row, r, reg, hf=i == 0)
            if name == "samples":
                continue
            source = reg["rows"][rid - 1]
            item = result["cases"][source["key"]]
            if name == "teacher":
                scores = []
                for i, row in enumerate(pair):
                    predictions = ((pos, label, v.tolist()) for pos, (label, v) in
                                   enumerate(zip(r["forced_ids"]+[source["labels"][-1]],
                                                 row["logits"], strict=True), len(r["prompt"])-1))
                    value = score.teacher(r["prompt"], source["labels"], predictions, reg["vocab"])
                    totals[i].extend(value["nll"])
                    scores.append(value)
                item[name] = dict(hf=scores[0], candidate=scores[1], delta=score.paired(*scores))
            else:
                a, b = [_free(row, r, reg, tokenizer) for row in pair]
                diff = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
                item[name] = dict(hf=a, candidate=b, first_prediction_difference=diff)
        if name == "samples":
            samples = [[side[r["id"]]["tokens"][0] for r in requests] for side in (data, cand)]
            result["samples"] = dict(reference_tokens=samples[0], candidate_tokens=samples[1],
                                     **score.sample_comparison(*samples, reg["panel"]["seeds"]))
    a, b = map(score.summary, totals)
    result["teacher"] = dict(hf=a, candidate=b, delta=score.paired(a,b))
    for name in ("free", "reverse"):
        rows = list(result["cases"].values())
        summary = dict(requests=len(rows))
        for side in ("hf", "candidate"):
            summary[side] = dict(
                correct=sum(item[name][side]["exact"] for item in rows),
                exact_and_stopped=sum(item[name][side]["matched_before_stop"] for item in rows),
                stopped_at_limit=sum(item[name][side]["reason"] == "length" for item in rows),
                immediate_eos=sum(item[name][side]["empty_eos"] for item in rows),
                repeated_bigrams=sum(item[name][side]["repeated_bigrams"] for item in rows))
        summary["delta"] = {k: summary["candidate"][k]-v for k,v in summary["hf"].items()}
        result[name] = summary
    result["order_disagreements"] = [k for k,v in result["cases"].items()
                                     if v["free"]["candidate"]["tokens"] != v["reverse"]["candidate"]["tokens"]]
    return result


def index(root):
    files = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(), "linked evidence")
        if p.is_file() and p != root/"index.json":
            h = sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            files[p.relative_to(root).as_posix()] = h.hexdigest()
    return files


def bind(root, registration, pins):
    """An archive's own index is not its independent anchor."""
    require(set(pins) == {"hf", "candidate"} and all(type(p) is str for p in pins.values()),
            "both original capture digests required")
    for role, pin in pins.items():
        folder = root/role
        require(folder.is_dir() and not folder.is_symlink(), "unbound capture directory")
        actual = dict(files=index(folder), registration=registration, role=role)
        require(digest(load(folder/"index.json")) == digest(actual) == pin,
                "changed or unanchored capture")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("register", "hf", "candidate", "review"))
    for name in ("checkpoint", "panel", "root"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--model-sha256", required=True, help="canonical T08 manifest digest")
    parser.add_argument("--panel-sha256", required=True, help="raw panel SHA-256")
    parser.add_argument("--registration-sha256", help="canonical digest from register")
    parser.add_argument("--hf-sha256", help="externally retained original HF index digest")
    parser.add_argument("--candidate-sha256", help="externally retained original candidate index digest")
    parser.add_argument("--out", type=Path, help="fresh review output (replay only)")
    args = parser.parse_args()
    replay = args.action == "review"
    pins = {"hf": args.hf_sha256, "candidate": args.candidate_sha256}
    require(all((p is not None) == replay for p in pins.values()) and (replay or args.out is None),
            "review alone requires both original capture digests")
    torch = _check_cpu()
    import transformers
    import psutil
    checkpoint = args.checkpoint.resolve(strict=True)
    model = prepare(checkpoint)
    require(digest(model) == args.model_sha256, "model differs from registered checkpoint")
    cfg = model["config"]
    raw = args.panel.read_bytes()
    require(sha256(raw).hexdigest() == args.panel_sha256, "panel changed")
    data = panel(_object(raw))
    check_capabilities(data, cfg)
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True,
                                                           trust_remote_code=False)
    reg = dict(schema="cascade.t08.l3.v1", model=args.model_sha256, panel_hash=args.panel_sha256, panel=data,
               family=cfg["model_type"], vocab=cfg["vocab_size"], layers=cfg["num_hidden_layers"],
               policy="CPU BF16; SDPA; ordinary selected rows; FP64 NLL; no acceptance threshold",
               qualification=False, torch=str(torch.__version__), transformers=transformers.__version__,
               tool=sha256(Path(__file__).read_bytes()).hexdigest(),
               accounting=sha256(Path(score.__file__).read_bytes()).hexdigest(),
               **encode(checkpoint, model, data, tokenizer))
    root = args.root.resolve()
    if args.action == "register":
        require(args.registration_sha256 is None, "cannot replace a registration")
        root.mkdir(parents=True)
        save(root/"registration.json", reg)
        print(digest(reg))
        return
    recorded = load(root/"registration.json")
    reviewer = reg["tool"]
    if replay:
        # Validate the original producer via the pinned registration. A reader
        # upgrade never changes the producer identity or restamps its evidence.
        reg["tool"] = recorded["tool"]
    require(digest(reg) == args.registration_sha256 == digest(recorded),
            "registered inputs, environment or protocol changed")
    if replay:
        bind(root, digest(reg), pins)
        result = review(checkpoint, reg, root, tokenizer)
        bind(root, digest(reg), pins)
        require(digest(load(root/"registration.json")) == digest(reg)
                and digest(prepare(checkpoint)) == digest(model)
                and args.panel.read_bytes() == raw, "study changed during review")
        result.update(producer=reg["tool"], reviewer=reviewer, capture_digests=pins)
        save(args.out or root/"review.json", result)
        print(json.dumps(result["teacher"], allow_nan=False))
        return
    weight = sum(v["bytes"] for k, v in model["files"].items() if k.endswith(".safetensors"))
    require(4*weight < psutil.virtual_memory().available, "insufficient CPU RAM for local diagnostics")
    dest = root/args.action
    dest.mkdir()
    (reference if args.action == "hf" else candidate)(checkpoint, reg, dest)
    require(digest(prepare(checkpoint)) == digest(model), "model changed during execution")
    save(dest/"index.json", dict(files=index(dest), registration=digest(reg), role=args.action))
    print(digest(load(dest/"index.json")))


if __name__ == "__main__":
    main()
