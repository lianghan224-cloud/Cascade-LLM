"""Offline first-difference diagnostic. See docs/NATIVE_TRACE_CPU.md."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import torch
import transformers

from tools.native_trace_hf import check_env
from tools.native_trace_io import Record, digest, dump, load, require, schedule
from tools.native_trace_paged import EXACT, GATHER, equal, resident_model, run
from tools.native_trace_replay import differences, replay
from tools.qualify_generic_decode import row_gates
from tools.release_d2_evidence import case_check, score


def fixture(root, model, panel):
    repro = panel == "repro"
    require(not repro or model == "qwen3", "repro is the Qwen3 fixture")
    family = {"llama": "Llama", "qwen3": "Qwen3"}[model]
    seed = 782 if repro else 550
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = getattr(transformers, family + "Config")(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            vocab_size=83, max_position_embeddings=128 if repro else 256,
            tie_word_embeddings=False, sliding_window=None, use_sliding_window=False,
        )
        path = root / "tiny"
        getattr(transformers, family + "ForCausalLM")(config).eval().to(
            torch.bfloat16).save_pretrained(path)
    if repro:
        source = path / "config.json"
        cfg = json.loads(source.read_text())
        del cfg["rms_norm_eps"]
        dump(source, cfg)
        # Frozen common prefix from the original independent greedy assertion.
        return path, dict(id="fixture", prompt_ids=[1, 3, 6],
                          forced_ids=[25, 11, 58, 58, 58, 71, 51, 58], greedy=True,
                          chunk=8, page_size=16, seed=seed)
    return path, dict(id="p129", prompt_ids=[(6 + j * 7 + 1) % 81 + 1 for j in range(129)],
                      forced_ids=[17, 31, 14], chunk=64, page_size=16, seed=seed)


def source(args):
    if args.case is None:
        require(args.checkpoint is None and not args.request, "provide both --checkpoint and --case")
        path, case = fixture(args.output, args.model, args.panel)
    else:
        path = args.checkpoint
        require(path is not None and path.is_dir(), "local --checkpoint required")
        data = json.loads(args.case.read_text())
        cfg = json.loads((path / "config.json").read_text())
        requests = case_check(data, cfg["vocab_size"])
        require(0 <= args.request < len(requests), "request index")
        row = requests[args.request]
        require(row.get("cancel_tick") is None, "cannot replay cancellation as a complete trajectory")
        limits = data["limits"]
        case = dict(id=row["id"], prompt_ids=row["prompt_ids"], forced_ids=row["forced_ids"],
                    chunk=min(limits["prefill_chunk_tokens"], limits["max_batch_tokens"]),
                    page_size=limits["page_size"], case_sha256=digest(args.case))
    config = json.loads((path / "config.json").read_text())
    require(config["model_type"] in ("llama", "qwen3") and
            len(case["prompt_ids"]) + len(case["forced_ids"]) + 1 <= config["max_position_embeddings"],
            "unsupported model or context")
    case.update(checkpoint=str(path.resolve()), model=config["model_type"],
                layers=config["num_hidden_layers"], hashes=identity(path))
    dump(args.output / "input.json", case)
    return case


def identity(path):
    return {p.name: digest(p) for p in sorted(path.iterdir())
            if p.name in ("config.json", "model.safetensors.index.json")
            or p.suffix == ".safetensors"}


def stages(case, layer=None):
    yield "embedding"
    for i in range(case["layers"]):
        if layer == i:
            for stage in ("norm_input", "norm", "q_proj", "k_proj", "v_proj"):
                yield f"{i}.{stage}"
            if case["model"] == "qwen3":
                yield f"{i}.q_norm"
                yield f"{i}.k_norm"
            yield "positions"
            for stage in ("rope_q", "rope_k", "pre_o"):
                yield f"{i}.{stage}"
        yield f"{i}.attention"
        yield f"{i}.attention_hidden"
        if layer == i:
            yield f"{i}.post_norm"
        yield f"{i}.mlp"
        yield f"{i}.hidden"
    yield "final_norm"
    yield "logits"


def compare(case, observed, expected, layer=None):
    n = len(case["prompt_ids"])
    positions = sorted({i for i in (0, 1, 63, 64, n - 1, n) if i < n + len(case["forced_ids"])})
    result = dict(first=None, first_outside=None, stages={})
    # The model finishes every layer in a chunk before starting the next one.
    work_step = [j for j, (_, _, ids) in enumerate(schedule(case, case["chunk"])) for _ in ids]
    for name in stages(case, layer):
        x, y = observed[name], expected[name]
        stats = differences(x, y)
        stats["unequal_samples"] = {str(i): int((x[i] != y[i]).sum()) for i in positions}
        result["stages"][name] = stats
        for key in ("first", "first_outside"):
            if stats[key]:
                pos = stats[key]["index"][0]
                if result[key] is None or work_step[pos] < result[key]["step"]:
                    result[key] = dict(stage=name, position=pos, step=work_step[pos], **stats[key],
                                       phase="prefill" if pos < n else "decode")
    return result


def top_two(row):
    ids = row.argsort(descending=True, stable=True)[:2]
    return dict(ids=ids.tolist(), values=row[ids].tolist(), gap=float(row[ids[0]] - row[ids[1]]))


def grade(case, observed, expected):
    n = len(case["prompt_ids"])
    phases = {phase: score(zip(observed[s], expected[s]))
              for phase, s in (("prefill", slice(None, n)), ("decode", slice(n, None)))}
    predictions = [dict(index=i, observed=top_two(x), hf=top_two(y)) for i, (x, y) in
                   enumerate(zip(observed[n-1:], expected[n-1:]), 1)]
    first = next((x for x in predictions if x["observed"]["ids"][0] != x["hf"]["ids"][0]), None)
    return dict(phases=phases, rows=row_gates(observed, expected, {}),
                predictions=predictions, first_top1_difference=first)


def reference(root, layer=None):
    cmd = [sys.executable, "-B", "-m", "tools.native_trace_hf", str(root)]
    if layer is not None:
        cmd.append(str(layer))
    subprocess.run(cmd, check=True)
    return load(root / ("hf_full" if layer is None else "hf_detail"))


def probe(model, case, provider, detail):
    record = Record(case["id"], provider, detail)
    full = run(model, case, provider, record)
    equal(full, record.tensors()["logits"], "trace callback logits")
    return record


def candidate(model, case, provider, detail):
    clean = run(model, case, provider)
    record = probe(model, case, provider, detail)
    equal(record.tensors()["logits"], clean, "Cascade hook parity")
    if detail is not None:
        selected = run(model, case, provider, selected=True)
        traced = Record(case["id"], provider, detail)
        observed = run(model, case, provider, traced, selected=True)
        selected_rows = torch.cat([traced.extra[f"step{s['start']}.selected"]
                                   for s in traced.meta["steps"]])
        equal(selected_rows, selected, "observed selected logits")
        equal(observed, selected, "Cascade selected logits hook parity")
        equal(observed.argmax(-1), selected.argmax(-1), "Cascade selected tokens")
        record.extra["selected_logits"] = selected
        record.meta["selected_hook_parity"] = True
    record.meta["hook_parity"] = True
    return record


def capture(args):
    root = args.output
    root.mkdir()
    case = source(args)
    full, hf_meta = reference(root)
    chunk, _ = load(root / "hf_chunk")
    report = dict(scope="CPU BF16 resident N1 diagnostic, GPU_NOT_RUN",
                  reference="transformers/sdpa full Prefill then cached forced Decode",
                  hf_pid=hf_meta["pid"], transformers=hf_meta["transformers"],
                  hf_chunk_vs_full=compare(case, chunk, full),
                  hf_one_shot_vs_full=differences(full["one_shot"], full["logits"]))
    if case.get("greedy"):
        ids = hf_meta["greedy"]
        require(ids[:-1] == case["forced_ids"], "frozen greedy prefix differs")
        require(full["logits"][len(case["prompt_ids"])-1:].argmax(-1).tolist() == ids,
                "HF cached vs greedy mismatch")
        report["hf_greedy"] = ids
    model = resident_model(Path(case["checkpoint"]))
    for provider in (EXACT, GATHER):
        record = candidate(model, case, provider, None)
        record.save(root / (provider + "_coarse"))
        report[provider] = dict(coarse=compare(case, record.tensors(), full))
    first = report[EXACT]["coarse"]["first"]
    layer = int(first["stage"].split(".")[0]) if first and "." in first["stage"] else 0
    # Do not hold two resident copies of a large checkpoint concurrently.
    del model
    gc.collect()
    detailed, _ = reference(root, layer)
    equal(detailed["logits"], full["logits"], "independent HF rerun")
    model = resident_model(Path(case["checkpoint"]))
    report["detail_layer"] = layer
    for provider in (EXACT, GATHER):
        record = candidate(model, case, provider, layer)
        actual = record.tensors()
        coarse, _ = load(root / (provider + "_coarse"))
        equal(actual["logits"], coarse["logits"], "coarse/fine rerun")
        record.save(root / provider)
        report["geometry"] = record.meta["geometry"]
        report[provider]["detail"] = compare(case, actual, detailed, layer)
        scores = grade(case, actual["logits"], full["logits"])
        selected_rows = [step["end"] - 1 for step in record.meta["steps"]]
        scores["selected_vs_full"] = differences(actual["selected_logits"],
                                                  actual["logits"][selected_rows])
        dump(root / (provider + "_scores.json"), scores)
        report[provider]["first_top1_difference"] = scores["first_top1_difference"]
    require(identity(Path(case["checkpoint"])) == case["hashes"], "checkpoint changed during capture")
    report["files"] = {p.name: digest(p) for p in sorted(root.iterdir()) if p.is_file()}
    dump(root / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    c = commands.add_parser("capture")
    c.add_argument("--model", choices=("qwen3", "llama"), default="qwen3")
    c.add_argument("--panel", choices=("repro", "boundary"), default="repro")
    c.add_argument("--checkpoint", type=Path)
    c.add_argument("--case", type=Path)
    c.add_argument("--request", type=int, default=0)
    c.add_argument("--output", type=Path, required=True)
    r = commands.add_parser("replay")
    r.add_argument("--input", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_env()
    if args.mode == "capture":
        report = capture(args)
        print(json.dumps({p: dict(first=report[p]["detail"]["first"],
                                  first_top1_difference=report[p]["first_top1_difference"])
                          for p in (EXACT, GATHER)}))
    else:
        print(json.dumps(replay(args.input, args.output)))


if __name__ == "__main__":
    main()
