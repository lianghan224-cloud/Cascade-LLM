#!/usr/bin/env python3
"""Freeze local validation inputs for the existing Cascade run/serve entries."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from layer_streaming.validation_data import (  # noqa: E402
    load_samples, score_prediction, sha256_file, tokenize_samples,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("ShareGPT", "LongBench", "GSM8K",
                                              "HumanEval", "MMLU-Pro"), required=True)
    parser.add_argument("--split", choices=("train", "test", "validation"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path,
                        help="JSONL with sample_id and completion; score without executing code")
    args = parser.parse_args(argv)
    if args.count is None:
        args.count = 32 if args.dataset in {"ShareGPT", "LongBench"} else 16
    if args.count < 1 or args.max_input_tokens < 1:
        parser.error("count and max-input-tokens must be positive")
    split = args.split or ("train" if args.dataset == "ShareGPT" else "test")
    samples, manifest = load_samples(args.dataset_root, args.dataset,
                                     count=args.count, seed=args.seed, split=split)
    if args.checkpoint:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        samples = tokenize_samples(samples, tokenizer, args.max_input_tokens)
        manifest["tokenizer_checkpoint"] = str(args.checkpoint.resolve())
        manifest["tokenizer_sha256"] = sha256_file(args.checkpoint / "tokenizer.json")
        revision_file = args.checkpoint / "download_source.json"
        if revision_file.is_file():
            manifest["model_revision"] = json.loads(revision_file.read_text()).get("revision")
        manifest["max_input_tokens"] = args.max_input_tokens
        manifest["over_budget_ids"] = [item["id"] for item in samples
                                       if item["admission"] == "over_budget"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.predictions:
        if args.dataset not in {"GSM8K", "MMLU-Pro", "HumanEval"}:
            parser.error("this dataset has no fixed automatic scorer")
        by_id = {item["id"]: item for item in samples}
        seen = set()
        scores = []
        with args.predictions.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                sample_id = str(item["sample_id"])
                if sample_id not in by_id or sample_id in seen:
                    raise ValueError("prediction ID missing or duplicated: " + sample_id)
                seen.add(sample_id)
                scores.append({"sample_id": sample_id, **score_prediction(
                    args.dataset, by_id[sample_id], item["completion"])})
        if seen != set(by_id):
            raise ValueError("predictions must cover every selected sample")
        result = {"dataset": args.dataset, "sample_count": len(scores),
                  "scores": scores, "small_sample_not_formal_quality": True}
        if args.dataset != "HumanEval":
            result["accuracy"] = sum(item["correct"] for item in scores) / len(scores)
        (args.output_dir / "scores.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": args.dataset, "split": split,
                      "samples": len(samples), "output_dir": str(args.output_dir),
                      "over_budget": len(manifest.get("over_budget_ids", []))}))


if __name__ == "__main__":
    main()
