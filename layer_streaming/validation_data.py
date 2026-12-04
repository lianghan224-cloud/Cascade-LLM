"""Offline, deterministic dataset normalization for device qualification."""

import ast
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile


LONGBENCH_TASKS = {
    "qasper": "Read the document and answer the question.\nDocument: {context}\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer using the documents.\nDocuments: {context}\nQuestion: {input}\nAnswer:",
    "gov_report": "Write a concise summary of the report.\nReport: {context}\nSummary:",
    "trec": "Classify the question using the examples.\n{context}\nQuestion: {input}\nClass:",
    "passage_count": "Count the passages in the text.\n{context}\nAnswer:",
    "passage_retrieval_en": "Find the passage requested.\n{context}\nQuery: {input}\nAnswer:",
    "lcc": "Complete the code.\n{context}{input}",
    "repobench-p": "Complete the next line of code using the repository context.\n{context}\n{input}",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parquet_rows(path):
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError("Parquet samples require the evaluation extra: pip install '.[evaluation]'") from error
    return parquet.read_table(path).to_pylist()


def _choose(rows, count, seed):
    if len(rows) < count:
        raise ValueError("requested {} samples but split has {}".format(count, len(rows)))
    return [(index, rows[index]) for index in sorted(random.Random(seed).sample(range(len(rows)), count))]


def _read_jsonl(stream):
    return [json.loads(line) for line in stream if line.strip()]


def load_samples(root, name, *, count, seed=20261204, split="test"):
    """Return normalized examples and immutable source fingerprints; never writes source."""
    root = Path(root)
    if name == "ShareGPT":
        if split != "train":
            raise ValueError("ShareGPT local JSON has only the train/unfiltered split")
        source = root / name / "ShareGPT_V4.3_unfiltered_cleaned_split.json"
        rows = json.loads(source.read_text(encoding="utf-8"))
        eligible = []
        for source_index, row in enumerate(rows):
            turns = []
            for item in row.get("conversations", []):
                role = {"human": "user", "gpt": "assistant"}.get(item.get("from"))
                if role and isinstance(item.get("value"), str) and item["value"].strip():
                    turns.append({"role": role, "content": item["value"]})
            first_user = next((i for i, turn in enumerate(turns)
                               if turn["role"] == "user"), None)
            if first_user is not None:
                eligible.append((source_index, row["id"], turns[first_user:]))
        samples = []
        for _, (index, sample_id, turns) in _choose(eligible, count, seed):
            # Use an existing user turn as the generation target, preserving prior dialogue.
            last_user = max(i for i, turn in enumerate(turns) if turn["role"] == "user")
            messages = turns[:last_user + 1]
            samples.append({"id": str(sample_id), "source_index": index,
                            "messages": messages, "reference": None})
    elif name == "LongBench":
        if split != "test":
            raise ValueError("LongBench local zip uses test split")
        source = root / name / "data.zip"
        if count % len(LONGBENCH_TASKS):
            raise ValueError("LongBench count must be divisible by selected task count")
        samples = []
        with ZipFile(source) as archive:
            for task_index, (task, template) in enumerate(LONGBENCH_TASKS.items()):
                member = "data/{}.jsonl".format(task)
                with archive.open(member) as stream:
                    rows = _read_jsonl(stream)
                for index, row in _choose(rows, count // len(LONGBENCH_TASKS), seed + task_index):
                    samples.append({"id": str(row["_id"]), "source_index": index,
                                    "source_member": member, "task": task,
                                    "prompt": template.format(context=row["context"], input=row["input"]),
                                    "reference": list(row["answers"]),
                                    "language": row["language"]})
    elif name == "GSM8K":
        if split not in {"train", "test"}:
            raise ValueError("GSM8K split must be train or test")
        directory = root / name
        candidates = (directory / (split + ".jsonl"),
                      directory / "main" / (split + ".jsonl"),
                      directory / "main" / (split + "-00000-of-00001.parquet"),
                      directory / "data" / (split + "-00000-of-00001.parquet"),
                      directory / (split + "-00000-of-00001.parquet"))
        source = next((path for path in candidates if path.is_file()), None)
        if source is None:
            raise FileNotFoundError("GSM8K {} data file missing; checked: {}".format(
                split, ", ".join(str(path) for path in candidates)))
        if source.suffix == ".parquet":
            rows = _parquet_rows(source)
        else:
            with source.open(encoding="utf-8") as stream:
                rows = _read_jsonl(stream)
        samples = [{"id": "{}:{}".format(split, index), "source_index": index,
                    "prompt": "Solve the problem. Put the final number after ####.\nQuestion: {}\nAnswer:".format(row["question"]),
                    "reference": row["answer"]} for index, row in _choose(rows, count, seed)]
    elif name == "HumanEval":
        if split != "test":
            raise ValueError("HumanEval local file uses test split")
        source = root / name / "openai_humaneval/test-00000-of-00001.parquet"
        rows = _parquet_rows(source)
        samples = [{"id": row["task_id"], "source_index": index,
                    "prompt": row["prompt"], "entry_point": row["entry_point"],
                    "reference": None} for index, row in _choose(rows, count, seed)]
    elif name == "MMLU-Pro":
        if split not in {"test", "validation"}:
            raise ValueError("MMLU-Pro split must be test or validation")
        source = root / name / "data/{}-00000-of-00001.parquet".format(split)
        rows = _parquet_rows(source)
        samples = []
        for index, row in _choose(rows, count, seed):
            options = row["options"]
            if not 2 <= len(options) <= 10:
                raise ValueError("MMLU-Pro option count outside 2..10")
            answer = chr(ord("A") + int(row["answer_index"]))
            if answer != row["answer"]:
                raise ValueError("MMLU-Pro answer/index disagree for {}".format(row["question_id"]))
            choices = "\n".join("{}. {}".format(chr(ord("A") + i), option)
                                for i, option in enumerate(options))
            samples.append({"id": str(row["question_id"]), "source_index": index,
                            "task": row["category"], "option_count": len(options),
                            "prompt": "Answer the multiple-choice question. End with 'Answer: <letter>'.\nQuestion: {}\nOptions:\n{}\nAnswer:".format(row["question"], choices),
                            "reference": answer})
    else:
        raise ValueError("unsupported dataset: " + name)
    manifest = {"schema_version": 1, "normalizer": "validation_data_v1",
                "dataset": name, "split": split, "seed": seed,
                "source": str(source.resolve()), "source_bytes": source.stat().st_size,
                "source_sha256": sha256_file(source), "sample_count": len(samples),
                "sample_ids": [item["id"] for item in samples],
                "source_indices": [item["source_index"] for item in samples]}
    return samples, manifest


def render_prompt(sample, tokenizer):
    if "messages" in sample:
        if not tokenizer.chat_template:
            raise ValueError("model tokenizer has no chat template for ShareGPT")
        return tokenizer.apply_chat_template(sample["messages"], tokenize=False,
                                             add_generation_prompt=True)
    return sample["prompt"]


def tokenize_samples(samples, tokenizer, max_input_tokens):
    result = []
    for sample in samples:
        prompt = render_prompt(sample, tokenizer)
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        result.append({**sample, "prompt": prompt, "input_ids": ids,
                       "input_tokens": len(ids),
                       "admission": ("over_budget" if len(ids) > max_input_tokens
                                     else "ready")})
    return result


def _number(text):
    matches = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if not matches:
        return None
    try:
        return Decimal(matches[-1].replace(",", ""))
    except InvalidOperation:
        return None


def score_prediction(dataset, sample, completion):
    if dataset == "GSM8K":
        gold, predicted = _number(sample["reference"]), _number(completion)
        return {"correct": predicted is not None and predicted == gold,
                "predicted": None if predicted is None else str(predicted)}
    if dataset == "MMLU-Pro":
        matches = re.findall(r"(?:^|\n)\s*Answer:\s*([A-J])\b", completion, re.I)
        leading = re.match(r"\s*([A-J])\b", completion, re.I)
        predicted = (matches[-1].upper() if matches else
                     leading.group(1).upper() if leading else None)
        if predicted is not None and ord(predicted) - ord("A") >= sample["option_count"]:
            predicted = None
        return {"correct": predicted == sample["reference"], "predicted": predicted}
    if dataset == "HumanEval":
        try:
            ast.parse(sample["prompt"] + completion)
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        return {"syntax_ok": syntax_ok, "execution": "blocked_isolation_required"}
    raise ValueError("automatic scoring unavailable for " + dataset)
