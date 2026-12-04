"""Dataset sample and score contracts without model downloads or code execution."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from layer_streaming.validation_data import (load_samples, score_prediction,
                                             tokenize_samples)


class FakeTokenizer:
    chat_template = "available"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "|".join(item["role"] + ":" + item["content"] for item in messages) + "|assistant:"

    def __call__(self, prompt, *, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(range(len(prompt)))}


class ValidationDataTest(unittest.TestCase):
    def test_sharegpt_fixed_selection_and_chat_template(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "ShareGPT"
            source.mkdir()
            rows = [{"id": str(i), "conversations": [
                {"from": "human", "value": "hello"},
                {"from": "gpt", "value": "hi"},
                {"from": "human", "value": "next"},
            ]} for i in range(8)]
            (source / "ShareGPT_V4.3_unfiltered_cleaned_split.json").write_text(json.dumps(rows))
            a, manifest = load_samples(temporary, "ShareGPT", count=4, seed=7, split="train")
            b, _ = load_samples(temporary, "ShareGPT", count=4, seed=7, split="train")
            self.assertEqual(a, b)
            self.assertEqual(len(manifest["source_sha256"]), 64)
            self.assertEqual(a[0]["messages"][-1]["role"], "user")
            encoded = tokenize_samples(a, FakeTokenizer(), 10)
            self.assertTrue(encoded[0]["prompt"].endswith("assistant:"))
            self.assertEqual(encoded[0]["admission"], "over_budget")

    def test_longbench_task_template_and_zip_fingerprint(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "LongBench"
            source.mkdir()
            from layer_streaming.validation_data import LONGBENCH_TASKS
            with ZipFile(source / "data.zip", "w") as archive:
                for task in LONGBENCH_TASKS:
                    row = {"_id": task, "input": "question", "context": "document",
                           "answers": ["answer"], "language": "en"}
                    archive.writestr("data/{}.jsonl".format(task), json.dumps(row) + "\n")
            samples, manifest = load_samples(temporary, "LongBench", count=8, seed=1)
            self.assertEqual(len(samples), 8)
            self.assertEqual(len(set(item["task"] for item in samples)), 8)
            self.assertIn("document", samples[0]["prompt"])
            self.assertEqual(manifest["sample_count"], 8)

    def test_gsm_and_mmlu_scoring_and_humaneval_never_executes(self):
        self.assertTrue(score_prediction("GSM8K", {"reference": "work #### 1,234"},
                                         "steps\n#### 1234")["correct"])
        self.assertFalse(score_prediction("GSM8K", {"reference": "#### 5"},
                                          "5")["correct"])
        sample = {"reference": "J", "option_count": 10}
        self.assertTrue(score_prediction("MMLU-Pro", sample, " J")["correct"])
        self.assertFalse(score_prediction("MMLU-Pro", sample, "Answer: K")["correct"])
        self.assertEqual(score_prediction("HumanEval", {"prompt": "def f():\n"},
                                          "    return 1\n")["execution"],
                         "blocked_isolation_required")

    def test_missing_gsm_data_is_explicit(self):
        with TemporaryDirectory() as temporary:
            (Path(temporary) / "GSM8K").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "data file missing; checked"):
                load_samples(temporary, "GSM8K", count=16)

    def test_gsm_parquet_split(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "GSM8K" / "main"
            source.mkdir(parents=True)
            path = source / "test-00000-of-00001.parquet"
            pq.write_table(pa.table({"question": ["How many?"],
                                     "answer": ["work #### 2"]}), path)
            samples, manifest = load_samples(temporary, "GSM8K", count=1)
            self.assertEqual(samples[0]["reference"], "work #### 2")
            self.assertEqual(manifest["source"], str(path))


if __name__ == "__main__":
    unittest.main()
