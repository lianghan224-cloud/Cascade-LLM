"""R1 independent CPU fixtures. No downloads, CUDA probing or external checkpoints."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from layer_streaming.attention.paged.bucketed_sdpa import cpu_prefill_buckets, plan_buckets
from tools import t08_client, t08_model, t08_reference
from tools.t07_selection import digest


def _case():
    return dict(schema="cascade.d2.case.v1", case_id="independent", panel="boundary",
                limits=dict(max_active=2, max_batch_requests=2, max_batch_tokens=32,
                            prefill_chunk_tokens=16, page_size=16, page_count=6, max_context_tokens=32),
                requests=[dict(id="a", prompt_ids=[4, 5, 6, 7], forced_ids=[9, 4]),
                          dict(id="b", prompt_ids=[8, 2], forced_ids=[5])])


@unittest.skipUnless(str(torch.__version__) == "2.4.1+cpu", "requires the pinned CPU-only reference wheel")
class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"relocatable"
        for name in ("is_available", "_lazy_init", "device_count", "get_device_capability"):
            guard = patch.object(torch.cuda, name, side_effect=AssertionError("unexpected device query"))
            guard.start()
            self.addCleanup(guard.stop)

    def create(self, qwen=True):
        cfg = Qwen3Config if qwen else LlamaConfig
        model = Qwen3ForCausalLM if qwen else LlamaForCausalLM
        config = cfg(vocab_size=83, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                     head_dim=8, intermediate_size=64, num_hidden_layers=2, tie_word_embeddings=qwen,
                     max_position_embeddings=256, bos_token_id=1, eos_token_id=2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(901)
            net = model(config).bfloat16().eval()
        net.save_pretrained(self.path)
        return net

    def test_relocation_reshard_and_content(self):
        net = self.create()
        m = t08_model.prepare(self.path)
        self.assertEqual(m["aliases"], {"lm_head.weight": "model.embed_tokens.weight"})
        approved = digest(m)
        copied = self.root/"unrelated-name"
        shutil.copytree(self.path, copied)
        t08_model.verify(copied, m, approved)
        shards = self.root/"shards"
        net.save_pretrained(shards, max_shard_size="23KB")
        reshared = t08_model.prepare(shards)
        self.assertEqual(m["weights_sha256"], reshared["weights_sha256"])
        self.assertNotEqual(approved, digest(reshared))
        t08_model.verify(shards, reshared, digest(reshared))
        with self.assertRaises(ValueError):
            t08_model.verify(shards, reshared, approved)
        file = copied/"model.safetensors"
        body = bytearray(file.read_bytes())
        body[-1] ^= 1
        file.write_bytes(body)
        with self.assertRaises(ValueError):
            t08_model.verify(copied, m, approved)
        changed = t08_model.prepare(copied)
        self.assertNotEqual(changed["weights_sha256"], m["weights_sha256"])
        with self.assertRaises(ValueError):
            t08_model.verify(copied, changed, approved)

    def test_semantics_headers_and_index(self):
        net = self.create()
        original = json.loads((self.path/"config.json").read_bytes())
        for invalid in (dict(future_semantics=True), dict(num_key_value_heads=3), dict(mlp_bias=True),
                        dict(use_sliding_window=True), dict(rope_scaling={"unknown": 1}),
                        dict(head_dim=16), dict(tie_word_embeddings=False)):
            (self.path/"config.json").write_text(json.dumps(dict(original, **invalid)))
            with self.assertRaises(ValueError):
                t08_model.prepare(self.path)
        (self.path/"config.json").write_text(json.dumps(original))
        file = self.path/"model.safetensors"
        tensors = load_file(file)
        del tensors["model.layers.1.self_attn.q_norm.weight"]
        save_file(tensors, self.path/"incomplete.safetensors")
        (self.path/"incomplete.safetensors").replace(file)
        with self.assertRaises(ValueError):
            t08_model.prepare(self.path)
        shards = self.root/"shards"
        net.save_pretrained(shards, max_shard_size="23KB")
        path = shards/t08_model.INDEX
        index = json.loads(path.read_bytes())
        index["weight_map"][next(iter(index["weight_map"]))] = "../relocatable/model.safetensors"
        path.write_text(json.dumps(index))
        with self.assertRaises(ValueError):
            t08_model.prepare(shards)

    def test_tokenizer_and_generation(self):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        self.create(False)
        m = t08_model.prepare(self.path)
        with self.assertRaises(ValueError):
            t08_model.validate_ids(self.path, m, [4])
        vocab = {"<unk>": 0, "a": 1, "b": 2, "c": 3}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>")
        fast.chat_template = "{{ messages }}"
        fast.save_pretrained(self.path)
        m = t08_model.prepare(self.path)
        self.assertEqual(t08_model.validate_ids(self.path, m, [1, 3])["tokens"], 2)
        with self.assertRaises(ValueError):
            t08_model.validate_ids(self.path, m, [1, 4])
        for leaf in ("tokenizer_config.json", "generation_config.json", "tokenizer.json"):
            f = self.path/leaf
            original = f.read_bytes()
            f.write_bytes(original+b"\n")
            with self.assertRaises(ValueError):
                t08_model.verify(self.path, m, digest(m))
            f.write_bytes(original)

    def test_cpu_inactive_window_keeps_prompt_geometry(self):
        from tools.t08_worker import run_rank
        from tools.t08_physical import verify
        self.create()
        cfg = json.loads((self.path/"config.json").read_bytes())
        cfg.update(sliding_window=4096, use_sliding_window=False)
        (self.path/"config.json").write_text(json.dumps(cfg))
        for arm in ("A", "B", "C"):
            folder = self.root/arm
            folder.mkdir()
            opts = dict(requestwise_linear=arm != "B",
                        dense_compute_mode="packed_live_rows" if arm == "B" else None,
                        attention_mode="bucketed_sdpa" if arm == "C" else "requestwise")
            spec = dict(checkpoint=str(self.path), session="cpu-"+arm, output=str(folder),
                        options=opts, layer_counts=[2], local=True, device="cpu", max_inflight=1,
                        requests=[dict(id=i, prompt=list(range(5, 20+i)), max_new_tokens=2,
                                       forced_ids=[21]) for i in (1, 2)], max_active=2, max_batch_size=2,
                        max_context_tokens=32, max_work_item_tokens=22, prefill_chunk_tokens=11,
                        page_size=16, page_count=6, top_k=10, capture_logits=True, observe=True,
                        diagnostic=True, capture_activations=True)
            run_rank(spec, 0, device="cpu")
            self.assertTrue(verify(folder, spec)["passed"])
            rows = [json.loads(line) for line in (folder/"rank-0.jsonl").read_text().splitlines()]
            if arm != "C":
                sdpa = [e for e in rows if e.get("point") == "rank_sdpa" and e["microbatch"] == 0]
                self.assertEqual([e["k_shape"][2] for e in sdpa], [16, 17]*2)
            else:
                groups = [e for e in rows if e["event"] == "attention_group" and e["microbatch"] == 0]
                self.assertEqual([e["k_shape"][:3] for e in groups], [[2, 4, 16]]*2)

    def test_hf_trajectory_and_provenance(self):
        self.create(False)
        m, case = t08_model.prepare(self.path), _case()
        raw, proof = t08_reference.capture(self.path, case, manifest=m, sha256=digest(m))
        t08_reference.verify(raw, proof, case, m, digest(m))
        for key in ("model_sha256", "source_sha256", "case_sha256"):
            with self.assertRaises(ValueError):
                t08_reference.verify(raw, dict(proof, **{key: "0"*64}), case, m, digest(m))
        for key in ("inputs", "positions", "logits"):
            edited = deepcopy(raw)
            edited["teacher"]["a"][key][-1] += 1
            with self.assertRaises(ValueError):
                t08_reference.verify(edited, proof, case, m, digest(m))


class OperatorAndClient(unittest.TestCase):
    def test_physical_partition_and_bounds(self):
        for q, s, prompts, widths in (
                ((63, 64, 64), (127, 128, 128), (127, 128, 129), [3, 2]),
                ((11,)*5, (11,)*5, (23, 16, 17, 15, 22), [5, 4]),
                ((11,)*4, (11,)*4, (16, 17, 18, 19), [4]),
                ((8, 9), (8, 9), (8, 9), [2])):
            base = plan_buckets(q, s, phase="prefill")
            physical = cpu_prefill_buckets(base, phase="prefill", prompts=prompts)
            self.assertEqual([len(p.indices) for p in physical], widths)
            self.assertIs(cpu_prefill_buckets(base, phase="decode", prompts=prompts), base)
            cursor = [a-b for a, b in zip(s, q)]
            area = 0
            for rect in physical:
                area += len(rect.indices)*rect.max_q*(rect.max_kv+rect.kv_pad)
                self.assertLessEqual(rect.max_kv+rect.kv_pad, max(prompts))
                for index, width, end in zip(rect.indices, rect.q_lengths, rect.kv_lengths):
                    self.assertEqual(cursor[index], end-width)
                    cursor[index] = end
            self.assertEqual(cursor, list(s))
            self.assertLessEqual(4*area, 7*sum(i*j for i, j in zip(q, s)))

    def test_timing_rejects_self_reference(self):
        request = [dict(prompt=[1]*128, max_new_tokens=64)]
        correct = [[3]*64]
        for bad in (None, [], [[3]*63], [[True]*64]):
            with self.assertRaises(ValueError):
                t08_client._check_workload(request, bad)
        for bad_index in (0, 2):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root/"ready.json").write_text(json.dumps(dict(host="127.0.0.1", port=1, session="test")))
                # A separate process must attest the service side of the clock pair.
                service = subprocess.check_output([
                    sys.executable, "-B", "-c",
                    "import json; from tools.t08_clock import stamp; "
                    "print(json.dumps(stamp('test', 'service')))",
                ], cwd=Path(__file__).resolve().parents[1], timeout=30)
                (root/"clock.json").write_bytes(service)
                replies = [dict(delivered_ids=[2 if i == bad_index else 3]*64) for i in range(4)]
                with patch.object(t08_client, "request", side_effect=replies), self.assertRaisesRegex(
                    ValueError, f"^timing sample {bad_index} differs from independent predictions$"
                ):
                    t08_client.collect(root, request, root/"client", correct)
                self.assertTrue((root/"stop").is_file())
                self.assertTrue((root/"client"/f"sample-{bad_index}.json").is_file())


if __name__ == "__main__":
    unittest.main()
