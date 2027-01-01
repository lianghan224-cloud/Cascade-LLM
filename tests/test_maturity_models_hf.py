"""Separate offline Transformers 4.51.3 job. Requires real HF Qwen3 support."""
from tempfile import TemporaryDirectory
import json
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from layer_streaming.adapter import unregister_model_adapter
from layer_streaming.model_config import load_local_model_config
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tests.entry_manifest_fixture import fixture, hf_ids
from tests.test_maturity_models import ARCH, NAME, bind, generate, stamp


class DenseFamilyReference(unittest.TestCase):
    def test_distinct_hf_qwen3_widths_with_native_and_registered_identity(self):
        self.addCleanup(unregister_model_adapter, NAME)
        bind(Qwen3ModelAdapter)
        prompts = [[7, 1, 5, 12, 8], [31, 45, 5, 3, 2, 8, 7, 17, 19, 22, 23]]
        for seed, shape in ((9052, dict(hidden_size=72, num_attention_heads=6,
                                        num_key_value_heads=3, head_dim=20)),
                            (7338, dict(hidden_size=56, num_attention_heads=4,
                                        num_key_value_heads=None))):
            with self.subTest(shape=shape), TemporaryDirectory() as folder:
                _, manifest = fixture(folder)
                path = manifest.parent / "tiny"
                config = Qwen3Config(**shape, vocab_size=83, intermediate_size=136,
                                     num_hidden_layers=2, max_position_embeddings=128,
                                     tie_word_embeddings=False, bos_token_id=1, eos_token_id=82,
                                     pad_token_id=0)
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
                model.save_pretrained(path)
                metadata = json.loads((path / "config.json").read_text())
                if "head_dim" not in shape:
                    del metadata["head_dim"]
                    metadata["num_key_value_heads"] = None
                stamp(manifest, metadata)
                reference = Qwen3ForCausalLM.from_pretrained(
                    path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
                ).eval()
                from tools.practical_oversize_hf import geometry_config
                dims = geometry_config(path)
                self.assertEqual((dims["head_dim"],dims["num_key_value_heads"]),
                                 (reference.config.head_dim,reference.config.num_key_value_heads))
                tokens = [hf_ids(reference, prompt, 3) for prompt in prompts]
                for name, architecture in (("qwen3", "Qwen3ForCausalLM"), (NAME, ARCH)):
                    stamp(manifest, dict(metadata, model_type=name, architectures=[architecture]))
                    loaded = load_local_model_config(path)
                    self.assertEqual((loaded.head_dim, loaded.num_key_value_heads),
                                     (reference.config.head_dim, reference.config.num_key_value_heads))
                    result = generate(self, manifest, prompts)
                    self.assertEqual(result["identity"]["model_type"], name)
                    self.assertEqual([row["token_ids"] for row in result["results"]], tokens)

    def test_omitted_kv_count_matches_hf_default(self):
        raw = dict(model_type="qwen3", num_attention_heads=64, hidden_size=192,
                   intermediate_size=384, num_hidden_layers=1, max_position_embeddings=128,
                   vocab_size=83)
        hf = Qwen3Config(**raw)
        ours = Qwen3ModelAdapter().build_geometry(raw)
        self.assertEqual((ours.head_dim, ours.num_key_value_heads), (hf.head_dim, hf.num_key_value_heads))
