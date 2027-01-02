"""CPU regressions for Qwen4 text-only serialized layout (not inference)."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.adapter import adapter_for_config
from layer_streaming.model_config import load_local_model_config
from layer_streaming.qwen4_text_weights import (
    Qwen4TextTensorStore, preflight_qwen4_text_checkpoint, qwen4_text_weight_specs,
)


def config():
    t = dict(model_type="qwen4_moe_text", dtype="bfloat16", hidden_size=4, vocab_size=16,
             num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
             hc_count=2, hc_lowrank=3, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=5,
             shared_expert_intermediate_size=3, linear_num_key_heads=2, linear_num_value_heads=4,
             linear_key_head_dim=2, linear_value_head_dim=3, linear_conv_kernel_dim=2,
             num_attention_heads=2, num_key_value_heads=1, head_dim=4,
             indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=5,
             ple_layer_ids=[2], ple_embed_dim=4, heads_per_ngram=2, ngram_size=2,
             split_ngram_parts=2, ngram_vocab_size_base=5, make_ngram_vocab_size_divisible_by=4,
             ple_conv_kernel_size=3)
    return {"model_type":"qwen4_moe", "architectures":["Qwen4MoeForConditionalGeneration"], "text_config":t}


def fixture(root,cfg):
    weights = {k:torch.zeros(shape,dtype=getattr(torch, dtype)) for k,(shape,dtype)
               in qwen4_text_weight_specs(cfg).items()}
    weights["model.visual.test"] = torch.zeros((4,),dtype=torch.bfloat16)
    weights["mtp.test"] = torch.zeros((2,),dtype=torch.bfloat16)
    (root/"config.json").write_text(json.dumps(cfg))
    return weights


class TestQwen4TextPreflight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.c = config()
        self.weights = fixture(self.root,self.c)
        self.file = self.root/"model.safetensors"

    def save(self):
        save_file(self.weights,str(self.file))

    def test_layout_and_exclusion(self):
        m = qwen4_text_weight_specs(self.c)
        p = "model.language_model.layers."
        self.assertEqual(m[p+"0.linear_attn.conv1d.weight"], ((20,1,2),"bfloat16"))
        self.assertEqual(m[p+"1.self_attn.indexer.index_qk_proj.weight"], ((15,4),"bfloat16"))
        self.assertEqual(m[p+"1.ple.ple_embedding.ngram_embedding.shard_1.weight"], ((6,2),"bfloat16"))
        self.assertEqual(m[p+"1.ple.ple_embedding.layer_multipliers"], ((2,),"int64"))
        self.assertEqual(m[p+"0.mlp.experts.gate_up_proj"], ((4,10,4),"bfloat16"))
        self.assertEqual(m[p+"0.mlp_hyper_connection.input_mix_weight_down.weight"], ((3,8),"bfloat16"))
        self.save()
        with patch("safetensors.safe_open",side_effect=AssertionError("unexpected tensor read")):
            report = preflight_qwen4_text_checkpoint(self.root,self.c)
        self.assertFalse(report["runtime_qualified"])
        self.assertEqual((report["excluded_vision_bytes"],report["excluded_mtp_bytes"]),(8,4))
        self.assertEqual(report["text_tensor_count"],len(m))

    def test_per_layer_kinds_are_not_interchangeable(self):
        self.c["text_config"]["layer_types"].reverse()
        self.save()
        with self.assertRaisesRegex(ValueError,"missing"):
            preflight_qwen4_text_checkpoint(self.root,self.c)

    def test_missing_wrong_shape_wrong_dtype_and_unknown(self):
        key = "lm_head.weight"
        original = self.weights.pop(key)
        for variant in [None,torch.zeros(3),original.float()]:
            if variant is not None:
                self.weights[key] = variant
            self.save()
            with self.assertRaisesRegex(ValueError,"lm_head"):
                preflight_qwen4_text_checkpoint(self.root,self.c)
        self.weights[key] = original
        self.weights["unknown.weight"] = original.clone()
        self.save()
        with self.assertRaisesRegex(ValueError,"unrecognized"):
            preflight_qwen4_text_checkpoint(self.root,self.c)

    def test_invalid_config_never_routes_as_qwen3(self):
        for field,value in (("num_hidden_layers",True),("num_experts_per_tok",5),
                            ("ple_layer_ids",[0]),("ple_layer_ids",[2,2]),("num_key_value_heads",3)):
            c = deepcopy(self.c)
            c["text_config"][field] = value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                qwen4_text_weight_specs(c)
        # Local config must work even if installed HF has no Qwen4 implementation.
        with patch("layer_streaming.model_config.AutoConfig.from_pretrained",side_effect=AssertionError):
            parsed = load_local_model_config(self.root)
        with self.assertRaisesRegex(ValueError,"Qwen4|qwen4"):
            adapter_for_config(parsed)

    def test_ambiguous_single_file_and_unindexed_shard_are_rejected(self):
        self.save()
        save_file({"sentinel":torch.ones(1)},str(self.root/"extra.safetensors"))
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            preflight_qwen4_text_checkpoint(self.root,self.c)
        (self.root/"model.safetensors.index.json").write_text(json.dumps(
            {"weight_map":{key:self.file.name for key in self.weights}}))
        with self.assertRaisesRegex(ValueError,"shards differ"):
            preflight_qwen4_text_checkpoint(self.root,self.c)

    def test_index_confined_before_reader(self):
        index = self.root/"model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map":{"lm_head.weight":"../x.safetensors"}}))
        with patch("layer_streaming.qwen4_text_weights.CheckpointManifest.from_path",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"shard path"):
                preflight_qwen4_text_checkpoint(self.root,self.c)

    @unittest.skipUnless(Path("/proc/self/fd").is_dir(), "mmap store uses Linux procfs")
    def test_store_filters_extras_closes_and_detects_replacement(self):
        self.save()
        with Qwen4TextTensorStore(self.root,self.c) as w:
            self.assertEqual(tuple(w["lm_head.weight"][3].shape),(4,))
            with self.assertRaises(KeyError):
                _ = w["mtp.test"]
            with self.assertRaises(TypeError):
                w["lm_head.weight"] = None
            other = self.root/"replacement"
            save_file(self.weights,str(other))
            os.replace(other,self.file)
            with self.assertRaisesRegex(ValueError,"changed"):
                _ = w["lm_head.weight"]
        with self.assertRaisesRegex(RuntimeError,"closed"):
            _ = w["lm_head.weight"]
