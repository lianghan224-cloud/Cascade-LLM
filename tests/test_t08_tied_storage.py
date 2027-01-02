"""Real CPU safetensors, different attention and residual widths, single and indexed ties."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file

from layer_streaming.adapter import adapter_for_config
from layer_streaming.checkpoint import CheckpointManifest
from layer_streaming.parallel_topology import (
    load_rank_host_arena, plan_pipeline_ranks, validate_pipeline_checkpoint,
)
from tools import t08_model, t08_offload, t08_timing_trace
from tools.t08_archive_physical import _headers
from tests.test_t08_enrollment import panel

EMBED, HEAD = "model.embed_tokens.weight", "lm_head.weight"


def fixture(root, mode, sharded):
    cfg = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3",
               hidden_size=24, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               num_hidden_layers=2, intermediate_size=39, vocab_size=19,
               max_position_embeddings=1024, tie_word_embeddings=mode != "untied",
               torch_dtype="bfloat16", bos_token_id=1, eos_token_id=2)
    (root/"config.json").write_text(json.dumps(cfg))
    adapter = adapter_for_config(cfg)
    plan = adapter.build_execution_plan(cfg)
    data = {k: torch.zeros(w.storage_shape, dtype=torch.bfloat16)
            for k, w in plan.weights.items() if w.alias_of is None}
    data[EMBED][0, 0] = 5
    data[HEAD] = data[EMBED].clone()
    if mode in ("conflict", "untied"):
        data[HEAD][-1, -1] = -0.0  # Numerically equal. The file bytes differ.
    if mode == "shape":
        data[HEAD] = data[HEAD].T.contiguous()
    if mode == "dtype":
        data[HEAD] = data[HEAD].half()
    if mode == "single":
        del data[HEAD]
    if mode == "head_only":
        del data[EMBED]
    if mode == "extra":
        data["unknown.weight"] = torch.zeros(2, dtype=torch.bfloat16)
    if sharded:
        shards = {"main.safetensors": {k: v for k, v in data.items() if k != HEAD},
                  "end.safetensors": {HEAD: data[HEAD]}}
        index = dict(weight_map={k: name for name, entries in shards.items() for k in entries})
        (root/"model.safetensors.index.json").write_text(json.dumps(index))
        for name, entries in shards.items():
            save_file(entries, root/name, metadata={"format":"pt"})
    else:
        save_file(data, root/"model.safetensors", metadata={"format":"pt"})
    return cfg, adapter, plan, data


class TiedStorage(unittest.TestCase):
    def test_logical_arena_and_physical_identity(self):
        ids = {}
        for mode, sharded in (("single", False), ("both", False), ("both", True), ("untied", True)):
            with self.subTest(mode=mode, sharded=sharded), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg, adapter, plan, data = fixture(root, mode, sharded)
                adapter.validate_checkpoint(root, cfg).raise_for_error()
                raw = validate_pipeline_checkpoint(root, plan)
                self.assertEqual(set(raw.tensors), set(data))
                measured = t08_model.prepare(root)
                self.assertEqual(set(measured["tensors"]), set(data))
                ids[mode] = measured["weights_sha256"]
                self.assertEqual(t08_timing_trace._activation(measured, [1, 1]), {"width": 24})
                headers = _headers(measured)
                self.assertEqual(headers["model.layers.1.self_attn.q_proj.weight"].shape, [32, 24])
                self.assertEqual(headers["model.layers.0.self_attn.o_proj.weight"].shape, [24, 32])
                self.assertEqual(headers["model.layers.0.self_attn.k_norm.weight"].shape, [8])
                rank, = plan_pipeline_ranks(plan, ["cpu:0"])
                arena, views, _, _ = load_rank_host_arena(root, plan, rank)
                expected = sum(t.nbytes for k,t in data.items() if k != HEAD or mode == "untied")
                self.assertEqual(arena.numel(), expected)
                self.assertEqual(views[HEAD].data_ptr() == views[EMBED].data_ptr(), mode != "untied")
                self.assertTrue(torch.equal(views[HEAD].view(torch.uint8), data.get(HEAD, data[EMBED]).view(torch.uint8)))
                hf = t08_offload._contract(panel(), measured, 1 << 30, "cpu")
                self.assertEqual(hf["parameter_bytes"], expected)
                if mode == "both":
                    for key, val in (("sha256", "0"*64), ("shape", [19., 24])):
                        bad = deepcopy(measured)
                        bad["tensors"][HEAD][key] = val
                        with self.assertRaises(ValueError):
                            _headers(bad)
                    if not sharded:
                        bad = deepcopy(measured)
                        bad["tensors"][HEAD] = bad["tensors"][EMBED]
                        with self.assertRaisesRegex(ValueError, "overlapping"):
                            t08_model.logical_tensors(bad)
        self.assertEqual(len(set(ids.values())), 3)

    def test_conflict_not_allow_extra(self):
        for mode in ("conflict", "shape", "dtype", "head_only", "extra"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg, adapter, plan, _ = fixture(root, mode, True)
                with self.assertRaises(ValueError):
                    t08_model.prepare(root)
                self.assertFalse(adapter.validate_checkpoint(root, cfg).ok)
                if mode != "extra":
                    manifest = CheckpointManifest.from_path(root, aliases=plan.aliases)
                    self.assertFalse(manifest.validate(plan.checkpoint_specs(), allow_extra=True).ok)
                    with self.assertRaises(ValueError):
                        load_rank_host_arena(root, plan, plan_pipeline_ranks(plan, ["cpu:0"])[0])
