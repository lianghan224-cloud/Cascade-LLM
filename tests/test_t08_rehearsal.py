"""Metadata-only rehearsal. All topologies and generated files are synthetic."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.test_r1_rank_lease import topology
from tools.t08_model import prepare, _required, _geometry
from tools.t08_plan import partition
from tools.t08_protocol import PERFORMANCE
from tools.t08_large import natural_requests
from tools.t08_rehearsal import long_profiles, stages


def config(family="llama", tied=False):
    return dict(model_type=family, hidden_size=24, intermediate_size=40, num_attention_heads=3,
                num_key_value_heads=1, head_dim=8, num_hidden_layers=9, vocab_size=257,
                max_position_embeddings=512, tie_word_embeddings=tied)


def fixture(root, cfg, duplicate=False):
    (root/"config.json").write_text(json.dumps(cfg))
    shapes = list(_required(_geometry(cfg)))
    if duplicate:
        shapes.append(("lm_head.weight", dict(shapes)["model.embed_tokens.weight"]))
    weight_map = {}
    for index in (0,1):
        name = f"piece{index}.safetensors"
        offset, head = 0, {}
        for key, shape in shapes[index::2]:
            end = offset + math.prod(shape)*2
            head[key] = dict(shape=shape, dtype="BF16", data_offsets=[offset,end])
            weight_map[key] = name
            offset = end
        text = json.dumps(head).encode()
        (root/name).write_bytes(len(text).to_bytes(8,"little") + text + bytes(offset))
    (root/"model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))


class Rehearsal(unittest.TestCase):
    def test_split_alias_offsets_and_pages(self):
        for tied in (True, False):
            cfg = config("qwen3", tied)
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                fixture(root,cfg)
                m = prepare(root)
                result = stages(cfg,[1,5,3],13,7,manifest=m,resident=2)
                first, middle, end = result["stages"]
                self.assertEqual(middle["kv_payload_bytes"], 2*2*13*7*5*8)
                self.assertEqual(middle["layer_span"], [1,6])
                self.assertEqual(middle["resident_layers"], [1])
                self.assertEqual(len(middle["sources"]), 5*11)
                self.assertNotIn("lm_head.weight",first["logical"])
                self.assertIn("model.embed_tokens.weight",first["sources"])
                self.assertIn("lm_head.weight",end["logical"])
                self.assertEqual("model.embed_tokens.weight" in end["sources"], tied)
                self.assertEqual(result["extra_tied_source_bytes"], 24*257*2 if tied else 0)
                self.assertEqual(result["bytes_per_pass"][0], 0)
                self.assertEqual(result["bytes_per_pass"][1], 4*2*24*(24*2+8*2+40*3))
                for name, item in result["tensors"].items():
                    data = (root/item["shard"]).read_bytes()
                    header = int.from_bytes(data[:8],"little")
                    offsets = json.loads(data[8:8+header])[name]["data_offsets"]
                    self.assertEqual(item["file_span"], [8+header+o for o in offsets])
                self.assertEqual(stages(cfg,[9],1,4,manifest=m)["extra_tied_source_bytes"], 0)
                damaged = deepcopy(m)
                damaged["tensors"]["model.norm.weight"]["offsets"][1] += 2
                with self.assertRaises(ValueError):
                    stages(cfg,[9],1,4,manifest=damaged)

    def test_overlap_hole_and_index_are_rejected_before_projection(self):
        cfg = config("qwen3",True)
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d),cfg)
            manifest = prepare(Path(d))
        key = "model.norm.weight"
        for failure in ["overlap","hole","ownership","checksum","trailing","index","empty"]:
            data = deepcopy(manifest)
            tensor = data["tensors"][key]
            if failure == "overlap":
                same = data["tensors"]["model.layers.0.input_layernorm.weight"]
                tensor.update(shard=same["shard"], offsets=same["offsets"])
                data["index"]["weight_map"][key] = tensor["shard"]
            elif failure == "hole":
                tensor["offsets"] = [i+1 for i in tensor["offsets"]]
            elif failure == "ownership":
                data["index"]["weight_map"][key] = "unknown"
            elif failure == "checksum":
                tensor["sha256"] = "0"*64
            elif failure == "trailing":
                data["files"][tensor["shard"]]["bytes"] += 1
            elif failure == "index":
                del data["index"]
            else:
                data["files"]["extra.safetensors"] = {}
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                stages(cfg,[4,5],1,5,manifest=data)

    def test_tied_redundant_storage_counted_only_on_disk(self):
        cfg = config("qwen3", True)
        with tempfile.TemporaryDirectory() as d:
            fixture(Path(d), cfg, duplicate=True)
            manifest = prepare(Path(d))
        head_size = cfg["vocab_size"] * cfg["hidden_size"] * 2
        for counts in [[9], [5,4]]:
            out = stages(cfg, counts, 1, 4, manifest=manifest)
            self.assertEqual(out["stored_tensor_bytes"], out["weight_bytes"] + head_size)
            self.assertNotIn("lm_head.weight", out["tensors"])
            self.assertEqual(out["extra_tied_source_bytes"], (len(counts)-1) * head_size)
        manifest["tensors"]["lm_head.weight"]["sha256"] = "1" * 64
        with self.assertRaises(ValueError):
            stages(cfg, [9], 1, 4, manifest=manifest)

    def test_nonuniform_and_bad_cuts(self):
        for count in [1,2,3,4,8]:
            cuts = partition(9, count)
            data = stages(config(),cuts,1,9)
            self.assertEqual(data["scope"], "shape_only")
            self.assertTrue(all("shard" not in t for t in data["tensors"].values()))
            self.assertEqual([i for s in data["stages"] for i in range(*s["layer_span"])], list(range(9)))
        for invalid in [[], [0,9], [True,8], [3,2,3], [1,-1,9], [3,4,3]]:
            with self.assertRaises(ValueError):
                stages(config(),invalid,1,1)
        for page, size, resident in [(False,5,2), (8,0,2), (1,5,10)]:
            with self.assertRaises(ValueError):
                stages(config(),[5,4],page,size,resident=resident)

    def test_four_controls_same_inputs_and_vary_only_depth(self):
        pp = dict(topology(2), layer_counts=[4,5])
        prompts = [list(range(i,i+128)) for i in range(4)]
        profiles = long_profiles(prompts,config(),pp,3,0,5400)
        self.assertEqual(list(profiles),PERFORMANCE["order"])
        self.assertEqual(profiles["single-natural"]["layer_counts"], [9])
        split = profiles["pp-split"]
        pipe = profiles["pp-pipeline"]
        self.assertEqual(dict(split,joint=True,max_inflight=2),pipe)
        for p in profiles.values():
            rows = p["cases"][0]["requests"]
            self.assertEqual([r["prompt_ids"] for r in rows], prompts)
            self.assertTrue(all(len(r["forced_ids"]) == 63 for r in rows))
            self.assertTrue(p["performance"] and p["large"])
        split["cases"][0]["requests"][0]["prompt_ids"][0] += 1
        self.assertNotEqual(split["cases"],pipe["cases"])

    def test_refuse_wrong_ownership_or_work(self):
        pp = dict(topology(2),layer_counts=[4,5])
        prompts = [list(range(i,i+128)) for i in range(4)]
        for cfg, topo, seq, depth in [(config(),dict(pp,ranks=pp["ranks"][:1]),prompts,2),
                (config(),dict(pp,ranks=pp["ranks"][:1]*2),prompts,2),
                (config(),dict(pp,local=True),prompts,2), (config(),pp,prompts,True),
                (config(),pp,prompts[:1]*4,0), (config(),pp,prompts[1:],2),
                (dict(config(),max_position_embeddings=191),pp,prompts,2)]:
            with self.assertRaises(ValueError):
                long_profiles(seq,cfg,topo,3,depth,5400)

    def test_natural_input_shared_by_short_and_long(self):
        class Codec:
            is_fast = True
            bos_token_id = 1
            prefix = [1]
            def get_vocab(self):
                return {str(v):v for v in range(256)}
            def convert_ids_to_tokens(self, i):
                return str(i)
            @staticmethod
            def from_pretrained(checkpoint, **kwargs):
                return Codec()
            def encode(self, text, add_special_tokens):
                return self.prefix+list(text.encode()) if add_special_tokens else list(text.encode())
        with patch.dict(sys.modules, transformers=SimpleNamespace(AutoTokenizer=Codec)), \
                patch("tools.t08_large.load",return_value=dict(config(),bos_token_id=1)):
            short = natural_requests("shape",4,3)
            long = natural_requests("shape",4,64)
            self.assertEqual([dict(r,max_new_tokens=64) for r in short],long)
            self.assertTrue(all(len(row["prompt"])==128 for row in short))
            for bad in [[1,1], [1,256], [257], [True], [2,1]]:
                Codec.prefix = bad
                with self.assertRaises(ValueError):
                    natural_requests("shape",4,3)
