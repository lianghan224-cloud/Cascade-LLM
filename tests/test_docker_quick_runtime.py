"""Check actual plan parser and local metadata with synthetic sparse safetensors.
Only the bind mount predicate is stubbed; real Docker mount remains NOT_RUN.
"""
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import json
import math
from pathlib import Path
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("quick_runtime", SOURCE / "deployment/docker/quick_runtime.py")
quick = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quick)
from tools import serve_gloo_pp_cpu as cli

CONFIG = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], num_hidden_layers=36,
              hidden_size=4096, intermediate_size=12288, vocab_size=151936, num_attention_heads=32,
              num_key_value_heads=8, head_dim=128, hidden_act="silu", rms_norm_eps=1e-6,
              max_position_embeddings=40960, rope_theta=1e6, torch_dtype="bfloat16",
              attention_bias=False, rope_scaling=None, tie_word_embeddings=False)

def fixture(root):
    (root / "config.json").write_text(json.dumps(CONFIG))
    (root / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class":"Qwen2Tokenizer"}))
    (root / "tokenizer.json").write_text("{}")
    shapes = {"model.embed_tokens.weight": (151936,4096),
              "model.norm.weight": (4096,), "lm_head.weight": (151936,4096)}
    per_layer = {"input_layernorm.weight":(4096,), "post_attention_layernorm.weight":(4096,),
                 "self_attn.q_proj.weight":(4096,4096), "self_attn.k_proj.weight":(1024,4096),
                 "self_attn.v_proj.weight":(1024,4096), "self_attn.o_proj.weight":(4096,4096),
                 "self_attn.q_norm.weight":(128,), "self_attn.k_norm.weight":(128,),
                 "mlp.gate_proj.weight":(12288,4096), "mlp.up_proj.weight":(12288,4096),
                 "mlp.down_proj.weight":(4096,12288)}
    for idx in range(36):
        shapes.update({f"model.layers.{idx}.{name}": shape for name, shape in per_layer.items()})
    header = {}
    cursor = 0
    for name, shape in shapes.items():
        nbytes = math.prod(shape) * 2
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[cursor, cursor+nbytes])
        cursor += nbytes
    data = json.dumps(header).encode()
    shard = "model-00001-of-00001.safetensors"
    with (root/shard).open("wb") as out:
        out.write(struct.pack("<Q", len(data)))
        out.write(data)
        out.truncate(8+len(data)+cursor)
    (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":dict.fromkeys(shapes, shard)}))
    return root/shard

class Runtime(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.shard = fixture(self.root)
        self.addCleanup(patch.stopall)
        patch.object(quick,"ROOT",self.root).start()
        patch.object(quick,"ARGS",[str(self.root) if x == "/checkpoint" else x for x in quick.ARGS]).start()
        patch.object(quick,"mount_check").start()
        patch.object(cli,"require_visible_cuda",side_effect=AssertionError("CUDA probe invoked")).start()

    def test_real_plan_on_sparse_fixture(self):
        with patch("torch.cuda.init",side_effect=AssertionError("CUDA initialized")), \
             patch.object(quick,"gpu_preflight",side_effect=AssertionError("GPU preflight")), \
             patch.object(quick,"fingerprint",side_effect=AssertionError("payload hashed")), \
             redirect_stdout(StringIO()) as output:
            quick.run("quick-plan")
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["status"], "PLAN_ONLY_OK")
        self.assertEqual(plan["checkpoint_provenance"], "UNVERIFIED")
        self.assertEqual(plan["model_inference"], "NOT_RUN")
        route = plan["native_phased_decode"]
        self.assertEqual(route["decode_widths"], [1,2,4])
        self.assertFalse(route["fallback"])

    def test_wrong_architecture_rejects(self):
        (self.root/"config.json").write_text(json.dumps(dict(CONFIG, model_type="llama")))
        with self.assertRaisesRegex(ValueError,"Qwen3-8B"):
            quick.run("quick-plan")

    def test_malformed_shard_rejected_by_real_header(self):
        self.shard.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            quick.run("quick-plan")

    def test_wrong_digest_refuses_before_gpu(self):
        # Only bypass the plan here so the real digest gate hashes a small fixture.
        self.shard.write_bytes(b"independent digest rejection payload")
        with patch.object(quick,"service_plan",return_value={}), \
             patch.dict(os.environ,{"CASCADE_QUICK_CHECKPOINT_SHA256":"f"*64}), \
             patch.object(quick,"gpu_preflight",side_effect=AssertionError("GPU preflight")), \
             self.assertRaisesRegex(ValueError,"digest differs"):
            quick.run("quick-demo")

    def test_missing_shard_and_symlink_reject(self):
        self.shard.unlink()
        with self.assertRaises(FileNotFoundError):
            quick.run("quick-plan")
        self.shard.symlink_to("config.json")
        with self.assertRaisesRegex(ValueError, "symlink"):
            quick.run("quick-plan")

if __name__ == "__main__":
    unittest.main()
