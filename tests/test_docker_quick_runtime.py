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
              attention_bias=False, rope_scaling=None, tie_word_embeddings=False,
              use_sliding_window=False, sliding_window=None)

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

    def test_ambiguous_checkpoint_sources(self):
        for name in ("additional.safetensors", "untracked.bin", "other.index.json", "modeling.py"):
            with self.subTest(name=name):
                f = self.root / name
                f.write_bytes(b"x")
                with self.assertRaisesRegex(ValueError, "alternate"):
                    quick.checkpoint_files(self.root)
                f.unlink()
        cfg = self.root / "tokenizer_config.json"
        cfg.write_text(json.dumps({"tokenizer_class": "Qwen2TokenizerFast", "tokenizer_file": "elsewhere"}))
        with self.assertRaisesRegex(ValueError, "redirect"):
            quick.checkpoint_files(self.root)

    def test_single_shard_and_bad_index(self):
        index = self.root / "model.safetensors.index.json"
        for content in ('{"weight_map":{}, "weight_map":{}}',
                        '{"weight_map":{"x":"model-00002-of-00002.safetensors"}}',
                        '{"weight_map":{"x":"../model-00001-of-00001.safetensors"}}'):
            index.write_text(content)
            with self.assertRaises(ValueError):
                quick.checkpoint_files(self.root)
        index.unlink()
        self.shard.rename(self.root / "model.safetensors")
        self.assertIn("model.safetensors", quick.checkpoint_files(self.root))

    def test_service_rejects_implicit_window(self):
        cfg = CONFIG.copy()
        del cfg["sliding_window"]
        (self.root / "config.json").write_text(json.dumps(cfg))
        with self.assertRaises(ValueError):
            quick.run("quick-plan")

    def test_uuid_memory_and_non_target_card_stop_before_driver(self):
        gpu = "GPU-00000000-0000-0000-0000-000000000001"
        budget = dict(host_total_bytes=1, host_pinned_bytes=1, gpu_total_bytes=1)
        with patch.dict(os.environ, AUTHORIZED_GPU_UUID=gpu, NVIDIA_VISIBLE_DEVICES=gpu,
                        CUDA_VISIBLE_DEVICES="0"), patch.object(quick, "effective_host_available", return_value=0) as ram, \
                patch.object(quick.resource, "getrlimit", return_value=(-1, -1)), \
                patch.object(quick.subprocess, "check_output", return_value=gpu+", Other, 24576, driver") as smi:
            with self.assertRaisesRegex(ValueError, "RAM"):
                quick.gpu_preflight(budget)
            smi.assert_not_called()
            ram.return_value = 32 * quick.GIB
            with self.assertRaisesRegex(ValueError, "3090"):
                quick.gpu_preflight(budget)
            os.environ["AUTHORIZED_GPU_UUID"] = "GPU-0"
            with self.assertRaisesRegex(ValueError, "UUID"):
                quick.gpu_preflight(budget)

    def manager(self, fallback=False):
        from types import SimpleNamespace
        from layer_streaming.attention.paged.dispatcher import PagedAttentionDispatcher
        stub = SimpleNamespace(attention_backend=None)
        reg = SimpleNamespace(get=lambda _: stub)
        dispatcher = PagedAttentionDispatcher(reg, quick.DECODE, prefill_provider_name=quick.PREFILL)
        for workload, provider, mode in (("full_prefill", quick.PREFILL, "configured_prefill"),
                                         ("decode", quick.DECODE, "native_decode")):
            legacy = fallback and workload == "full_prefill"
            dispatcher.last_decision = dict(
                workload=workload, selected=provider, requested=quick.DECODE,
                selection_mode="fallback" if legacy else mode, attention_backend=provider,
                fallback_reason="configured prefill provider" if legacy else None, is_reference=False)
            dispatcher._record_decision()
        return SimpleNamespace(dispatcher=dispatcher, page_pool=SimpleNamespace(allocated_pages=0))

    def test_configured_vs_legacy_prefill_receipts(self):
        self.assertEqual(len(quick.observed_routes(self.manager())), 2)
        with self.assertRaisesRegex(ValueError, "provider selection"):
            quick.observed_routes(self.manager(fallback=True))
        for key, value in (("fallback_calls", 1), ("total_calls", 9), ("configured_prefill_calls", 0)):
            manager = self.manager()
            summary = manager.dispatcher.routing_summary()
            summary[key] = value
            with patch.object(manager.dispatcher, "routing_summary", return_value=summary), \
                    self.assertRaises(ValueError):
                quick.observed_routes(manager)

    def test_demo_callback_unwinds_and_rejects_outstanding_pages(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        self.shard.write_bytes(b"mocked loader only")
        for pages in (0, 1):
            manager = self.manager()
            manager.page_pool.allocated_pages = pages
            service = SimpleNamespace(scheduler=SimpleNamespace(kv_runtime=manager), cleanup_errors=[], peak_batch_width=1)
            server = Mock(server_address=("127.0.0.1", 0), server_port=0)
            cleanup = Mock()

            def serve(args, on_listening):
                self.assertEqual(args, quick.ARGS)
                try:
                    on_listening(server, service)
                finally:
                    cleanup()

            with patch.object(quick, "service_plan", return_value={"ranks": [{"streaming_budget": {}}]}), \
                    patch.object(quick, "gpu_preflight", return_value=dict(uuid="simulated")), \
                    patch.object(quick, "generate", return_value=dict(token_ids=[7, 11])), \
                    patch.object(cli, "main", side_effect=serve), redirect_stdout(StringIO()) as stream, \
                    patch.dict(os.environ, CASCADE_QUICK_CHECKPOINT_SHA256=""):
                if pages:
                    with self.assertRaisesRegex(ValueError, "outstanding"):
                        quick.run("quick-demo")
                else:
                    quick.run("quick-demo")
                self.assertEqual("QUICK_DEMO_OK" in stream.getvalue(), not pages)
            cleanup.assert_called_once()
            server.shutdown.assert_called_once()
            server.serve_forever.assert_called_once()


class Stream(unittest.TestCase):
    def test_framing_and_close(self):
        from io import BytesIO
        from unittest.mock import Mock
        tokens = b"".join(b"event: token\ndata: " + json.dumps(dict(
            request_id=1, text="text", token_id=i)).encode() + b"\n\n" for i in range(2))
        end = b'event: done\ndata: {"status":"finished","finish_reason":"eos","output_tokens":2}\n\n'
        ordinary = tokens + end
        for data, mime, accept in (
                (ordinary, "Text/Event-Stream; charset=utf-8", True),
                (ordinary, "text/event-stream-bad", False),
                (ordinary+end, "text/event-stream", False),
                (tokens, "text/event-stream", False),
                (ordinary.replace(b'"eos"', b'"length"'), "text/event-stream", False),
                (ordinary.replace(b'"request_id": 1', b'"request_id": 2'), "text/event-stream", False),
                (ordinary.replace(b'"token_id": 1', b'"token_id": true'), "text/event-stream", False)):
            with self.subTest(mime=mime, size=len(data)), patch.object(quick, "HTTPConnection") as factory:
                reply = BytesIO(data)
                reply.status = 200
                reply.getheader = Mock(return_value=mime)
                factory.return_value.getresponse.return_value = reply
                if accept:
                    self.assertEqual(quick.generate(0)["token_ids"], [0, 1])
                else:
                    with self.assertRaises(ValueError):
                        quick.generate(0)
                factory.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
