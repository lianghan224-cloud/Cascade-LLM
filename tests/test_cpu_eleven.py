"""Targeted CPU regressions for the eleven 14f3010 findings. No GPU qualification."""
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.api import RequestKVCacheV1
from layer_streaming.kv.ragged_api import RaggedBatchKVCache


def runtime(layers=1):
    return PagedKVRuntime(layer_count=layers, num_query_heads=1, num_kv_heads=1, head_dim=4,
                          page_count=4, page_size=16, dtype=torch.bfloat16, device="cpu",
                          allow_reference=True)


class ElevenCPU(unittest.TestCase):
    def test_01_ragged_rewrite_same_length(self):
        q = torch.zeros((1, 1, 1, 4), dtype=torch.bfloat16)
        for when in ("before_append", "before_read"):
            with self.subTest(when=when), runtime() as kv:
                state = kv.create_request(8)
                direct = RequestKVCacheV1(kv, state)
                direct.append_only(0, q, q + 1)
                old = RaggedBatchKVCache(kv, [state])
                old.work_item_meta = WorkItemMeta.capture("decode", [state], (1,))
                old.set_work_item((1,))
                p = old.create_work_positions("cpu")
                if when == "before_read":
                    old.append_only(0, q, q + 2)
                kv.rollback(state, 0)
                for v in ([3, 7] if when == "before_read" else [3]):
                    direct.append_only(0, q, q + v)
                version = state.version
                with self.assertRaisesRegex(ValueError, "stale"):
                    if when == "before_read":
                        old.attend(0, q, position_ids=p)
                    else:
                        old.append_only(0, q, q + 2)
                self.assertEqual(state.version, version)
                kv.release(state)

    def test_01_pending_and_final_committed_layer(self):
        with runtime(2) as kv:
            state = kv.create_request(20)
            cache = RequestKVCacheV1(kv, state)
            cache.work_item_meta = WorkItemMeta.capture("prefill", [state], (17,))
            p = cache.create_work_positions("cpu")
            q = torch.zeros(1, 1, 17, 4, dtype=torch.bfloat16)
            for i in range(2):
                cache.append_only(i, q, q + 4)
                if i == 0:
                    tx = state.pending_append
                    state.pending_append = copy.copy(tx)
                    try:
                        with self.assertRaisesRegex(ValueError, "stale"):
                            cache.attend(i, q, position_ids=p)
                    finally:
                        state.pending_append = tx
                out = cache.attend(i, q, position_ids=p)
                self.assertTrue(torch.all(out == 4))
            self.assertEqual(state.sequence_length, 17)
            kv.release(state)

    def test_02_projection_bias_even_if_config_denies_it(self):
        from layer_streaming.adapter import LlamaModelAdapter
        from layer_streaming.checkpoint import CheckpointManifest
        from tests.test_quantization_cache import tiny_config
        for k in ("mlp_bias", "attention_bias"):
            with self.assertRaisesRegex(ValueError, "bias"):
                LlamaModelAdapter().build_geometry(dict(tiny_config(), **{k: True}))
        with TemporaryDirectory() as tmp:
            key = "model.layers.0.self_attn.q_proj.bias"
            save_file({key: torch.ones(4)}, str(Path(tmp) / "model.safetensors"))
            report = CheckpointManifest.from_path(tmp).validate(
                (), allow_extra=True, reject_extra_projection_bias=True)
            self.assertEqual(report.unexpected, (key,))

    def test_03_qwen_defaults_and_invalid_config(self):
        from layer_streaming.model_config import load_local_model_config
        from layer_streaming.qwen3 import Qwen3ModelAdapter
        from tests.test_quantization_cache import tiny_config
        c = dict(tiny_config(), model_type="qwen3", architectures=["Qwen3ForCausalLM"])
        del c["rms_norm_eps"], c["rope_theta"]
        with TemporaryDirectory() as tmp:
            for theta in (None, 1e6):
                if theta is not None:
                    c["rope_theta"] = theta
                (Path(tmp) / "config.json").write_text(json.dumps(c))
                obj = load_local_model_config(tmp)
                geom = Qwen3ModelAdapter().build_geometry(obj)
                self.assertEqual((obj.rms_norm_eps, obj.rope_theta), (1e-6, theta or 1e4))
                self.assertEqual((geom.rms_norm_eps, geom.rope_theta), (obj.rms_norm_eps, obj.rope_theta))
        for key in ("rms_norm_eps", "rope_theta"):
            for x in (0, -1, False, None, "1", float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, key):
                    Qwen3ModelAdapter().build_geometry(dict(c, **{key: x}))

    def test_04_10_active_wider_than_selected_and_crossed_ids(self):
        from tests import test_release_d2 as t
        f = t.ReleaseD2()
        self.addCleanup(f.doCleanups)
        case = t.case(5)
        cap = t.run_scheduler(f.model()[2], case, "teacher")
        self.assertEqual(t.validate_runs(case, cap, "teacher")["peak_active"], 5)
        self.assertLessEqual(max(len(w["owners"]) for w in cap["calls"]), 4)
        limit = copy.deepcopy(case)
        limit["limits"]["max_active"] = 4
        with self.assertRaisesRegex(ValueError, "max_active"):
            t.validate_runs(limit, cap, "teacher")
        for key in ("active", "remaining", "request_ids", "gens"):
            bad = copy.deepcopy(cap)
            del bad["calls"][0][key]
            with self.assertRaises(ValueError):
                t.validate_runs(case, bad, "teacher")
        bad = copy.deepcopy(cap)
        first = bad["calls"][0]
        first["request_ids"].reverse()
        with self.assertRaises(ValueError):
            t.validate_runs(case, bad, "teacher")
        # Matching changes to the snapshot must still disagree with case submission order.
        for row in first["active"]:
            if row[0] in first["owners"]:
                row[1] = first["request_ids"][first["owners"].index(row[0])]
        with self.assertRaisesRegex(ValueError, "submission"):
            t.validate_runs(case, bad, "teacher")

    def test_05_gptq_zero_point_versions(self):
        from layer_streaming.packed_quant import decode_packed_int4, packed_int4_layout
        base = dict(quant_method="gptq", bits=4, group_size=32, desc_act=False)
        for fmt in ("gptq", "gptq_v2"):
            for zero in (3, 8, 15):
                layout, group = packed_int4_layout(dict(base, checkpoint_format=fmt, sym=zero == 8))
                stored = zero - int(fmt == "gptq")
                word = stored * 0x11111111
                z = torch.tensor([[word if word < 2**31 else word-2**32]], dtype=torch.int32)
                q = torch.full((4, 8), -2004318072, dtype=torch.int32)
                out = decode_packed_int4(q, z, torch.ones(1, 8), layout=layout, group_size=group)
                self.assertTrue(torch.all(out == 8-zero))
        for bad in (dict(format="unknown"), dict(format="gptq", checkpoint_format="gptq_v2")):
            with self.assertRaises(ValueError):
                packed_int4_layout(dict(base, **bad))

    def test_06_wrong_single_position_and_mutation(self):
        with runtime() as kv:
            state = kv.create_request(8)
            cache = RequestKVCacheV1(kv, state)
            q = torch.zeros(1, 1, 1, 4, dtype=torch.bfloat16)
            for v in (1, 4):
                cache.append_only(0, q, q+v)
            cache.work_item_meta = WorkItemMeta.capture("decode", [state], (1,))
            cache.append_only(0, q, q+10)
            for p in (None, torch.tensor([[0]]), torch.tensor([[3]]), torch.tensor([[2.0]])):
                with self.assertRaises(ValueError):
                    cache.attend(0, q, position_ids=p)
            self.assertTrue(torch.all(cache.attend(0, q, position_ids=torch.tensor([[2]])) == 5))
            cache.work_item_meta = WorkItemMeta.capture("decode", [state], (1,))
            p = cache.create_work_positions("cpu")
            p.add_(1)
            with self.assertRaises(ValueError):
                cache.append_only(0, q, q+1)
            self.assertEqual(state.sequence_length, 3)
            kv.release(state)

    def test_07_nested_shard_digest(self):
        from layer_streaming.quantization_cache import checkpoint_digest
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shards").mkdir()
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"x":"shards/a.safetensors"}}))
            keys = []
            for i in (1, 2):
                save_file({"x":torch.tensor([i])}, str(root / "shards/a.safetensors"))
                keys.append(checkpoint_digest(root))
            self.assertNotEqual(*keys)
            index.write_text(json.dumps({"weight_map": {"x":"../a.safetensors"}}))
            with self.assertRaises(ValueError):
                checkpoint_digest(root)

    def test_08_cache_damage_with_identical_size(self):
        from layer_streaming.plugin_builtins import Int8PerChannelQuantizerPlugin
        from tools.make_manifest_tiny_checkpoint import fixture
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"CASCADE_CACHE_ROOT":tmp+"/cache"}):
            root = Path(tmp)
            model, _ = fixture(root)
            source = root / "tiny"
            dest = source / "nested" / "part.safetensors"
            dest.parent.mkdir()
            (source / "model.safetensors").rename(dest)
            (source / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {k: "nested/part.safetensors" for k in model.state_dict()}}))
            def run():
                with redirect_stdout(io.StringIO()) as buf:
                    rc = Int8PerChannelQuantizerPlugin().run(["--input", str(source)])
                return rc, buf.getvalue()
            self.assertEqual(run()[0], 0)
            rc, result = run()
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(result)["cache_hit"])
            output = Path(json.loads(result)["output"]) / "nested/part.safetensors"
            data = output.read_bytes()
            output.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            rc, result = run()
            self.assertEqual(rc, 2)
            self.assertFalse(json.loads(result)["cache_hit"])
            output.unlink()
            self.assertEqual(run()[0], 2)

    def test_09_filter_before_truncation_without_sampler_mock(self):
        from layer_streaming import GenerationSession, SamplingConfig
        from layer_streaming.chat import legal_candidates
        from tests.test_generation_session import FakeExecutor, FakeModelRuntime
        s = GenerationSession(FakeExecutor(tokens=(6,)), FakeModelRuntime(),
                              SamplingConfig(top_k=1, min_new_tokens=1, max_new_tokens=2),
                              eos_token_ids=(6,))
        self.addCleanup(s.close)
        s.prefill(torch.tensor([[1]]))
        self.assertEqual(s.decode_one().item(), 16)
        with self.assertRaisesRegex(ValueError, "banned"):
            legal_candidates(torch.ones(1), torch.tensor([1]), 1, {1})

    def test_11_handler_intervals_and_queue(self):
        from tools.d3_score import validate_trial
        from tests.test_d3_score import fixtures
        base = fixtures()[0]
        req = base["workload"]["requests"]
        t = base["trial"]
        validate_trial(t, req)
        for key, value in (("queue_seconds", 3600), ("server_request_id", 5),
                           ("handler_interval", [2,1]), ("handler_interval", None)):
            trial = copy.deepcopy(t)
            trial["requests"][0][key] = value
            with self.assertRaises(ValueError):
                validate_trial(trial, req)
        for bad in (1.5, 1.0, True):
            with self.assertRaises(ValueError):
                validate_trial(dict(t, observed_http_concurrency=bad), req)
        t = copy.deepcopy(t)
        t["requests"].append(dict(t["requests"][0], sample_id="b", request_id=13,
                                  server_request_id=13, handler_interval=[3,4]))
        t.update(offered_concurrency=2, observed_http_concurrency=2)
        requests = req + [dict(req[0], id="b")]
        with self.assertRaisesRegex(ValueError, "handler concurrency"):
            validate_trial(t, requests)
        validate_trial(dict(t, observed_http_concurrency=1), requests)
