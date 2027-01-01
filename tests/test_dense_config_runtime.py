"""Real CPU manifest regressions for Dense defaults and visible KV positions."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from layer_streaming.adapter import LlamaModelAdapter, register_model_adapter, unregister_model_adapter
from layer_streaming.attention.paged import reference
from layer_streaming.model_config import load_local_model_config
from layer_streaming.model_contracts import StandardAttentionLayer
from layer_streaming.model_registry import resolve_model
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tests.entry_manifest_fixture import fixture
from tests.test_maturity_models import generate, stamp


GATHER = "legacy_gather_sdpa_reference"
ALIAS = "dense_defaults_fixture"


class DenseRuntimeDefaults(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(unregister_model_adapter, ALIAS)
        self.root = Path(tmp.name) / "tiny"
        _, self.manifest = fixture(tmp.name, shape=(64, 4, 4))
        settings = json.loads(self.manifest.read_text())
        settings["cpu_attention"] = GATHER
        self.manifest.write_text(json.dumps(settings))
        self.prompts = [list(range(1, 9)), list(range(1, 20))]

    def test_llama_alias_defaults_prefill_decode_and_dynamic_reuse(self):
        register_model_adapter(ALIAS, LlamaModelAdapter, architectures=("AliasLM",),
                               layer_semantics=StandardAttentionLayer("dense", "none"))
        original = json.loads((self.root / "config.json").read_text())
        original.update(rms_norm_eps=1e-6, tie_word_embeddings=False, num_key_value_heads=4, head_dim=16)
        for field in ("rms_norm_eps", "tie_word_embeddings", "num_key_value_heads", "head_dim"):
            with self.subTest(field=field):
                raw = dict(original)
                if field == "head_dim":
                    raw[field] = None
                else:
                    del raw[field]
                results = []
                for config in (raw, dict(raw, model_type=ALIAS, architectures=["AliasLM"])):
                    stamp(self.manifest, config)
                    loaded = load_local_model_config(self.root)
                    adapter = resolve_model(config).adapter()
                    geometry = adapter.build_geometry(config)
                    self.assertEqual(replace(geometry, model_id=""), replace(adapter.build_geometry(loaded), model_id=""))
                    self.assertEqual((loaded.rms_norm_eps, loaded.tie_word_embeddings,
                                      loaded.num_key_value_heads, loaded.head_dim), (1e-6, False, 4, 16))
                    record = generate(self, self.manifest, self.prompts)
                    self.assertEqual(record["identity"]["phase_providers"], dict(prefill=GATHER, decode=GATHER))
                    results.append([row["token_ids"] for row in record["results"]])
                self.assertEqual(*results)

    def test_llama_null_kv_rejected_before_hf_expands_it_for_original_and_alias(self):
        register_model_adapter(ALIAS, LlamaModelAdapter, architectures=("AliasLM",),
                               layer_semantics=StandardAttentionLayer("dense", "none"))
        config_path = self.root / "config.json"
        raw = dict(json.loads(config_path.read_text()), num_key_value_heads=None)
        for config in (raw, dict(raw, model_type=ALIAS, architectures=["AliasLM"])):
            with self.subTest(model_type=config["model_type"]):
                config_path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, "num_key_value_heads must be an integer"):
                    resolve_model(config).adapter().build_geometry(config)
                with self.assertRaisesRegex(ValueError, "num_key_value_heads must be an integer"):
                    load_local_model_config(self.root)

    def qwen_config(self):
        config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                      vocab_size=83, hidden_size=32, intermediate_size=48, head_dim=8,
                      num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=8192, use_sliding_window=False,
                      tie_word_embeddings=False, torch_dtype="bfloat16", eos_token_id=82)
        generator = torch.Generator(device="cpu").manual_seed(1024)
        weights = {w.key: (torch.ones(w.logical_shape) if w.role == "norm" else
                           torch.randn(w.logical_shape, generator=generator) * .1).bfloat16()
                   for w in Qwen3ModelAdapter().enumerate_weights(config)}
        save_file(weights, str(self.root / "model.safetensors"))
        return config

    def test_cpu_taps_observe_real_gather_and_reclaimed_pages_without_changing_tokens(self):
        from layer_streaming.diagnostic_taps import diagnostic_taps, enabled
        for use_qwen in (False, True):
            if use_qwen:
                stamp(self.manifest, self.qwen_config())
            baseline = generate(self, self.manifest, self.prompts)
            pages, seen, values, phases = {}, set(), {}, set()

            def observe(name, tensor=None, **meta):
                seen.add(name)
                if tensor is None:
                    identity = meta["pool"], meta["page_id"], meta["generation"]
                    mapping = meta["owner_id"], meta["logical_block"]
                    if name == "kv_allocate":
                        self.assertNotIn(identity, pages)
                        pages[identity] = mapping
                    elif name == "kv_release":
                        self.assertEqual(mapping, pages.pop(identity))
                    return
                phases.add(meta["phase"])
                if meta["layout"] == "BHTD":
                    tensor = tensor[0].transpose(0, 1)
                self.assertEqual(tensor.shape[0], sum(meta["q_lengths"]))
                offset = 0
                for owner, start, n in zip(meta["owner_ids"], meta["start_positions"],
                                           meta["q_lengths"], strict=True):
                    row = tensor[offset:offset+n]
                    offset += n
                    if name.startswith("kv_write_"):
                        values[owner, meta["layer"], name[-1], start] = row.clone()
                    if name.startswith("kv_read_"):
                        stored = values.pop((owner, meta["layer"], name[-1], start))
                        self.assertTrue(torch.equal(stored, row))

            with diagnostic_taps(observe):
                result = generate(self, self.manifest, self.prompts)
            self.assertFalse(enabled())
            self.assertFalse(pages or values)
            self.assertEqual(phases, {"prefill", "decode"})
            self.assertEqual([r["token_ids"] for r in baseline["results"]],
                             [r["token_ids"] for r in result["results"]])
            self.assertTrue({"q_pre_rope", "k_pre_rope", "v", "q_post_rope", "k_post_rope",
                             "attention_out", "kv_write_k", "kv_write_v", "kv_read_k", "kv_read_v",
                             "kv_visible_k", "kv_visible_v", "hidden", "logits", "kv_allocate",
                             "kv_release"} <= seen, seen)

    def test_missing_heads_and_context_are_normalized_before_geometry(self):
        llama = json.loads((self.root / "config.json").read_text())
        for raw, limit in ((llama, 2048), (self.qwen_config(), 32768)):
            raw.pop("num_attention_heads")
            raw.pop("max_position_embeddings")
            if raw["model_type"] == "llama":
                raw.pop("head_dim", None)
                raw.pop("num_key_value_heads", None)
            geometry = resolve_model(raw).adapter().build_geometry(raw)
            self.assertEqual((geometry.num_attention_heads, geometry.max_position_embeddings), (32, limit))
            for name in ("num_attention_heads", "max_position_embeddings"):
                with self.assertRaises(ValueError):
                    resolve_model(raw).adapter().build_geometry(dict(raw, **{name: None}))

    def test_prefill_padding_is_bounded_by_partial_tiles(self):
        padding = reference._cpu_prefill_padding
        for n in (15, 32, 33, 191, 192, 193, 511, 512, 513, 767, 768, 1024, 2049):
            self.assertEqual(padding(0, n, n), (0, 0, 0))
            for a in range(0, n, 37):
                b = min(a+37, n)
                left, right, tail = padding(a, b, n)
                self.assertTrue(0 <= left <= min(a, 255))
                self.assertTrue(0 <= right <= min(n-b, 255))
                self.assertTrue(0 <= tail <= min(n-b, 511))
                self.assertTrue(b+tail == n or (b+tail) % 512 == 0)
        # A short call must not split a wide final tile into 32 + 1.
        # Conversely an actual single-row terminal tile stays single.
        for total in (225, 289, 545, 801, 833, 897):
            self.assertEqual(padding(total - 1, total, total), (31, 0, 0))
        for total in (193, 257, 513, 769, 1025):
            self.assertEqual(padding(total - 1, total, total), (0, 0, 0))
        for total in (193, 225, 513, 767, 768, 769, 801, 1024, 2049):
            for start in range(total):
                left, right, pad = padding(start, start + 1, total)
                self.assertLessEqual(left + right, 31)
                self.assertLessEqual(left, start)
                self.assertLessEqual(right, pad)
            for length in (2, 31, 32, 33, 159, 191, 192, 193, 767, 768, 769):
                if length >= total:
                    continue
                left, right, pad = padding(total - length, total, total)
                self.assertEqual((right, pad), (0, 0))
                self.assertLessEqual(left, total - length)
                physical = length + left
                rem = total % reference._cpu_query_tile(total)
                actual = physical % reference._cpu_query_tile(physical)
                self.assertEqual(actual if actual < 32 else 0, rem if rem < 32 else 0)
        for span in ((-1, 0, 8), (0, 0, 8), (0, 8, 7), (0, 1, True)):
            with self.assertRaises(reference.KVUnsupportedError):
                padding(*span)

    def test_window_absence_and_null(self):
        config = self.qwen_config()
        for changes, expected in (({}, 4096), ({"sliding_window": None}, None), ({"sliding_window": 7}, 7)):
            with self.subTest(changes=changes):
                stamp(self.manifest, dict(config, **changes))
                self.assertEqual(load_local_model_config(self.root).sliding_window, expected)

    def test_window_visible_keys_whole_chunked_decode(self):
        config = self.qwen_config()
        real = F.scaled_dot_product_attention
        for window in (7, None):
            shapes = set()
            padded_shapes = set()

            gather = reference._gather_sdpa_rows
            pending = []

            def observe(request, **kwargs):
                rows = gather(request, **kwargs)
                pending[:] = rows
                return rows

            def check(query, key, value, **kwargs):
                row = pending.pop(0)
                q, k = query.size(-2), key.size(-2)
                shapes.add((row.query_length, row.visible_length))
                self.assertEqual((q, k), (row.physical_queries, row.visible_length + row.kv_pad))
                if row.left or row.right or row.kv_pad:
                    padded_shapes.add((row.query_length, row.visible_length))
                    self.assertIsNone(window)
                    self.assertEqual((q, k), (19, 19))
                    for tail in (query[:, :, :row.left], query[:, :, q-row.right:],
                                 key[:, :, row.visible_length:], value[:, :, row.visible_length:]):
                        self.assertFalse(torch.count_nonzero(tail))
                i = torch.arange(row.positions[0] - row.left, row.visible_length + row.right)[:, None]
                j = torch.arange(k)[None, :]
                visible = (j <= i) & (j < row.visible_length)
                if window is not None:
                    visible &= j > i-window
                mask = kwargs.get("attn_mask")
                if mask is None:
                    mask = torch.ones((q, k), dtype=torch.bool)
                    if kwargs.get("is_causal"):
                        mask = mask.tril()
                self.assertTrue(torch.equal(mask.reshape(q, k), visible), (q, k, window))
                output = real(query, key, value, **kwargs)
                if row.left or row.right or row.kv_pad:
                    lo, hi = row.left, row.left + row.query_length
                    expected = real(query[:, :, lo:hi], key[:, :, :row.visible_length],
                                    value[:, :, :row.visible_length],
                                    attn_mask=visible[lo:hi, :row.visible_length],
                                    scale=kwargs["scale"])
                    torch.testing.assert_close(output[:, :, lo:hi], expected)
                return output

            with self.subTest(window=window):
                stamp(self.manifest, dict(config, sliding_window=window))
                with (patch.object(reference, "_gather_sdpa_rows", observe),
                      patch.object(F, "scaled_dot_product_attention", check)):
                    generate(self, self.manifest, self.prompts + [list(range(1, n+1)) for n in (6, 7)])
                self.assertTrue({(6, 6), (7, 7), (8, 8), (8, 16), (1, 20)} <= shapes)
                self.assertEqual(padded_shapes, {(8, 8), (8, 16), (3, 19)} if window is None else set())


class GatherWorkspaceTest(unittest.TestCase):
    @torch.inference_mode()
    def test_native_phase_rejects_unbudgeted_padding_and_lse(self):
        from tests.test_gather_sdpa_absolute_positions import fixture as paged
        from layer_streaming.kv.errors import KVUnsupportedError

        backend = reference.GatherSDPAPrefillBackend()
        for n in (1, 4):
            req = paged(*([(1, (0,), (0,))] * n), heads=32, kv_heads=8, dim=128)
            budget = backend.estimate_ragged_prefill_bound(n, 1, 1, n, 32, 8, 128, 2)
            padded = reference.CPUChunkedPrefillInput(**vars(req), prompt_lengths=(512,) * n)
            for bad in (padded, type(req)(**{**vars(req), "return_logsumexp": True})):
                with self.assertRaisesRegex(KVUnsupportedError, "without LSE"):
                    backend.prepare_budgeted_dense(bad, budget, phase="prefill")

    @torch.inference_mode()
    def test_native_gather_owner_temporaries_do_not_survive(self):
        from tests.test_gather_sdpa_absolute_positions import fixture as paged
        from weakref import ref
        backend = reference.GatherSDPAPrefillBackend()
        for phase, context, q in (("decode", 64, 1), ("prefill", 22, 22), ("prefill", 13, 13)):
            pages = (context + 15) // 16
            req = paged(*([(context, tuple(range(context - q, context)), tuple(range(pages)))] * 4), heads=32, kv_heads=8, dim=128)
            budget = backend.estimate_ragged_prefill_bound(4, context, q, 4*q, 32, 8, 128, 2)
            buffers, original = [], F.scaled_dot_product_attention
            def observe(query, key, value, **kw):
                self.assertTrue(all(buf() is None for buf in buffers))
                buffers.extend((ref(key), ref(value)))
                return original(query, key, value, **kw)
            with patch.object(F, "scaled_dot_product_attention", observe):
                out = backend.prepare_budgeted_dense(req, budget, phase=phase)()
            ws = out.provider_metrics["workspace_breakdown"]
            self.assertTrue(all(buf() is None for buf in buffers))
            self.assertEqual(ws["merge_explicit_bytes"], 2 * out.output.untyped_storage().nbytes())
            self.assertGreaterEqual(budget, ws["total_bytes"])
            self.assertEqual(backend.estimate_workspace(req).bytes, ws["total_bytes"])

    @torch.inference_mode()
    def test_cpu_legacy_releases_each_owner_and_bounds_both_output_cats(self):
        from weakref import ref
        from layer_streaming.attention.paged.workspace import PagedWorkspaceShape
        from tests.test_gather_sdpa_absolute_positions import fixture as paged

        backend = reference.LegacyGatherSDPAReferenceBackend()
        sdpa, cat = F.scaled_dot_product_attention, torch.cat
        # Owners, logical span, full prompt or None for Decode, LSE.
        for n, start, stop, prompt, lse in (
            (2, 0, 22, 22, False), (4, 0, 13, 13, False), (8, 1, 128, 128, False),
            (2, 63, 64, None, False), (2, 511, 512, None, False),
            (4, 0, 7, 19, False), (2, 280, 289, 289, False), (16, 0, 13, 13, True),
        ):
            with self.subTest(n=n, start=start, stop=stop, prompt=prompt, lse=lse):
                row = (stop, tuple(range(start, stop)), tuple(range((stop + 15) // 16)))
                req = paged(*([row] * n), heads=32, kv_heads=8, dim=128, lse=lse)
                if prompt is not None and not lse:
                    req = reference.CPUChunkedPrefillInput(**vars(req), prompt_lengths=(prompt,) * n)
                execute = backend.decode if prompt is None else backend.prefill
                prior, physical, packed = [], [], []

                def observe(q, k, v, **kw):
                    prior[:] = [ref(k), ref(v)]
                    result = sdpa(q, k, v, **kw)
                    physical.append(result.untyped_storage().nbytes())
                    return result

                def merge(parts, dim=0):
                    if prior:
                        self.assertTrue(all(buf() is None for buf in prior))
                    result = cat(parts, dim=dim)
                    if dim == 0 and result.ndim in (2, 3):
                        packed.append(result.untyped_storage().nbytes())
                    return result

                with patch.object(F, "scaled_dot_product_attention", observe), patch.object(torch, "cat", merge):
                    result = execute(req)
                self.assertEqual(len(physical), n)
                self.assertEqual(len(packed), 1 + int(lse))
                self.assertEqual(result.output.shape, req.query.shape)
                self.assertTrue(torch.isfinite(result.output).all())
                ws = result.provider_metrics["workspace_breakdown"]
                retained = sum(physical) + (packed[-1] if lse else 0)
                self.assertEqual(ws["merge_explicit_bytes"], retained + sum(packed))
                self.assertEqual(ws["explicit_bytes"], max(ws["row_explicit_bytes"],
                                 ws["merge_explicit_bytes"], ws.get("lse_explicit_bytes", 0)))
                self.assertEqual(backend.estimate_workspace(req).bytes, ws["total_bytes"])
                if not lse:
                    shape = PagedWorkspaceShape(n, prompt or stop, 32, 8, 128, 16, "bf16", 2)
                    self.assertGreaterEqual(backend.estimate_workspace_shape(shape).bytes, ws["total_bytes"])


if __name__ == "__main__":
    unittest.main()
