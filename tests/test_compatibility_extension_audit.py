"""Independent CPU-only compatibility acceptance; no weights or GPU operations are executed."""
import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from layer_streaming.adapter import LlamaModelAdapter, ModelGeometry, register_model_adapter
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.batch_service_plan import BatchServiceModel, DenseBatchNumerics
from layer_streaming.model_registry import HeadGeometry, LayerSpec, register_many, resolve_model, unregister
from layer_streaming.attention.paged.native_flash_sdpa_b2 import NAME as SHORT


NAME, ARCH = "audit_fixture_gqa", "AuditFixtureForCausalLM"
GATHER = "gather_sdpa_prefill"


def value(c, key):
    return c[key] if isinstance(c, dict) else getattr(c, key)


def semantics(c, i, declared):
    return LayerSpec(i, "gqa", "dense", "none", "rotary", "residual_add", ("paged_kv",),
                     HeadGeometry(value(c, "num_attention_heads"), value(c, "num_key_value_heads"),
                                  value(c, "head_dim")))


class FixtureDense(LlamaModelAdapter):
    """Registered synthetic architecture with explicit opt-in and a standard HF tensor layout."""
    def build_geometry(self, c):
        if value(c, "model_type") != NAME or value(c, "architectures") != [ARCH]:
            raise ValueError("wrong independent model identity")
        fields = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings")
        return ModelGeometry("fixture", NAME, **{k: value(c, k) for k in fields})

    def declare_phased_batch_model(self, c):
        g = self.build_geometry(c)
        if value(c, "attention_bias") is not False or value(c, "torch_dtype") != "bfloat16":
            raise ValueError("fixture numeric semantics are not qualified")
        return BatchServiceModel((g.num_attention_heads, g.num_key_value_heads, g.head_dim), "bf16",
                                 decode_providers=(SHORT,), dense_numerics=DenseBatchNumerics(NoLiveExecutor, False))

    def validate_phased_batch_executor(self, c, executor, **kwargs):
        raise ValueError("fixture does not qualify a live executor")


class NoLiveExecutor:
    def __init__(self, *args, **kwargs):
        raise AssertionError("offline fixture must never construct an executor")


def config(**changes):
    c = dict(model_type=NAME, architectures=[ARCH], hidden_size=4096, intermediate_size=32,
             num_hidden_layers=1, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
             vocab_size=128, max_position_embeddings=128, torch_dtype="bfloat16", attention_bias=False,
             hidden_act="silu", tie_word_embeddings=False)
    return dict(c, **changes)


def write_sparse_metadata(root, c):
    """A real safetensors header and sparse zero payload, not model inference weights."""
    (root / "config.json").write_text(json.dumps(c))
    headers, start = {}, 0
    for w in FixtureDense().enumerate_weights(c):
        assert w.storage_dtype == "bfloat16"
        shape = list(w.logical_shape)
        end = start + math.prod(shape) * 2
        headers[w.key] = dict(dtype="BF16", shape=shape, data_offsets=[start, end])
        start = end
    raw = json.dumps(headers, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    with (root / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(8 + len(raw) + start)


class IndependentCompatibility(unittest.TestCase):
    def install(self):
        self.addCleanup(unregister, NAME)
        register_model_adapter(NAME, FixtureDense, architectures=(ARCH,), layer_semantics=semantics)

    def test_layer_facts_reach_real_serve_plan_and_do_not_admit_live(self):
        from tools.serve_gloo_pp_cpu import main
        self.install()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_sparse_metadata(root, config())
            args = ["--checkpoint", d, "--mode", "single", "--device", "cuda",
                    "--native-phased-decode", SHORT, "--kv-prefill-backend", GATHER,
                    "--max-active", "2", "--max-batch-size", "2", "--prefill-chunk-tokens", "64",
                    "--page-count", "64", "--host-budget-mib", "2048", "--plan-only"]
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(args)
            result = json.loads(buf.getvalue())
            inspected = result["model_compatibility"]
            self.assertEqual(inspected["structural"]["status"], "headers_valid")
            self.assertFalse(inspected["production_admitted"])
            self.assertEqual(inspected["layers"][0]["attention"], "gqa")
            self.assertEqual(inspected["layers"][0]["heads"]["head_dim"], 128)
            self.assertEqual(result["native_phased_decode"]["model_type"], NAME)
            self.assertEqual(result["native_phased_decode"]["decode"], SHORT)
            self.assertEqual(result["native_phased_decode"]["status"], "experimental_not_device_qualified")
            (root / "config.json").write_text(json.dumps(config(attention_bias=True)))
            error = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(error), self.assertRaises(SystemExit) as rejection:
                main(args)
            self.assertEqual(rejection.exception.code, 2)
            self.assertIn("fixture numeric semantics", error.getvalue())

    def test_atomic_registration_rejects_shared_architecture_in_same_transaction(self):
        names = ("audit_joint_one", "audit_joint_two")
        for name in names:
            self.addCleanup(unregister, name)
        with self.assertRaises(ValueError):
            register_many(names, FixtureDense, "audit", architectures=("AmbiguousJointCausalLM",))
        for name in names:
            with self.subTest(name=name), self.assertRaises(ValueError):
                resolve_model(dict(model_type=name))

    def test_same_geometry_or_config_fields_do_not_grant_unregistered_route(self):
        self.install()
        c = config(public_entries=["run", "chat", "serve"], executor_kind="dense_llama",
                   runtime_qualified=True, production_admitted=True)
        for task in ("run", "chat", "benchmark", "serve"):
            with self.subTest(task=task), self.assertRaises(ValueError):
                resolve_backend_plan(c, task, device="cpu").require()
        with self.assertRaises(ValueError):
            resolve_model(dict(c, architectures=["LlamaForCausalLM"]))
        supplied = resolve_backend_plan(c, "serve", device="cuda", plan_only=True,
                                        phased=SHORT, decode=SHORT, prefill=GATHER, width=2).require()
        unregister(NAME)
        with self.assertRaises(ValueError):
            supplied.require()

    def test_unrecognized_family_and_unqualified_research_width_refuse_early(self):
        raw = dict(model_type="qwen4_moe", text_config={"model_type": "qwen4_moe_text"})
        for c, task, options in [
            ({"model_type": "qwen4_unrecognized"}, "plan", {}),
            (raw, "serve", {}),
            (raw, "qwen4_private_b1", dict(width=2, device="sim", prefill="qwen4_hybrid_qsa_paged",
                                            decode="qwen4_hybrid_qsa_paged")),
            (raw, "qwen4_private_b1", dict(width=1, device="sim", prefill=GATHER, decode=SHORT))]:
            with self.subTest(c=c, task=task, options=options), self.assertRaises(ValueError):
                resolve_backend_plan(c, task, **options).require()

    def test_inspector_requires_nonempty_layer_geometry_not_just_top_level(self):
        from layer_streaming.adapter import ModelAdapter
        from layer_streaming.model_inspection import inspect_checkpoint
        class MetadataOnly(ModelAdapter):
            def enumerate_weights(self, *a, **k):
                return ()
        calls = []
        def varying(c, i, declared):
            calls.append(i)
            heads = HeadGeometry(32, 8, 128 if i == 0 else 96)
            return LayerSpec(i, "gqa", "dense", "none", "rotary", "residual_add", ("paged_kv",), heads)
        self.addCleanup(unregister, NAME)
        register_model_adapter(NAME, MetadataOnly, architectures=(ARCH,), layer_semantics=varying)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for n in (0, 2, 1):
                with self.subTest(layers=n):
                    calls.clear()
                    (root / "config.json").write_text(json.dumps(config(num_hidden_layers=n)))
                    report = inspect_checkpoint(d)
                    static = report["native_decode_static"]
                    self.assertEqual(calls, list(range(n)), "layer declaration evaluated twice for one report")
                    self.assertEqual(bool(static["matching_profile_declarations"]), n == 1)
                    self.assertFalse(static["device_verified"])
                    self.assertFalse(static["production_admitted"])
                    self.assertFalse(report["production_admitted"])
    def test_nonsquare_dense_needs_explicit_family_capability_and_preserves_v1(self):
        from layer_streaming.adapter import ModelGeometry
        values = dict(model_id="independent", hidden_size=2048, intermediate_size=100,
                      num_hidden_layers=1, num_attention_heads=32, num_key_value_heads=4,
                      head_dim=128, vocab_size=128, max_position_embeddings=64)
        self.addCleanup(unregister, NAME)
        register_model_adapter(NAME, FixtureDense, architectures=(ARCH,))
        with self.assertRaises(ValueError):
            ModelGeometry(model_type=NAME, **values)
        unregister(NAME)
        register_model_adapter(NAME, FixtureDense, architectures=(ARCH,), independent_attention_width=True)
        g = ModelGeometry(model_type=NAME, **values)
        payload = g.as_dict()
        self.assertNotIn("independent_attention_width", payload)
        self.assertEqual(ModelGeometry.from_dict(payload), g)
        with self.assertRaises(ValueError):
            ModelGeometry(model_type="llama", **values)
        with self.assertRaises(ValueError):
            resolve_backend_plan({"model_type": NAME, "architectures": [ARCH]}, "run").require()
    def test_bound_rank_rejects_offline_mode_device_and_registered_factory_drift(self):
        from dataclasses import replace
        from unittest.mock import patch
        import layer_streaming.llama31 as llama
        c = {"model_type": "llama"}
        def rank(plan, device="cuda:0"):
            return plan.legacy_rank_factory(c, device=device, numerics="native")
        offline = resolve_backend_plan(c, "serve", plan_only=True, device="cuda:0")
        live = resolve_backend_plan(c, "serve", device="cuda:0")
        self.assertIs(rank(live), llama.Llama31DecodeExecutor)
        for name, candidate, dev in [
            ("offline", offline, "cuda:0"),
            ("offline-to-live copy", replace(offline, plan_only=False), "cuda:0"),
            ("ordinal changed", replace(live, device="cuda:1"), "cuda:1"),
            ("ordinal removed", replace(live, device=None), "cuda:1")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                rank(candidate, dev)
        with patch.object(llama, "Llama31DecodeExecutor", NoLiveExecutor):
            for candidate in (live, replace(live, _executor_factory=None)):
                with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                    rank(candidate)
