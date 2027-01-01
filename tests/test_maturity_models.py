"""CPU model contracts with generated BF16 safetensors and the real manifest service."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from layer_streaming.adapter import ExecutionPolicy, register_model_adapter, unregister_model_adapter
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.chat import SamplingConfig
from layer_streaming.dense_weight_layout import conventional_bindings
from layer_streaming.entry_binding import entry_capabilities
from layer_streaming.entry_manifest import checkpoint_digest, execute_requests, load_manifest, serve_manifest
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.model_contracts import StandardAttentionLayer
from layer_streaming.model_config import load_local_model_config
from layer_streaming.model_registry import inspect_checkpoint, resolve_model
from layer_streaming.qwen3 import Qwen3DecodeExecutor, Qwen3ModelAdapter
from tests.entry_manifest_fixture import body, fixture


NAME = "independent_expanded_attention"
ARCH = "IndependentPerHeadNormLM"
SEMANTICS = StandardAttentionLayer("dense", "per_head")


def bind(adapter, semantics=SEMANTICS, independent=True):
    register_model_adapter(NAME, adapter, architectures=(ARCH,), layer_semantics=semantics,
                           independent_attention_width=independent)


def stamp(manifest, config):
    root = manifest.parent / "tiny"
    (root / "config.json").write_text(json.dumps(config))
    data = json.loads(manifest.read_text())
    data["checkpoint_sha256"] = checkpoint_digest(root)
    manifest.write_text(json.dumps(data))


def generate(test, manifest, prompts):
    def run(service, identity):
        # No service consumer has started. Exercise cancellation on an admitted
        # request, then reuse the same executor and released pages via the API.
        scheduler = service.scheduler
        pool = scheduler.kv_runtime.page_pool
        request = scheduler.submit(71, [2, 3, 5], SamplingConfig(top_k=1, max_new_tokens=5))
        scheduler.step()
        scheduler.step()
        test.assertEqual(len(request.generated), 2)
        test.assertGreater(pool.allocated_pages, 0)
        scheduler.cancel(request.request_id)
        test.assertEqual(scheduler.retire(request.request_id), "cancelled")
        test.assertEqual(pool.allocated_pages, 0)
        result = execute_requests(service, identity, [body(prompt, 3) for prompt in prompts])
        test.assertEqual(pool.allocated_pages, 0)
        test.assertTrue(all(row["status"] == "finished" for row in result["results"]))
        return result

    return serve_manifest(load_manifest(manifest), on_ready=run)


class Remapped(Qwen3ModelAdapter):
    """External adapter changes only the physical spelling of weight names."""

    def catalog(self, config, policy):
        weights = super().enumerate_weights(config, policy=policy)
        return weights, {w.key: "parameter_" + str(i) for i, w in enumerate(weights)}

    def enumerate_weights(self, config, index=None, policy=None):
        weights, names = self.catalog(config, policy)
        return tuple(replace(w, name=names[w.key]) for w in reversed(weights))

    def dense_weight_bindings(self, config, policy, geometry, specs, layers):
        weights, names = self.catalog(config, policy)
        return tuple(replace(b, source=names[b.source])
                     for b in conventional_bindings(geometry, weights, layers))


class DenseModelAdmission(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(unregister_model_adapter, NAME)
        _, self.manifest = fixture(tmp.name)
        self.file = self.manifest.parent / "tiny" / "model.safetensors"
        self.config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                           vocab_size=83, hidden_size=80, intermediate_size=144, head_dim=24,
                           num_hidden_layers=3, num_attention_heads=6, num_key_value_heads=3,
                           max_position_embeddings=128, use_sliding_window=False, sliding_window=4096,
                           tie_word_embeddings=False, torch_dtype="bfloat16", eos_token_id=82)
        self.alias = dict(self.config, model_type=NAME, architectures=[ARCH])
        gen = torch.Generator(device="cpu").manual_seed(2867)
        weights = Qwen3ModelAdapter().enumerate_weights(self.config)
        self.weights = {w.key: (torch.ones(w.logical_shape) if w.role == "norm" else
                                torch.randn(w.logical_shape, generator=gen) * .06).bfloat16()
                        for w in weights}
        save_file(self.weights, str(self.file))

    def test_remapped_weights_cancel_decode_and_release(self):
        prompts = [[5, 13, 27], list(range(1, 21))]
        stamp(self.manifest, self.config)
        original = generate(self, self.manifest, prompts)
        bind(Remapped)
        _, names = Remapped().catalog(self.alias, ExecutionPolicy())
        save_file({names[k]: v for k, v in self.weights.items()}, str(self.file))
        stamp(self.manifest, self.alias)
        loaded = load_local_model_config(self.file.parent)
        self.assertEqual(Remapped().build_execution_plan(loaded).as_dict(),
                         Remapped().build_execution_plan(self.alias).as_dict())
        changed = generate(self, self.manifest, prompts)
        for key in ("executor", "runtime", "phase_providers", "kv"):
            self.assertEqual(original["identity"][key], changed["identity"][key])
        self.assertNotEqual(original["identity"]["weights_sha256"], changed["identity"]["weights_sha256"])
        self.assertEqual(changed["identity"]["model_type"], NAME)
        self.assertEqual([row["token_ids"] for row in original["results"]],
                         [row["token_ids"] for row in changed["results"]])

    def test_capabilities_separate_direct_and_manifest(self):
        bind(Qwen3ModelAdapter)
        table = entry_capabilities(self.alias)
        for command in ("run", "serve", "benchmark"):
            self.assertIsNone(table[command]["cuda"])
            self.assertEqual(table[command]["manifest_cpu"], "registered_phased")
            for device in ("cpu", "cuda"):
                with self.assertRaises(ValueError):
                    resolve_backend_plan(self.alias, command, device=device, plan_only=True).require()
        self.assertNotIn("manifest_cpu", table["chat"])
        direct = entry_capabilities(self.config)
        self.assertIsNone(direct["serve"]["cpu"])
        self.assertEqual(direct["run"]["cpu"], "cpu_reference")
        for name in ("run", "serve", "benchmark"):
            plan = resolve_backend_plan(self.config, name, device="cuda:0").require()
            self.assertIs(plan.factory(), Qwen3DecodeExecutor)
            self.assertIs(plan.spec.family.dense_math, resolve_model(self.alias).family.dense_math)
            self.assertEqual(plan.spec.adapter().build_execution_plan(self.config).checkpoint_specs(),
                             Qwen3ModelAdapter().build_execution_plan(self.config).checkpoint_specs())
        with self.assertRaises(ValueError):
            resolve_backend_plan(self.config, "benchmark", device="cpu").require()
        with self.assertRaises(ValueError):
            Qwen3ModelAdapter().declare_phased_batch_model(self.alias)

    def test_inspector_reports_assembly_only_and_respects_disabled_window(self):
        bind(Qwen3ModelAdapter)
        for config in (self.config, self.alias):
            with self.subTest(model=config["model_type"]):
                stamp(self.manifest, config)
                report = inspect_checkpoint(self.file.parent)
                self.assertEqual(report["structural"]["status"], "headers_valid")
                routes = report["entry_routes"]
                self.assertEqual(routes["scope"], "assembly_only")
                self.assertEqual(routes["commands"], entry_capabilities(config))
                self.assertFalse(routes["device_verified"] or routes["production_admitted"])
                self.assertFalse(report["production_admitted"])
                self.assertEqual(report["runtime"]["status"], "not_tested")
                self.assertEqual(report["numerical"]["status"], "not_tested")

    def reject(self, config):
        stamp(self.manifest, config)
        with patch("tools.serve_gloo_pp_cpu.load_rank_host_arena",
                   side_effect=AssertionError("bad model reached weight loading")):
            with self.assertRaises((ValueError, RuntimeError, SystemExit)):
                serve_manifest(load_manifest(self.manifest), on_ready=lambda *_: self.fail("executed"))

    def test_reject_wrong_layer_qk_geometry_and_executor_before_load(self):
        class WrongWidth(Qwen3ModelAdapter):
            def build_geometry(self, config):
                return replace(super().build_geometry(config), head_dim=16)

        class WrongExecutor(Qwen3ModelAdapter):
            def declare_research_batch_model(self, config):
                facts = super().declare_research_batch_model(config)
                return replace(facts, dense_numerics=replace(facts.dense_numerics,
                                                             executor_type=Llama31DecodeExecutor))

        def wrong_state(c, i, declared):
            return replace(SEMANTICS(c, i, declared), state_kinds=("paged_kv", "history"))

        for adapter, semantics, independent in (
                (Qwen3ModelAdapter, StandardAttentionLayer("dense", "none"), True),
                (Qwen3ModelAdapter, StandardAttentionLayer("routed_moe", "per_head"), True),
                (Qwen3ModelAdapter, wrong_state, True),
                (Qwen3ModelAdapter, SEMANTICS, False),
                (WrongWidth, SEMANTICS, True), (WrongExecutor, SEMANTICS, True)):
            with self.subTest(adapter=adapter, constraints=semantics, independent=independent):
                bind(adapter, semantics, independent)
                self.reject(self.alias)
                unregister_model_adapter(NAME)

    def test_reject_wrong_weight_role_before_load(self):
        class WrongRole(Qwen3ModelAdapter):
            def dense_weight_bindings(self, *args):
                for binding in super().dense_weight_bindings(*args):
                    if binding.role == "attention_k":
                        binding = replace(binding, role="attention_v")
                    yield binding

        bind(WrongRole)
        self.reject(self.alias)

    def test_refuse_unsupported_or_conflicting_metadata_before_load(self):
        bind(Qwen3ModelAdapter)
        for change in ({"use_sliding_window": True}, {"sliding_window": True},
                       {"use_sliding_window": 0}, {"sliding_window": -1}, {"head_dim": None},
                       {"head_dim": 14}, {"architectures": ["LlamaForCausalLM"]},
                       {"hidden_act": "gelu"}, {"partial_rotary_factor": .5},
                       {"rope_scaling": {"rope_type": "yarn"}},
                       {"layer_types": ["full_attention", "sliding_attention", "full_attention"]}):
            with self.subTest(change=change):
                self.reject(dict(self.alias, **change))
        # An omitted switch has HF's False default. Explicit null is malformed.
        self.reject(dict(self.alias, use_sliding_window=None))
        defaulted = self.alias.copy()
        del defaulted["use_sliding_window"]
        stamp(self.manifest, defaulted)
        loaded = load_local_model_config(self.file.parent)
        self.assertIs(loaded.use_sliding_window, False)
        self.assertEqual(loaded.sliding_window, 4096)
