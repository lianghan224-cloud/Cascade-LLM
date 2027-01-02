"""CPU-only acceptance of declarative family semantics. No synthetic model may inherit a public route."""
from dataclasses import replace
from unittest import TestCase

from layer_streaming.adapter import ModelAdapter, ModelGeometry, register_model_adapter
from layer_streaming.model_registry import (HeadGeometry, LayerSpec, builtin_families,
                                           register_many, require_entry, resolve_model, unregister)


def plugin_layers(config, index, declared):
    return LayerSpec(index, declared or "gqa", "dense", "per_head", "rotary",
                     "residual_add", ("paged_kv",), HeadGeometry(8, 8 if declared == "mha" else 2, 32))


class RegisteredFamilySemantics(TestCase):
    def test_extension_declares_layers_but_not_production_paths(self):
        name = "test_declared_arch"
        register_model_adapter(name, ModelAdapter, architectures=("DeclaredLM",),
                               layer_semantics=plugin_layers)
        self.addCleanup(unregister, name)
        spec = resolve_model({"architectures":["DeclaredLM"], "num_hidden_layers":2,
                              "layer_types":["gqa", "mha"]})
        self.assertEqual(spec.model_type, name)
        self.assertEqual(tuple((l.index, l.attention, l.heads.key_value_heads) for l in spec.layers),
                         ((0, "gqa", 2), (1, "mha", 8)))
        self.assertIsNone(spec.family.private_entry)
        self.assertIsNone(spec.family.executor_factory)
        for task in ("run", "chat", "benchmark", "reference_compare", "invented"):
            with self.subTest(task=task), self.assertRaises(ValueError): require_entry(spec, task)
        # Only explicit qualified phased execution can pass the next gate.
        from layer_streaming.entry_binding import decide_entry
        with self.assertRaises(ValueError): decide_entry(spec, "serve").require()

    def test_external_semantics_fail_closed_on_invalid_index_or_untrusted_options(self):
        register_many(("test_bad_decl",), ModelAdapter, layer_semantics=lambda c, i, d: plugin_layers(c, 2, d))
        self.addCleanup(unregister, "test_bad_decl")
        s = resolve_model(dict(model_type="test_bad_decl", num_hidden_layers=1))
        with self.assertRaisesRegex(ValueError, "invalid layer"): _ = s.layers
        with self.assertRaises(TypeError): register_many(("bad_kwargs",), ModelAdapter, public_entries=("run",))

    def test_declared_head_semantics_cannot_mislabel_gqa_as_mha(self):
        callback = lambda c,i,d: replace(plugin_layers(c,i,d), attention="mha")
        register_many(("bad_head_map",), ModelAdapter, layer_semantics=callback)
        self.addCleanup(unregister, "bad_head_map")
        with self.assertRaisesRegex(ValueError, "geometry conflicts"):
            _ = resolve_model(dict(model_type="bad_head_map", num_hidden_layers=1)).layers

    def test_no_alias_collisions_or_hidden_semantic_changes(self):
        with self.assertRaisesRegex(ValueError, "alias conflict"):
            register_many(("same_decl1", "same_decl2"), ModelAdapter, architectures=("Alias",))
        for name in ("same_decl1","same_decl2"):
            with self.assertRaises(ValueError): resolve_model(dict(model_type=name))
        register_many(("same_decl1",), ModelAdapter, architectures=("Alias",), layer_semantics=plugin_layers)
        self.addCleanup(unregister, "same_decl1")
        register_many(("same_decl1",), ModelAdapter, architectures=("Alias",), layer_semantics=plugin_layers)
        with self.assertRaisesRegex(ValueError, "conflict"):
            register_many(("same_decl1",), ModelAdapter, architectures=("Alias",))
        with self.assertRaisesRegex(ValueError, "conflict"):
            register_many(("same_decl1",), ModelAdapter, architectures=("Alias",), layer_semantics=plugin_layers,
                          independent_attention_width=True)

    def test_non_square_geometry_is_explicit_and_v1_roundtrip_is_unchanged(self):
        name = "test_asymmetric_projection"
        fields = dict(model_id="snapshot", model_type=name, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      head_dim=12, vocab_size=64, max_position_embeddings=128)
        with self.assertRaisesRegex(ValueError, "hidden_size"): ModelGeometry(**fields)
        register_many((name,), ModelAdapter, independent_attention_width=True)
        self.addCleanup(unregister, name)
        g = ModelGeometry(**fields)
        doc = g.as_dict()
        self.assertNotIn("independent_attention_width", doc)
        self.assertEqual(ModelGeometry.from_dict(doc), g)
        for fam in ("llama", "olmoe", "mixtral", "unknown_aa"):
            with self.subTest(family=fam), self.assertRaisesRegex(ValueError, "hidden_size"):
                ModelGeometry.from_dict(dict(doc,model_type=fam))
        for fam in ("qwen3","qwen3_moe"):
            self.assertEqual(ModelGeometry.from_dict(dict(doc,model_type=fam)).head_dim,12)

    def test_registry_lookup_prevents_replaced_spec_becoming_an_execution_credential(self):
        spec = resolve_model(dict(model_type="llama"))
        # A caller-created dataclass copy is not the registered family identity.
        forged = replace(spec, family=replace(spec.family, public_entries=("not_a_command",)))
        with self.assertRaisesRegex(ValueError, "registered"): require_entry(forged, "not_a_command")
        name = "revocable_fixture"
        register_many((name,),ModelAdapter)
        try:
            saved = resolve_model(dict(model_type=name, num_hidden_layers=1, layer_types=["custom"]))
            self.assertEqual(saved.layers[0].ffn, "undeclared")
        finally: unregister(name)
        register_many((name,),ModelAdapter)
        self.addCleanup(unregister, name)
        with self.assertRaisesRegex(ValueError,"registered"): require_entry(saved,"serve")

    def test_builtin_metadata_widths_routes_and_layer_meanings(self):
        expected = {"llama":("dense","none","llama"), "qwen3":("dense","per_head","qwen3"),
                    "olmoe":("routed_moe","projection_width","olmoe"),
                    "qwen3_moe":("routed_moe","per_head","moe_research"),
                    "mixtral":("routed_moe","none","moe_research")}
        for k, (ffn,norm,route) in expected.items():
            s=resolve_model(dict(model_type=k, num_hidden_layers=1,num_attention_heads=8,
                                 num_key_value_heads=2,head_dim=16,hidden_size=128))
            with self.subTest(family=k):
                self.assertEqual((s.layers[0].ffn,s.layers[0].qk_norm,s.family.route),(ffn,norm,route))
                self.assertEqual(s.layers[0].heads,HeadGeometry(8,2,16))
        families=builtin_families()
        self.assertEqual(len(families),len({f.model_type for f in families}))
        self.assertEqual({f.model_type for f in families if f.allow_aligned},{"llama"})
        self.assertEqual({f.model_type for f in families if f.executor_factory},{"llama","qwen3","olmoe"})
        self.assertEqual({f.model_type for f in families if f.private_entry},{"qwen3_moe","qwen4_moe"})

    def test_wrapper_checks_exact_nested_architecture_before_private_binding(self):
        from layer_streaming.entry_binding import decide_entry
        route = "qwen4_hybrid_qsa_paged"
        for arch in (None, ["Qwen4MoeTextForCausalLM"], ["Qwen4MoeForCausalLM"],
                     ["LlamaForCausalLM"], "Qwen4MoeTextForCausalLM", ["UnknownLM"]):
            nested = {"model_type": "qwen4_moe_text", "architectures": arch}
            config = {"model_type": "qwen4_moe", "text_config": nested}
            def decision():
                return decide_entry(config, "qwen4_private_b1", device="sim", width=1,
                                    prefill=route, decode=route).require()
            with self.subTest(arch=arch):
                if arch is None or arch in (["Qwen4MoeTextForCausalLM"], ["Qwen4MoeForCausalLM"]):
                    self.assertEqual(decision().route, "qwen4_sim_private_b1")
                else:
                    with self.assertRaisesRegex(ValueError, "architecture"): decision()
