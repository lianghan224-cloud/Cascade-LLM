from types import SimpleNamespace
import unittest

from layer_streaming.adapter import ModelAdapter
from layer_streaming.model_registry import HeadGeometry, LayerSpec, resolve_model, require_entry, unregister
from layer_streaming.plugins import _load_adapter

class StandardAdapter(ModelAdapter):
    pass

class ExamplePlugin:
    name = 'fixture_family'
    model_types = ('fixture_family',)
    architectures = ('FixtureForCausalLM',)
    independent_attention_width = True
    def create_adapter(self):
        return StandardAdapter()
    def layer_semantics(self, config, index, declared_layer_type):
        return LayerSpec(index, 'gqa', 'dense', 'per_head', 'rotary', 'residual_add', ('paged_kv',),
                         HeadGeometry(4, 2, 8))

class ModelCompatibilityPlugin(unittest.TestCase):
    def test_installed_plugin_declaration_reaches_registry_without_execution(self):
        plugin = ExamplePlugin()
        ep = SimpleNamespace(name='fixture', dist=SimpleNamespace(name='fixture-dist'), load=lambda: plugin)
        self.addCleanup(unregister, 'fixture_family')
        self.assertEqual(_load_adapter(ep), 'fixture_family')
        spec = resolve_model({'model_type':'fixture_family','architectures':['FixtureForCausalLM'],
                              'num_hidden_layers': 2})
        self.assertEqual(spec.origin, 'fixture-dist:fixture')
        self.assertIsInstance(spec.adapter(), StandardAdapter)
        self.assertEqual([layer.heads.head_dim for layer in spec.layers], [8, 8])
        self.assertEqual([layer.qk_norm for layer in spec.layers], ['per_head','per_head'])
        self.assertTrue(spec.family.independent_attention_width)
        for task in ('run', 'chat', 'benchmark'):
            with self.subTest(task=task), self.assertRaises(ValueError):
                require_entry(spec, task)

    def test_registry_collision_from_plugin_does_not_steal_builtin(self):
        plugin = ExamplePlugin()
        plugin.model_types = ('fixture_family', 'llama')
        ep = SimpleNamespace(name='fixture', dist=SimpleNamespace(name='fixture-dist'), load=lambda: plugin)
        self.addCleanup(unregister, 'fixture_family')
        with self.assertRaises(ValueError): _load_adapter(ep)
        with self.assertRaises(ValueError): resolve_model({'model_type':'fixture_family'})
        self.assertEqual(resolve_model({'model_type':'llama'}).origin, 'cascade-llm-core')
