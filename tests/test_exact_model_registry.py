import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from layer_streaming.adapter import adapter_for_config, LlamaModelAdapter
from layer_streaming.model_registry import register_many, require_entry, resolve_model, unregister
from layer_streaming.model_inspection import _bind, inspect_checkpoint, matrix_specs


class ResolverContract(TestCase):
    def test_type_and_arch_must_be_exact_and_noncontradictory(self):
        for raw in ({"model_type":"unmapped","architectures":["NotLlamaForCausalLM"]},
                    {"model_type":"qwen3","architectures":["LlamaForCausalLM"]},
                    *({"model_type":"llama","architectures":v} for v in (False,0,{},"")),
                    {"architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"model_type":"llama"}},
                    {"architectures":"LlamaForCausalLM"},
                    {"model_type":"unknown","architectures":["LlamaForCausalLM"]}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                resolve_model(raw)
        self.assertIsInstance(adapter_for_config({"architectures":["LlamaForCausalLM"]}),LlamaModelAdapter)
        with self.assertRaisesRegex(ValueError,"unsupported model task"):
            resolve_model({"model_type":"llama"},task="vision")

    def test_registration_collision_is_atomic_and_explains_origins(self):
        register_many(("llama",), LlamaModelAdapter)
        register_many(("llama",), LlamaModelAdapter, "cascade-llm-core")
        self.assertIsInstance(resolve_model({"model_type":"llama"}).adapter(),LlamaModelAdapter)
        with self.assertRaisesRegex(ValueError,"cascade-llm-core.*my_distribution"):
            register_many(("unique_transient","llama"),LlamaModelAdapter,"my_distribution")
        with self.assertRaisesRegex(ValueError,"no ModelAdapter"):
            resolve_model({"model_type":"unique_transient"})
        register_many(("unique_transient",),LlamaModelAdapter,"origin_A")
        self.addCleanup(unregister,"unique_transient")
        with self.assertRaisesRegex(ValueError,"origin_A.*origin_B"):
            register_many(("unique_transient",),LlamaModelAdapter,"origin_B")

    def test_qwen3_moe_non_square_and_scope(self):
        raw = dict(model_type="qwen3_moe",architectures=["Qwen3MoeForCausalLM"],hidden_size=2048,
                   num_attention_heads=32,num_key_value_heads=4,head_dim=128,num_hidden_layers=48,
                   intermediate_size=6144,moe_intermediate_size=768,num_experts=128,num_experts_per_tok=8,
                   max_position_embeddings=40960,vocab_size=151936,rms_norm_eps=1e-6,
                   hidden_act="silu",tie_word_embeddings=False,torch_dtype="bfloat16",norm_topk_prob=True,
                   rope_theta=1000000,decoder_sparse_step=1,mlp_only_layers=[])
        spec=resolve_model(raw)
        matrices=matrix_specs(spec)
        self.assertEqual({(m["n"],m["k"]) for m in matrices if m["matrix"]=="self_attn.q_proj.weight"},{(4096,2048)})
        self.assertEqual({(m["n"],m["k"]) for m in matrices if m["matrix"]=="self_attn.o_proj.weight"},{(2048,4096)})
        self.assertEqual(len(spec.adapter().enumerate_weights(raw)),18867)
        self.assertEqual(len(spec.layers),48)
        with TemporaryDirectory() as d:
            (Path(d)/"config.json").write_text(json.dumps(raw))
            report=inspect_checkpoint(d)
            self.assertEqual(report["native_decode_static"]["requested_geometry"],(32,4,128))
            self.assertEqual(report["native_decode_static"]["matching_profile_declarations"],[])

        with self.assertRaisesRegex(ValueError,"does not support"):
            require_entry(spec,"serve")

    def test_fused_slices_no_implicit_broadcast_or_overlapping_targets(self):
        key="model.language_model.layers.2.mlp.experts.gate_up_proj"
        bindings=list(_bind(key,(3,8,5),"bfloat16","linear"))
        self.assertEqual(len(bindings),6)
        self.assertEqual({(x.layer,x.expert,x.target) for x in bindings},
                         {(2,e,"expert."+role) for e in range(3) for role in ("gate","up")})
        for e in range(3):
            got=[x.source_slice for x in bindings if x.expert==e]
            self.assertEqual(got,[((e,e+1),(0,4),(0,5)),((e,e+1),(4,8),(0,5))])
        with self.assertRaisesRegex(ValueError,"odd"):
            list(_bind(key,(2,3,5),"float32","linear"))

    def test_qwen4_text_identification_never_invents_a_verified_wrapper(self):
        with self.assertRaisesRegex(ValueError,"text_config"):
            resolve_model({"model_type":"qwen4_moe","text_config":{"model_type":"qwen3"}})
        with TemporaryDirectory() as d:
            Path(d,"config.json").write_text(json.dumps({"model_type":"qwen4_moe_text"}))
            with patch("torch.cuda.init",side_effect=AssertionError("CUDA must remain unused")):
                report=inspect_checkpoint(d)
            self.assertEqual(report["structural"]["status"],"config_only")
            self.assertFalse(report["production_admitted"])
            self.assertEqual(report["runtime"]["status"],"unsupported")
            self.assertEqual(report["numerical"]["status"],"not_tested")
            self.assertEqual(report["matrices"],[])

    def test_qwen4_same_metadata_serving_and_validation_missing_shard(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch
        from tests.test_qwen4_text_preflight import config,fixture
        from safetensors.torch import save_file
        from tools.serve_gloo_pp_cpu import main as serve
        # Direct public validation script and public serve parser; no tokenizer/model payload load.
        from layer_streaming import cli
        with TemporaryDirectory() as d:
            root=Path(d)
            c=config()
            c["dtype"]=c["text_config"].pop("dtype")
            weights=fixture(root,c)
            save_file(weights,str(root/"model.safetensors"))
            (root/"tokenizer_config.json").write_text('{"tokenizer_class":"FixtureTokenizer"}')
            # This is a structural file-presence witness only, not a usable vocabulary.
            (root/"tiktoken.model").write_text("YQ== 0\n")
            with patch("torch.cuda.init",side_effect=AssertionError("CUDA prohibited")), patch("safetensors.safe_open",side_effect=AssertionError("payload read")):
                with redirect_stdout(StringIO()) as output:
                    result=serve(["--checkpoint",d,"--mode","single","--plan-only"])
                service=json.loads(output.getvalue())["model_compatibility"]
                with redirect_stdout(StringIO()):
                    code=cli.main(["validate","--checkpoint",d,"--metadata-only","--output",str(root/"report.json")])
                validation=json.loads((root/"report.json").read_text())["model_compatibility"]
            self.assertEqual(code,0)
            self.assertEqual(service["model"],validation["model"])
            self.assertEqual(service["matrices"],validation["matrices"])
            self.assertEqual(service["structural"],validation["structural"])
            self.assertEqual(service["structural"]["status"],"headers_valid")
            self.assertEqual(service["state_budget"]["device_fit"],"not_proven")
            self.assertFalse(service["production_admitted"])
            c["text_config"]["eos_token_id"]=10**8
            (root/"config.json").write_text(json.dumps(c))
            with redirect_stdout(StringIO()),self.assertRaises(SystemExit) as invalid_token:
                serve(["--checkpoint",d,"--mode","single","--plan-only"])
            self.assertEqual(invalid_token.exception.code,2)
            del c["text_config"]["eos_token_id"]
            (root/"config.json").write_text(json.dumps(c))
            (root/"model.safetensors").rename(root/"other.safetensors")
            (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{name:"missing.safetensors" for name in weights}}))
            with redirect_stdout(StringIO()),self.assertRaises(SystemExit) as caught:
                serve(["--checkpoint",d,"--mode","single","--plan-only"])
            self.assertEqual(caught.exception.code,2)

    def test_bad_geometry_duplicate_json_and_structural_only(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"config.json").write_text('{"model_type":"qwen3","model_type":"llama"}')
            with self.assertRaises(ValueError):
                resolve_model(root)
            (root/"config.json").write_text(json.dumps(dict(model_type="llama",
                 hidden_size=12,num_attention_heads=2,head_dim=5,num_hidden_layers=1)))
            with self.assertRaisesRegex(ValueError,"hidden_size"):
                inspect_checkpoint(root)

    def test_external_adapter_aliases_and_builtin_identity_do_not_conflict(self):
        class Example(LlamaModelAdapter):
            pass
        register_many(("unique_alias_model",),Example,"external_package",architectures=("ExactExternalLM",))
        self.addCleanup(unregister,"unique_alias_model")
        self.assertIsInstance(resolve_model({"architectures":["ExactExternalLM"]}).adapter(),Example)
        with self.assertRaisesRegex(ValueError,"conflicts"):
            resolve_model({"model_type":"unique_alias_model","architectures":["LlamaForCausalLM"]})
        with self.assertRaisesRegex(ValueError,"alias conflict"):
            register_many(("cannot_steal_builtin",),Example,"other",architectures=("LlamaForCausalLM",))

    def test_arch_only_config_ignores_path_substring(self):
        from layer_streaming.model_config import load_local_model_config
        with TemporaryDirectory(prefix="not-a-hf-family-") as d:
            root=Path(d)
            (root/"config.json").write_text(json.dumps({"architectures":["LlamaForCausalLM"],
                    "hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":16,
                    "intermediate_size":32,"num_hidden_layers":1}))
            with patch("transformers.AutoConfig.from_pretrained",side_effect=AssertionError("no filename heuristic")):
                self.assertEqual(load_local_model_config(root).model_type,"llama")
            self.assertEqual(resolve_model(root).config["model_type"],"llama")

    def test_qwen4_budget_rejects_unsupported_dtype_without_keyerror(self):
        from tests.test_qwen4_text_preflight import config
        raw = config()
        raw["text_config"]["dtype"]="float64"
        with TemporaryDirectory() as d:
            (Path(d)/"config.json").write_text(json.dumps(raw))
            report=inspect_checkpoint(d)
        self.assertEqual(report["state_budget"]["status"],"unsupported")
        self.assertIn("float64",report["state_budget"]["reason"])
        self.assertEqual(report["structural"]["status"],"invalid")
        self.assertFalse(report["production_admitted"])

    def test_tokenizer_forms_are_confined_and_never_selected(self):
        from layer_streaming.model_inspection import tokenizer_metadata
        from tests.test_qwen4_text_preflight import config
        spec=resolve_model(config())
        with TemporaryDirectory() as outer:
            root=Path(outer)/"checkpoint"
            root.mkdir()
            (root/"tiktoken.model").write_text("fixture")
            (root/"tokenizer_config.json").write_text('{"tokenizer_class":"Qwen4Tokenizer"}')
            compat=root/"tokenizer-compat"
            compat.mkdir()
            (compat/"tokenizer.json").write_text("not executed")
            (compat/"tokenizer_config.json").write_text('{"tokenizer_class":"TokenizersBackend"}')
            (compat/"chat_template.jinja").write_text("not rendered")
            report=tokenizer_metadata(root,spec)
            self.assertFalse(report["chat_template_present"])
            self.assertTrue(report["forms"]["tokenizer_compat"]["has_template_file"])
            self.assertFalse(report["selection_qualified"])
            self.assertIsNone(report["selected_form"])
            # No file contents from outside the checkpoint may be included.
            outside=Path(outer)/"private.json"
            outside.write_text('{"tokenizer_class":"OUTSIDE"}')
            (compat/"tokenizer_config.json").unlink()
            (compat/"tokenizer_config.json").symlink_to(outside)
            report=tokenizer_metadata(root,spec)
            self.assertEqual(report["status"],"invalid")
            self.assertEqual(report["forms"]["tokenizer_compat"]["status"],"invalid")
            self.assertNotIn("OUTSIDE",str(report))
