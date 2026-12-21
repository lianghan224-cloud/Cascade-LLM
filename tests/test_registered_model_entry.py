"""Registered entry selection; CPU-only, including stale and unqualified routes."""
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from layer_streaming.adapter import LlamaModelAdapter, register_model_adapter, unregister_model_adapter
from layer_streaming.attention.paged import default_paged_registry
from layer_streaming.backend_plan import resolve_backend_plan
from layer_streaming.entry_binding import _FACTORIES, decide_entry
from layer_streaming.llama31 import Llama31DecodeExecutor
from layer_streaming.model_config import load_local_model_config, require_dense_executor
from layer_streaming.model_registry import resolve_model


class RegisteredEntryTest(unittest.TestCase):
    def test_aligned_must_be_explicitly_admitted_for_that_family(self):
        cfg = {"model_type": "qwen3"}
        p = resolve_backend_plan(cfg, "run", aligned=True, device="cuda:0")
        with self.assertRaisesRegex(ValueError, "aligned"):
            p.factory()
        for name in ("qwen3","olmoe"):
            with self.assertRaisesRegex(ValueError, "aligned"):
                decide_entry({"model_type":name}, "serve", aligned=True).require()
        self.assertEqual(decide_entry({"model_type":"llama"}, "run", aligned=True).executor, "aligned")

    def test_rank_factory_is_same_model_config_device_task_and_profile(self):
        cfg = {"model_type":"llama","hidden_size":128}
        p = resolve_backend_plan(cfg, "serve", device="cuda:1")
        self.assertIs(p.legacy_rank_factory(dict(cfg), device="cuda:1", numerics="native"), Llama31DecodeExecutor)
        for plan, config, device, profile in (
            (p, dict(cfg,hidden_size=64), "cuda:1", "native"),
            (p, cfg,"cuda:0","native"),
            (p, cfg,"cuda:1","aligned_bf16"),
            (resolve_backend_plan(cfg, "run"), cfg,"cuda:1","native"),
            (resolve_backend_plan(cfg, "serve",plan_only=True), cfg,"cuda:1","native"),
            (resolve_backend_plan({"model_type":"qwen3"},"serve"), {"model_type":"qwen3"},"cuda:1","native"),
        ):
            with self.subTest(plan=plan.route, device=device, profile=profile), self.assertRaises(ValueError):
                plan.legacy_rank_factory(config, device=device, numerics=profile)

    def test_misbound_constructor_rejected_even_before_plan_is_built(self):
        with patch.dict(_FACTORIES, llama=_FACTORIES['qwen3']):
            with self.assertRaisesRegex(ValueError, 'registered executor changed'):
                resolve_backend_plan({"model_type":"llama"},"run")

    def test_direct_binding_cannot_swap_model_route_or_constructor(self):
        # This is a Python contract against accidental substitution, not a sandbox.
        cfg = {"model_type":"llama"}
        for task, opts, substitutions in (
            ("run", {}, (dict(executor="qwen3"),dict(route="qwen3",executor="qwen3"),
                         dict(executor="cpu_reference"),dict(executor="aligned"))),
            ("plan", {}, (dict(executor="llama"),)),
            ("serve", dict(phased="native"), (dict(executor="llama"),)),
        ):
            original = decide_entry(cfg, task, **opts)
            for changes in substitutions:
                with self.subTest(task=task,changes=changes), self.assertRaisesRegex(ValueError,"not supported"):
                    replace(original, **changes).factory()
        q4={"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}
        p=decide_entry(q4,"qwen4_private_b1",device="sim",width=1,
                       prefill="qwen4_hybrid_qsa_paged",decode="qwen4_hybrid_qsa_paged")
        with self.assertRaisesRegex(ValueError,"not supported"):
            replace(p,route="qwen4_cuda_private_b1",executor="qwen4_cuda_private_b1").factory()

    def test_outer_plan_cannot_change_mode_device_factory_or_service(self):
        cfg={"model_type":"llama"}
        offline=resolve_backend_plan(cfg, "serve", plan_only=True, device="cuda:0")
        live=resolve_backend_plan(cfg, "serve", device="cuda:0")
        for changed, ordinal in (
            (replace(offline,plan_only=False), "cuda:0"),
            (replace(live,device="cuda:1"), "cuda:1"),
            (replace(live,device="cuda"), "cuda:1"),
            (replace(live,_executor_factory=None), "cuda:0"),
            (replace(live,_factory_descriptor=None), "cuda:0"),
            (replace(live,linear=object()), "cuda:0"),
            (replace(live,service=object()), "cuda:0"),
        ):
            with self.subTest(device=ordinal), self.assertRaisesRegex(ValueError,"not supported"):
                changed.legacy_rank_factory(cfg, device=ordinal, numerics="native")

    def test_external_registration_is_not_a_phased_or_private_execution_certificate(self):
        name = 'fixture_model_no_static_entry'
        register_model_adapter(name,LlamaModelAdapter,origin="test_registered_model_entry",architectures=("FixtureExecutor",))
        self.addCleanup(unregister_model_adapter, name)
        c={"model_type":name,"architectures":["FixtureExecutor"]}
        with TemporaryDirectory() as root:
            (Path(root)/'config.json').write_text(json.dumps(c))
            with patch('layer_streaming.model_config.AutoConfig.from_pretrained',side_effect=AssertionError('HF config')):
                loaded=load_local_model_config(root)
            self.assertIsInstance(loaded,SimpleNamespace)
            with self.assertRaisesRegex(ValueError,'Dense executor'):
                require_dense_executor(loaded)
            with self.assertRaisesRegex(ValueError, 'explicit phased'):
                decide_entry(loaded,'serve').require()
        # A real public phased binding can be selected but the unqualified adapter
        # cannot borrow Llama's numeric profile, execute, or obtain a direct factory.
        from layer_streaming.attention.paged.native_flash_sdpa_b4_short import NAME as provider
        plan = resolve_backend_plan(loaded, "serve", device="cuda:0", phased=provider, width=2,
                                    prefill="gather_sdpa_prefill", decode=provider)
        plan=plan.with_phased_service(default_paged_registry(),prefill="gather_sdpa_prefill",decode=provider)
        with self.assertRaises(ValueError):
            plan.qualify_service_model(loaded, device="cuda:0")
        with self.assertRaises(ValueError): plan.factory()
        picked=decide_entry(loaded, "plan").require()
        unregister_model_adapter(name)
        with self.assertRaises(ValueError): picked.require()
        with self.assertRaises(ValueError): plan.require()

    def test_research_b1_requires_exact_capability_route_width_and_device(self):
        q4={"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}
        route="qwen4_hybrid_qsa_paged"
        def pick(c,device='sim',width=1):
            return decide_entry(c,'qwen4_private_b1',device=device,width=width,prefill=route,decode=route)
        self.assertEqual(pick(q4).require().executor,'qwen4_sim_private_b1')
        self.assertEqual(pick(q4,'cuda:2').require().executor,'qwen4_cuda_private_b1')
        for c,device,width in ((q4,'cuda',1),(q4,'sim',True),(q4,'sim',2),({"model_type":"qwen4_moe_text"},'sim',1)):
            with self.subTest(device=device,width=width), self.assertRaises(ValueError):
                pick(c,device,width).require()
        impostor=replace(resolve_model({"model_type":"llama"}),family=resolve_model(q4).family)
        with self.assertRaisesRegex(ValueError,"registration"):
            pick(impostor)

    def test_real_serve_cli_rejects_model_or_raw_config_change_before_resources(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from tools import serve_gloo_pp_cpu as cli
        with TemporaryDirectory() as root:
            path=Path(root)/"config.json"
            original={"model_type":"llama","hidden_size":64}
            for mutate in ("different_model","same_family_different_values"):
                path.write_text(json.dumps(original))
                def load(_):
                    if mutate=="different_model":
                        return SimpleNamespace(model_type="qwen3")
                    path.write_text(json.dumps(dict(original,hidden_size=128)))
                    return SimpleNamespace(**original)
                errors=StringIO()
                with patch.object(cli,"load_local_model_config",side_effect=load), \
                     patch.object(cli.CheckpointManifest,"from_path") as shards, \
                     patch.object(cli,"require_visible_cuda") as devices, redirect_stderr(errors), \
                     self.assertRaises(SystemExit) as ex:
                    cli.main(["--checkpoint",root,"--mode","single","--plan-only","--device","cuda"])
                self.assertEqual(ex.exception.code,2)
                self.assertIn("checkpoint config or model registration changed",errors.getvalue())
                shards.assert_not_called()
                devices.assert_not_called()

    def test_metadata_only_never_acquires_phased_execution(self):
        q4={"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}
        p=resolve_backend_plan(q4,"serve",plan_only=True)
        self.assertEqual(p.route,"metadata")
        with self.assertRaisesRegex(ValueError,"serve binding"):
            p.with_phased_service(default_paged_registry(),prefill="gather_sdpa_prefill",decode="generic_cuda")
