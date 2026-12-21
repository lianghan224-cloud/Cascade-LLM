"""CPU tests for explicit service construction, not Native GPU qualification."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, replace
from io import StringIO
import json
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig

from layer_streaming.adapter import LlamaModelAdapter, ModelAdapter, register_model_adapter, unregister_model_adapter
from layer_streaming.attention.paged import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa_b2 import NAME as SHORT
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k import NAME as FUSED
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import (
    NAME as SERIAL, NativeFlashSDPAB2_2KSerialAttentionBackend,
)
from layer_streaming.attention.paged.native_flash_sdpa_b4_short import NAME as FOUR
from layer_streaming.batch_scheduler import ContinuousBatchScheduler
from layer_streaming.batch_service_plan import BatchServiceModel, resolve_phased_batch_service
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.llama31 import Llama31DecodeExecutor
from tools import serve_gloo_pp_cpu as cli

GATHER = "gather_sdpa_prefill"
CPU_NO_CUDA = (
    "torch.cuda.get_device_capability", "torch.cuda.init", "torch.ops.load_library",
    "layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",
    "layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op",
    "layer_streaming.attention.paged.flash2_bf16.flash2_kernel",
    "layer_streaming.providers.generic_cuda.nvrtc._load_nvrtc",
)
PROFILES = (
    ("--native-b2", SHORT, (1, 2), 64, 64, 64, 8, 4 << 20, 0),
    ("--native-b4-short", FOUR, (1, 2, 4), 64, 64, 64, 16, 16 << 20, 0),
    ("--native-b2-2k", FUSED, (1, 2), 2048, 2050, 2051, 258, 128 << 20, 128 << 20),
    ("--native-b2-2k-serial-attention", SERIAL, (1, 2), 2048, 2050, 2051, 258, 128 << 20, 128 << 20),
)


def checkpoint_config(**extra):
    cfg = dict(vocab_size=128256, hidden_size=4096, intermediate_size=14336,
               num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
               max_position_embeddings=131072, rope_theta=500000, torch_dtype="bfloat16",
               rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0,
                                 high_freq_factor=4.0, original_max_position_embeddings=8192))
    return LlamaConfig(**(cfg | extra))


class ExternalAdapter(ModelAdapter):
    """Only the test's trusted factory registers this independent adapter."""

    def declare_phased_batch_model(self, config):
        return BatchServiceModel(config.geometry, config.dtype)

    def validate_phased_batch_executor(self, config, executor, *, device, kv_runtime):
        if executor.config is not config or executor.kv_cache is not kv_runtime:
            raise ValueError("external executor was not initialized with this declared model")


class ConstructionTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for target in CPU_NO_CUDA:
            self.stack.enter_context(patch(target, side_effect=AssertionError(f"unexpected CUDA: {target}")))
        self.addCleanup(lambda: self.assertFalse(torch.cuda.is_initialized()))
        self.registry = default_paged_registry()
        self.adapter = ExternalAdapter()
        self.config = SimpleNamespace(model_type="fixture_only_not_a_known_model", geometry=(32, 8, 128),
                                      dtype="bf16", max_position_embeddings=8192, vocab_size=99)
        register_model_adapter(self.config.model_type, lambda:self.adapter)
        self.addCleanup(unregister_model_adapter, self.config.model_type)

    def resolve(self, decode=SERIAL, prefill=GATHER):
        return resolve_phased_batch_service(self.registry, decode=decode, prefill=prefill)

    def test_existing_numeric_and_schedule_caps_are_read_from_registered_providers(self):
        for flag, name, widths, prefill, visible, reserve, pages, decode_ws, prefill_ws in PROFILES:
            with self.subTest(flag=flag):
                plan = self.resolve(name)
                self.assertEqual((plan.decode, plan.prefill), (name, GATHER))
                cap = plan.capability
                self.assertEqual((cap.decode_widths, cap.full_prefill_tokens,
                                  cap.visible_tokens, cap.reservation_tokens),
                                 (widths, prefill, visible, reserve))
                self.assertEqual((cap.page_size, plan.min_pages, plan.decode_workspace_bytes,
                                  plan.prefill_workspace_bytes), (16, pages, decode_ws, prefill_ws))
                self.assertIs(plan.registry, self.registry)
                model = plan.qualify_model(self.config, device="cuda:0")
                self.assertIs(model.adapter, self.adapter)
                with self.assertRaises(FrozenInstanceError):
                    plan.decode_workspace_bytes = 0

    def test_unknown_legacy_reference_or_wrong_workload_never_resolves(self):
        for decode, prefill, failure in (
            ("missing", GATHER, "not registered"),
            (SERIAL, "missing", "not registered"),
            ("generic_cuda", GATHER, "no qualified phased"),
            (SERIAL, "reference_paged_exact", "Gather/no-reference"),
        ):
            with self.subTest(decode=decode, prefill=prefill), self.assertRaisesRegex(ValueError, failure):
                self.resolve(decode, prefill)
        gather = self.registry.get(GATHER).attention_backend
        with patch.object(gather, "workload_kinds", ("chunked_prefill",)):
            self.assertTrue(gather.capability().supports_prefill)
            with self.assertRaisesRegex(ValueError, "registered KV append/copy and Prefill"):
                self.resolve()
        backend = self.registry.get(SERIAL).attention_backend
        for route in (backend,gather):
            caps = route.capability()
            for feature in ("supports_gqa", "supports_partial_tail"):
                with (self.subTest(route=route.name, feature=feature),
                      patch.object(route, "capability", return_value=replace(caps, **{feature:False})),
                      self.assertRaisesRegex(ValueError, "numeric or workspace")):
                    self.resolve()
        with patch.object(backend, "is_reference", True), self.assertRaisesRegex(ValueError, "numeric or workspace"):
            self.resolve()
        for layouts in (dict(architecture="sm89"), dict(kv_layout="wrong"), dict(workspace_bytes=0),
                        dict(prefill_workloads=("full_prefill", "chunked_prefill")), dict(failure_fallback=True)):
            with self.subTest(layouts=layouts), patch.object(
                    backend, "admission_profile", replace(backend.admission_profile, **layouts)):
                with self.assertRaises(ValueError):
                    self.resolve()

    def test_incompatible_or_unqualified_adapter_cannot_authorize_geometry(self):
        plan = self.resolve()
        for geometry,dtype in (((16,16,128),"bf16"), ((32,8,128),"fp16"), ((32,True,128),"bf16")):
            config = SimpleNamespace(model_type=self.config.model_type, geometry=geometry, dtype=dtype)
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "geometry or dtype"):
                plan.qualify_model(config, device="cuda:0")
        with self.assertRaisesRegex(ValueError, "no ModelAdapter is registered"):
            plan.qualify_model(SimpleNamespace(model_type="invented", geometry=(32, 8, 128),
                                               dtype="bf16"), device="cuda:0")
        with self.assertRaisesRegex(ValueError, "is not admitted"):
            plan.qualify_model(self.config, device="cuda:0", expected_adapter_type=LlamaModelAdapter)
        with self.assertRaisesRegex(ValueError, "explicit CUDA ordinal"):
            plan.qualify_model(self.config, device="cuda")
        self.assertIs(type(plan.qualify_model(checkpoint_config(), device="cuda:0").adapter),
                      LlamaModelAdapter)
        for extra in (dict(attention_bias=True), dict(mlp_bias=True), dict(pretraining_tp=2),
                      dict(hidden_act="relu"), dict(intermediate_size=1024)):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "unquantized Llama"):
                plan.qualify_model(checkpoint_config(**extra), device="cuda:0")

    def test_same_registry_binding_supports_external_adapter_but_rejects_drift(self):
        plan = self.resolve()
        bundle = self.registry.get(SERIAL)
        backend = bundle.attention_backend
        with patch("layer_streaming.kv.runtime.validate_runtime_provider", return_value=backend):
            kv = self.stack.enter_context(PagedKVRuntime(
                1, 32, 8, 128, 258, device="cpu", dtype=torch.bfloat16, provider_registry=self.registry,
                policy=KVPolicy(attention_backend=SERIAL), prefill_backend=GATHER))
        executor = SimpleNamespace(config=self.config, requestwise_linear=True, begin=lambda *a:None,
                                   finish=lambda *a:None, kv_cache=kv)
        # Only device identity is emulated; the page pool lives in CPU memory.
        kv.device = torch.device("cuda:0")
        runtime = SimpleNamespace(device=kv.device, run=lambda *a:None,
                                  max_work_item_requests=2, max_work_item_tokens=2048)
        model = plan.qualify_model(self.config, device="cuda:0")
        rogue = SimpleNamespace(declare_phased_batch_model=self.adapter.declare_phased_batch_model,
                                validate_phased_batch_executor=lambda *a,**kw:None)
        for substitution in (dict(adapter=rogue), dict(_config=SimpleNamespace(**vars(self.config)))):
            with self.subTest(substitution=substitution), self.assertRaisesRegex(ValueError, "changed after qualification"):
                replace(model, **substitution).bind(kv, executor, runtime)
        with patch.object(self.config, "vocab_size", 100):
            with self.assertRaisesRegex(ValueError, "changed after qualification"):
                model.bind(kv, executor, runtime)
        with patch.object(executor, "config", SimpleNamespace(**vars(self.config))):
            with self.assertRaisesRegex(ValueError, "not initialized"):
                model.bind(kv, executor, runtime)
        with patch.object(runtime, "device", torch.device("cuda:1")):
            with self.assertRaisesRegex(ValueError, "device, numeric geometry"):
                model.bind(kv, executor, runtime)
        with patch.object(kv.page_pool, "reserved_free_pages", 1):
            with self.assertRaisesRegex(ValueError, "usable page capacity"):
                model.bind(kv, executor, runtime)
        b = model.bind(kv, executor, runtime)
        scheduler = ContinuousBatchScheduler(kv, executor, runtime, schedule_binding=b, max_active=2,
                                             max_batch_size=2, prefill_chunk_tokens=2048)
        self.addCleanup(scheduler.close)
        self.assertEqual(scheduler.max_context_tokens, 2051)
        with patch.object(kv.dispatcher, "prefill_provider_name", "reference_paged_exact"):
            with self.assertRaisesRegex(ValueError, "registered construction plan"):
                model.bind(kv, executor, runtime)
        with patch.object(kv.dispatcher, "registry", default_paged_registry()):
            with self.assertRaisesRegex(ValueError, "registered construction plan"):
                model.bind(kv, executor, runtime)
        self.registry.register(replace(bundle, attention_backend=NativeFlashSDPAB2_2KSerialAttentionBackend()),
                               replace=True)
        # The sealed native dispatcher rejects the changed physical Decode
        # provider before the outer service would report its own drift error.
        from layer_streaming.kv.errors import KVUnsupportedError
        with self.assertRaisesRegex(KVUnsupportedError, "bound Decode provider does not match native profile"):
            model.bind(kv, executor, runtime)
        self.assertEqual(len(kv.request_table), 0)
        self.assertEqual(kv.page_pool.allocated_pages, 0)


class PublicConstructionTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for target in CPU_NO_CUDA:
            self.stack.enter_context(patch(target, side_effect=AssertionError(f"unexpected CUDA: {target}")))
        self.addCleanup(lambda: self.assertFalse(torch.cuda.is_initialized()))
        self.directory = self.stack.enter_context(TemporaryDirectory())
        checkpoint_config().save_pretrained(self.directory)
        self.manifest = self.stack.enter_context(patch.object(cli.CheckpointManifest, "from_path"))
        self.visible = self.stack.enter_context(patch.object(cli, "require_visible_cuda"))

    def arguments(self, profile, *, plan=True):
        flag, _, widths, prefill, _, _, pages, *_ = profile
        return ["--checkpoint", self.directory, "--device", "cuda", "--mode", "single",
                "--max-active", str(widths[-1]), "--max-batch-size", str(widths[-1]),
                "--prefill-chunk-tokens", str(prefill), "--page-count", str(pages),
                "--host-budget-mib", "19456", flag] + (["--plan-only"] if plan else [])

    def test_all_native_public_plans_stay_probe_free(self):
        for profile in PROFILES:
            flag, name, widths, prefill, _, reserve, _, decode_ws, _ = profile
            output = StringIO()
            with self.subTest(flag=flag), redirect_stdout(output):
                cli.main(self.arguments(profile))
                record = json.loads(output.getvalue())[flag[2:].replace("-", "_")]
                self.assertEqual((record["decode"], record["prefill"], record["decode_slots"],
                                  record["max_context"], record["workspace_reserve_bytes"]),
                                 (name, GATHER, widths[-1], reserve, decode_ws))
                self.assertEqual(record["status"], "experimental_not_device_qualified")
        self.visible.assert_not_called()

    def test_public_rejections_happen_before_weight_manifest_or_kv(self):
        cases = (["--page-count", "257"], ["--page-size", "32"], ["--max-batch-size", "1"],
                 ["--requestwise-numerics"], ["--kv-prefill-backend", GATHER],
                 ["--slots", "1"], ["--host", "0.0.0.0"], ["--safety-margin-mib", "1023"])
        with patch.object(cli, "PagedKVRuntime") as pages:
            for flags in cases:
                with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ex:
                    cli.main(self.arguments(PROFILES[-1]) + flags)
                self.assertEqual(ex.exception.code, 2)
            self.manifest.assert_not_called()
            pages.assert_not_called()
        self.visible.assert_not_called()

    def test_bad_registered_prefill_rejected_by_cli_before_weight_manifest_or_kv(self):
        registry = default_paged_registry()
        prefill = registry.get(GATHER)
        reference = registry.get("reference_paged_exact").attention_backend
        registry.register(replace(prefill, attention_backend=reference), replace=True)
        failure = StringIO()
        with (patch("layer_streaming.attention.paged.default_paged_registry", return_value=registry),
              patch.object(cli, "PagedKVRuntime") as pages,
              redirect_stderr(failure), self.assertRaises(SystemExit) as ex):
            cli.main(self.arguments(PROFILES[-1]))
        self.assertEqual(ex.exception.code, 2)
        self.assertIn("registered KV append/copy and Prefill", failure.getvalue())
        self.manifest.assert_not_called()
        pages.assert_not_called()

    def test_registry_replacement_during_manifest_check_fails_before_allocation(self):
        registry = default_paged_registry()
        original = registry.get(SERIAL)

        def replace_after_resolving(*args, **kwargs):
            registry.register(replace(original, attention_backend=NativeFlashSDPAB2_2KSerialAttentionBackend()),
                              replace=True)
            return SimpleNamespace(validate=lambda *a,**kw:SimpleNamespace(raise_for_error=lambda:None))

        self.manifest.side_effect = replace_after_resolving
        failure = StringIO()
        with (patch.dict(os.environ, {}, clear=False),
              patch("layer_streaming.attention.paged.default_paged_registry", return_value=registry),
              patch.object(cli, "PagedKVRuntime") as pages,
              patch.object(cli, "DenseRankStreamingEngine") as engine,
              patch("torch.cuda.set_device") as device_set,
              redirect_stderr(failure), self.assertRaises(SystemExit) as ex):
            os.environ.pop("WORLD_SIZE", None)
            cli.main(self.arguments(PROFILES[-1], plan=False))
        self.assertEqual(ex.exception.code, 2)
        self.assertIn("provider changed after construction", failure.getvalue())
        self.manifest.assert_called_once()
        pages.assert_not_called()
        engine.assert_not_called()
        device_set.assert_not_called()

    def test_public_live_bootstrap_uses_one_registered_route_and_existing_binding(self):
        # Actual CLI, registry, PagedKV (CPU memory), binding and scheduler;
        # GPU hardware admission, model construction and HTTP listen are isolated.
        events = []
        registry = default_paged_registry()
        backend = registry.get(SERIAL).attention_backend
        runtime = SimpleNamespace(device=torch.device("cuda:0"), run=lambda *a:None,
                                  max_work_item_requests=2, max_work_item_tokens=2048)

        def kv(**kwargs):
            self.assertIs(kwargs["provider_registry"], registry)
            self.assertFalse(kwargs["allow_reference"])
            self.assertEqual(kwargs["prefill_backend"], GATHER)
            self.assertEqual(kwargs["policy"].attention_backend, SERIAL)
            with patch("layer_streaming.kv.runtime.validate_runtime_provider", return_value=backend):
                live = PagedKVRuntime(**(kwargs | {"device":"cpu", "layer_count":1}))
            live.device = kwargs["device"]
            events.append(live)
            return live

        def engine(config, *args, **kwargs):
            executor = Llama31DecodeExecutor.__new__(Llama31DecodeExecutor)
            executor.config, executor.requestwise_linear = config, True
            executor.resident, executor.kv_cache = SimpleNamespace(device=args[-2]), args[-1]
            self.assertIs(args[-1], events[0])
            return SimpleNamespace(resident={}, executor=executor, local_plan=None, runtime=runtime,
                                   timings_seconds=dict(arena_allocation=0,checkpoint_fill=0,resident_load=0),
                                   close=lambda:events.append("closed"))

        def inspect(server, service):
            sched = service.scheduler
            self.assertIs(sched.kv_runtime, events[0])
            self.assertIs(sched.kv_runtime.attention_backend, backend)
            self.assertIs(sched.model_runtime, runtime)
            self.assertEqual(sched.max_context_tokens, 2051)
            events.append("bound")

        with patch.dict(os.environ, {}, clear=False), redirect_stdout(StringIO()), ExitStack() as stack:
            os.environ.pop("WORLD_SIZE", None)
            for target, kwargs in (
                    ("layer_streaming.attention.paged.default_paged_registry", dict(return_value=registry)),
                    ("torch.cuda.set_device", dict(return_value=None)),
                    ("torch.cuda.mem_get_info", dict(return_value=(64 << 30, 64 << 30))),
                    ("torch.cuda.synchronize", dict(return_value=None)),
                    ("torch.cuda.empty_cache", dict(return_value=None)),
                    ("tools.serve_gloo_pp_cpu.resource_config", dict(return_value={})),
                    ("tools.serve_gloo_pp_cpu.PagedKVRuntime", dict(side_effect=kv)),
                    ("tools.serve_gloo_pp_cpu.DenseRankStreamingEngine", dict(side_effect=engine)),
                    ("tools.serve_gloo_pp_cpu.AutoTokenizer.from_pretrained", dict(return_value=object())),
                    ("tools.serve_gloo_pp_cpu.collect_stop_token_ids", dict(return_value=())),
                    ("tools.serve_gloo_pp_cpu.make_http_server", dict(return_value=SimpleNamespace(
                        server_port=8000, serve_forever=lambda:None,server_close=lambda:None)))):
                stack.enter_context(patch(target, **kwargs))
            cli.main(self.arguments(PROFILES[-1], plan=False), on_listening=inspect)
        self.assertEqual(events[1:], ["bound", "closed"])
        self.assertEqual(events[0].page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
