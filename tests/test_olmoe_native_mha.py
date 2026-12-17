"""Explicit OLMoE MHA admission and independent operand/lifecycle controls."""
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from layer_streaming import ExecutionPolicy
from layer_streaming.attention.paged.dispatcher import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import (
    NATIVE_FLASH_SDPA_MHA_DECODE as MHA,
    PREFILL,
    WORKSPACE_BYTES,
)
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.moe.olmoe_engine import (
    OlmoeStreamingEngine, olmoe_native_attention_plan, plan_olmoe_streaming,
)
from tests.test_moe_adapter import tiny_olmoe_config
from tests.test_native_flash_sdpa_decode import fixture
from tools.run_llama31 import parse_args


class OlmoeNativeMhaTest(unittest.TestCase):
    def setUp(self):
        registry = default_paged_registry()
        bundle = registry.get(MHA)
        self.generic = registry.get("generic_cuda")
        self.kv_backend = bundle.kv_kernel_backend
        self.native = bundle.attention_backend
        self.cfg = tiny_olmoe_config(
            hidden_size=2048, num_attention_heads=16, num_key_value_heads=16,
        )
        self.policy = ExecutionPolicy(vocab_chunk_bytes=4096)

    def test_explicit_route_capabilities_and_default_unchanged(self):
        self.assertIsInstance(self.kv_backend, type(self.generic.kv_kernel_backend))
        capabilities = self.native.capability()
        self.assertTrue(capabilities.supports_mha)
        self.assertFalse(capabilities.supports_gqa)
        self.assertFalse(capabilities.supports_prefill)
        self.assertFalse(self.native.is_reference)
        self.assertEqual(capabilities.qualification_status, "experimental")
        for extra, expected in (([], "generic_cuda"), (["--kv-attention-backend", MHA], MHA)):
            with mock.patch.object(sys, "argv", ["cascade", "--checkpoint", "local", *extra]):
                self.assertEqual(parse_args().kv_attention_backend, expected)
        self.assertEqual(olmoe_native_attention_plan(self.cfg, self.policy, 64), (None, 0))

    def test_pure_preflight_and_budget(self):
        policy, workspace = olmoe_native_attention_plan(self.cfg, self.policy, 64, MHA, PREFILL)
        self.assertEqual(policy.attention_backend, MHA)
        self.assertGreaterEqual(workspace, WORKSPACE_BYTES)
        args = dict(max_batch_tokens=16, max_context_tokens=64, expert_cache_bytes=0,
                    pinned_budget_bytes=1 << 30, gpu_budget_bytes=1 << 30)
        plain = plan_olmoe_streaming(self.cfg, self.policy, **args)[2]
        proper = plan_olmoe_streaming(
            self.cfg, self.policy, **args, attention_workspace_bytes=workspace
        )[2]
        self.assertEqual(proper.gpu_attention_workspace_bytes, workspace)
        self.assertEqual(proper.gpu_total_bytes, plain.gpu_total_bytes + workspace)
        args["gpu_budget_bytes"] = proper.gpu_total_bytes - 1
        with self.assertRaisesRegex(ValueError, "exceed budget"):
            plan_olmoe_streaming(self.cfg, self.policy, **args, attention_workspace_bytes=workspace)

    def test_wrong_profile_context_and_dtype_fail_closed(self):
        from layer_streaming.adapter import WeightFormat
        for config, policy, length, dec, pre, reason in (
            (self.cfg, self.policy, 65, MHA, PREFILL, MHA + ".*max_length"),
            (self.cfg, self.policy, 32, None, PREFILL, "both explicit"),
            (self.cfg, self.policy, 32, MHA, "reference_paged_exact", "both explicit"),
            (tiny_olmoe_config(), self.policy, 32, MHA, PREFILL, "geometry"),
            (self.cfg, replace(self.policy, weight_format=WeightFormat.FP16), 32,
             MHA, PREFILL, "BF16 execution"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(KVUnsupportedError, reason):
                olmoe_native_attention_plan(config, policy, length, dec, pre)

    def test_public_runtime_refuses_cpu_before_store_creation(self):
        with mock.patch("layer_streaming.kv.runtime.GPUKVStore") as allocate:
            with self.assertRaisesRegex(KVUnsupportedError, "before allocation"):
                PagedKVRuntime(
                    layer_count=1, num_query_heads=16, num_kv_heads=16, head_dim=128,
                    page_count=4, page_size=16, dtype=torch.bfloat16, device="cpu",
                    policy=KVPolicy(attention_backend=MHA), prefill_backend=PREFILL,
                )
            allocate.assert_not_called()

    def test_engine_refuses_external_cache_conflict_before_opening_weights(self):
        with mock.patch("layer_streaming.moe.olmoe_engine.open_dense_streaming_resources") as open_weights:
            with self.assertRaisesRegex(KVUnsupportedError, "own single-request"):
                OlmoeStreamingEngine(
                    None, self.cfg, self.policy, "cuda:0", max_batch_tokens=16,
                    max_context_tokens=17, top_k=1, expert_cache_bytes=0,
                    gpu_budget_bytes=1 << 30, pinned_budget_bytes=1 << 30,
                    kv_runtime=SimpleNamespace(), kv_attention_backend=MHA,
                    kv_prefill_backend=PREFILL,
                )
            open_weights.assert_not_called()

    def test_decode_only_gathers_real_mha_heads_and_exact_tail(self):
        original = fixture(17)
        pool_shape = (4, 16, 16, 128)
        k = torch.full(pool_shape, -900, dtype=torch.bfloat16)
        v = k.clone()
        for p, offset, limit in ((3, 0, 16), (1, 16, 1)):
            for h in range(16):
                for t in range(limit):
                    k[p, h, t].fill_(offset + t + h)
                    v[p, h, t].fill_(100 + offset + t + h)
        req = replace(original, query=torch.zeros(1, 16, 128, dtype=torch.bfloat16),
                      num_query_heads=16, num_kv_heads=16, key_pool_view=k, value_pool_view=v)

        def op(query, key, value, **args):
            self.assertEqual(query.shape, (1, 16, 1, 128))
            self.assertEqual(key.shape, value.shape)
            self.assertEqual(key.shape, (1, 16, 17, 128))
            self.assertEqual(key.untyped_storage().nbytes(), key.numel() * key.element_size())
            for h in range(16):
                self.assertEqual(key[0, h, :, 0].tolist(), list(range(h, h + 17)))
                self.assertEqual(value[0, h, :, 0].tolist(), list(range(h + 100, h + 117)))
            self.assertFalse(args["is_causal"])  # The single query sees its entire prefix.
            return (torch.ones_like(query),)

        with mock.patch.object(self.native, "admit_stream"), \
             mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)), \
             mock.patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op",
                        return_value=op), \
             mock.patch.object(torch.nn.functional, "scaled_dot_product_attention",
                               side_effect=AssertionError("no fallback")):
            out = self.native.decode(req)
        self.assertEqual(out.provider_metrics["provider"], MHA)
        self.assertIsNone(out.logsumexp)
        self.assertEqual(out.output.shape, (1, 16, 128))
        self.assertEqual(k[1, 0, 1, 0].item(), -900)
        self.assertEqual(v[1, 0, 1, 0].item(), -900)
