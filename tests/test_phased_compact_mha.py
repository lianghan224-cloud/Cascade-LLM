"""CPU admission, real page leases and BF16 row transport; not an SM86 test."""
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import OlmoeConfig

from layer_streaming.attention.paged import default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import NativeFlashSDPAMHADecodeBackend, PREFILL
from layer_streaming.attention.paged.native_flash_sdpa_b2 import NativeFlashSDPAMHASerialRowsBackend
from layer_streaming.batch_service_plan import resolve_phased_batch_service
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.kernel_backend import TorchPagedKVKernelBackend
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.moe.adapters import OlmoeModelAdapter
from layer_streaming.moe.olmoe_engine import _borrow_phased_manager, phased_olmoe_workspace
from layer_streaming.providers.base import PagedProviderBundle

NATIVE = NativeFlashSDPAMHASerialRowsBackend.name


def cpu_manager(layers=1, page_count=8):
    registry = default_paged_registry(load_cuda=False)
    backend = NativeFlashSDPAMHASerialRowsBackend()
    registry.register(PagedProviderBundle(name=NATIVE, attention_backend=backend, kv_kernel_backend=TorchPagedKVKernelBackend()))
    with patch("layer_streaming.kv.runtime.validate_runtime_provider", return_value=backend):
        return PagedKVRuntime(layers, 16, 16, 128, page_count, device="cpu", dtype=torch.bfloat16,
                              provider_registry=registry, policy=KVPolicy(attention_backend=NATIVE), prefill_backend=PREFILL)


class ProfileAndLease(unittest.TestCase):
    def test_registered_qualified_numeric_route_no_b4_no_fallback(self):
        reg = default_paged_registry()
        service = resolve_phased_batch_service(reg, decode=NATIVE, prefill=PREFILL)
        self.assertEqual((service.capability.decode_widths, service.capability.full_prefill_tokens,
                          service.capability.reservation_tokens, service.min_pages), ((1, 2), 64, 64, 8))
        self.assertGreaterEqual(phased_olmoe_workspace(service), service.decode_workspace_bytes)
        self.assertEqual(KVPolicy().attention_backend, "generic_cuda")
        self.assertFalse(NativeFlashSDPAMHADecodeBackend().capability().supports_ragged_batch)
        cfg = OlmoeConfig(intermediate_size=1024, torch_dtype="bfloat16")
        model = service.qualify_model(cfg, device="cuda:0", expected_adapter_type=OlmoeModelAdapter)
        self.assertEqual(model._facts.geometry, (16, 16, 128))
        for change in ({"num_experts_per_tok": 4}, {"num_key_value_heads": 4},
                       {"sliding_window": 32}, {"attention_bias": True}, {"hidden_act": "relu"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                service.qualify_model(OlmoeConfig(intermediate_size=1024, torch_dtype="bfloat16", **change),
                                      device="cuda:0")
        with self.assertRaises(ValueError):
            resolve_phased_batch_service(reg, decode=NATIVE, prefill="reference_paged_exact")

    def test_new_profile_cannot_use_legacy_unbound_single_rank_bypass(self):
        from layer_streaming import ExecutionPolicy, Llama31DecodeExecutor
        from layer_streaming.batch_scheduler import ContinuousBatchScheduler
        from layer_streaming.moe.olmoe_engine import OlmoeStreamingEngine

        with cpu_manager() as mgr:
            legacy = object.__new__(Llama31DecodeExecutor)
            legacy.requestwise_linear = True
            with self.assertRaisesRegex(ValueError, "requestwise numerics"):
                ContinuousBatchScheduler(mgr, legacy, SimpleNamespace(max_work_item_tokens=64),
                                         max_active=2, max_batch_size=2, prefill_chunk_tokens=64)
            config = OlmoeConfig(intermediate_size=1024,torch_dtype="bfloat16")
            with patch("layer_streaming.moe.olmoe_engine.open_dense_streaming_resources") as loader:
                with self.assertRaisesRegex(KVUnsupportedError, "registered phased service is required"):
                    OlmoeStreamingEngine(None,config,ExecutionPolicy(),"cuda:0",max_batch_tokens=64,
                                         max_context_tokens=64,top_k=10,expert_cache_bytes=0,gpu_budget_bytes=1<<30,
                                         pinned_budget_bytes=1<<30,kv_runtime=mgr)
                loader.assert_not_called()

    def test_cpu_rejected_without_loading_or_allocating_weights(self):
        with patch("layer_streaming.kv.runtime.GPUKVStore") as allocate:
            with self.assertRaises(KVUnsupportedError):
                PagedKVRuntime(1, 16, 16, 128, 8, device="cpu", dtype=torch.bfloat16,
                               policy=KVPolicy(attention_backend=NATIVE), prefill_backend=PREFILL)
            allocate.assert_not_called()

    def test_double_borrow_active_requests_stale_handle_and_reuse(self):
        with cpu_manager() as mgr:
            for _ in range(2):
                owner = object()
                with _borrow_phased_manager(mgr, owner):
                    self.assertIs(mgr._phased_engine_owner, owner)
                    with self.assertRaisesRegex(KVUnsupportedError, "already borrowed"):
                        with _borrow_phased_manager(mgr, object()):
                            self.fail("double ownership")
                self.assertIsNone(mgr._phased_engine_owner)
            old = mgr.create_request(4, request_id=31)
            with self.assertRaisesRegex(KVUnsupportedError, "live requests"):
                with _borrow_phased_manager(mgr, object()):
                    self.fail()
            mgr.release(old)
            new = mgr.create_request(4, request_id=31)
            with self.assertRaisesRegex(KVLifecycleError, "another runtime"):
                mgr.request_table.owned_batch((old,))
            self.assertEqual(mgr.request_table.owned_batch((new,)), (new,))
            mgr.release(new)
            self.assertEqual(mgr.page_pool.allocated_pages, 0)

    def test_failed_quiesce_or_body_never_returns_the_lease(self):
        for fail_at in ("fence", "body"):
            with self.subTest(fail_at=fail_at), cpu_manager() as manager:
                marker = object()
                with (self.assertRaisesRegex(RuntimeError, "injected " + fail_at),
                      patch.object(manager, "quiesce", side_effect=RuntimeError("injected fence")),
                      _borrow_phased_manager(manager, marker)):
                    if fail_at == "body":
                        raise RuntimeError("injected body")
                self.assertIs(manager._phased_engine_owner, marker)

    def test_unreleased_request_quarantines_owner(self):
        with cpu_manager() as mgr:
            token = object()
            with self.assertRaisesRegex(KVUnsupportedError, "still owns"):
                with _borrow_phased_manager(mgr, token):
                    request = mgr.create_request(4)
            self.assertIs(mgr._phased_engine_owner, token)
            mgr.release(request)
            with self.assertRaisesRegex(KVUnsupportedError, "already borrowed"):
                with _borrow_phased_manager(mgr, object()):
                    self.fail()

    def test_real_page_transactions_wrong_second_handle_then_unequal_compact_rows(self):
        with cpu_manager() as mgr, ExitStack() as stack:
            stack.enter_context(patch("layer_streaming.attention.paged.dispatcher.detected_architecture", return_value="sm86"))
            stack.enter_context(patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)))
            stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa.NativeFlashSDPADecodeBackend.admit_stream"))
            op = stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa.native_flash_op")).return_value
            false_route = stack.enter_context(patch("layer_streaming.attention.paged.native_flash_sdpa_b2.native_varlen_flash_op",
                                                   side_effect=AssertionError("varlen substituted for native row")))
            requests = [mgr.create_request(48, request_id=x) for x in (41, 42)]
            for row, (r, n) in enumerate(zip(requests, (16, 9))):
                key = torch.arange(n).view(-1, 1, 1).expand(n, 16, 128).bfloat16() + row * 32
                mgr.append((r,), 0, key, -key, (n,))
            key = torch.tensor([16, 41], dtype=torch.bfloat16).view(-1,1,1).expand(2,16,128).contiguous()
            mgr.append(requests, 0, key, -key, (1,1))
            handles = requests[1].block_table.handles
            stolen = copy(handles[0])
            stolen.generation += 1
            original = handles[0]
            handles[0] = stolen
            try:
                with self.assertRaisesRegex(KVLifecycleError, "stale PageHandle"):
                    mgr.attend(requests, 0, key, (1,1), phase="decode")
                op.assert_not_called()
            finally:
                handles[0] = original
            def native(q, k, v, **kwargs):
                row = op.call_count - 1
                n = (17,10)[row]
                self.assertEqual((q.shape, k.shape, v.shape), ((1,16,1,128), (1,16,n,128), (1,16,n,128)))
                self.assertEqual(k[0,0,:,0].tolist(), list(range(32*row,32*row+n)))
                self.assertTrue(torch.equal(v, -k))
                self.assertFalse(kwargs["is_causal"])
                return (v[:,:,-1:].contiguous(),)
            op.side_effect = native
            out = mgr.attend(requests, 0, key, (1,1), phase="decode")
            self.assertEqual(out.output[:,0,0].tolist(), [-16,-41])
            self.assertEqual(out.provider_metrics["actual_attention_provider"], NativeFlashSDPAMHADecodeBackend.name)
            self.assertEqual(out.provider_metrics["attention_operator_calls"], 2)
            self.assertFalse(out.provider_metrics["fused_attention"])
            false_route.assert_not_called()
            for r in requests:
                mgr.release(r)
            self.assertEqual(mgr.page_pool.allocated_pages, 0)
