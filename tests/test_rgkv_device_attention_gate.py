import inspect
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import PagedAttentionOutput
from layer_streaming.attention.paged import PagedWorkload, classify_paged_workload
from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.kv.page_view import DeviceSelectedPageView
from layer_streaming.kv_policy import KVPolicy


def _cpu_factory(shape, **kwargs):
    return torch.empty(shape, dtype=kwargs["dtype"], device="cpu")


class RGKVDeviceAttentionGateTest(unittest.TestCase):
    def make_runtime(self, *, tiered=False):
        page_size = 16
        logical_page_bytes = 2 * 1 * 1 * page_size * 4 * 2
        return PagedKVRuntime(
            layer_count=1,
            num_query_heads=2,
            num_kv_heads=1,
            head_dim=4,
            page_count=8,
            page_size=page_size,
            dtype=torch.float16,
            device="cpu",
            policy=KVPolicy(
                accuracy="sparse",
                storage="gpu_cpu",
                dtype="fp16",
                selection="rgkv",
                rgkv_scorer="torch_tensorized",
                rgkv_tiered_decode=tiered,
                page_budget=2,
                recent_window=16,
                attention_backend="reference_paged_exact",
                page_size=page_size,
                gpu_hot_budget_bytes=4 * logical_page_bytes,
                cpu_budget_bytes=8 * logical_page_bytes,
                gpu_high_watermark_bytes=4 * logical_page_bytes,
                gpu_low_watermark_bytes=3 * logical_page_bytes,
            ),
            allow_reference=True,
            tier_tensor_factory=_cpu_factory,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_device_workload_gate_precedes_guard_and_preserves_zero_readback(self):
        runtime = self.make_runtime()
        state = runtime.create_request(16)
        key = torch.randn(1, 1, 4, dtype=torch.float16)
        runtime.append((state,), 0, key, key, (1,))
        query = torch.randn(1, 2, 4, dtype=torch.float16, device="cuda")
        cuda_length = torch.tensor(1, device="cuda")
        with self.assertRaisesRegex(TypeError, "Host values"):
            runtime.prepare_batch((state,), (cuda_length,), 0)
        with self.assertRaisesRegex(TypeError, "Host values"):
            runtime.attend((state,), 0, query, (cuda_length,), phase="decode")
        with patch.object(runtime.active_tier, "begin_hot_cache_execution",
                          side_effect=AssertionError("guard reached")), \
             patch.object(runtime.selection, "select",
                          side_effect=AssertionError("selection reached")):
            for phase in ("decode", PagedWorkload.DECODE):
                with self.assertRaisesRegex(ValueError, "decode"):
                    runtime.attend((state,), 0, query, (1,), phase=phase)
        self.assertEqual(runtime.profile_stats()["actual_attention_execution_summary"], "unavailable")

        runtime.append((state,), 0, key, key, (1,))
        with patch.object(runtime.active_tier, "begin_hot_cache_execution",
                          side_effect=AssertionError("guard reached")), \
             patch.object(runtime.selection, "select",
                          side_effect=AssertionError("selection reached")):
            with self.assertRaisesRegex(ValueError, "decode"):
                runtime.attend((state,), 0, query.repeat(2, 1, 1),
                               (2,), phase="decode")
        cpu_query = query.cpu()
        batch = runtime.prepare_batch((state,), (1,), 0)
        selected = runtime.selection.select((state,), 0, cpu_query, batch)
        self.assertEqual(type(selected).__name__, "DeviceSelectedPageView")

        def execute_device(request, *, phase):
            self.assertEqual(phase, PagedWorkload.DECODE)
            runtime.dispatcher._engine_invoked = True
            runtime.dispatcher.last_decision = dict(
                attention_backend="test_cuda_device", workload="decode", selected_view="device")
            return PagedAttentionOutput(request.query.clone(), None,
                                        {"provider": "test_cuda_device", "workspace_bytes": 0})

        original_tolist = torch.Tensor.tolist

        def no_cuda_tolist(tensor):
            if tensor.device.type == "cuda":
                raise AssertionError("CUDA Tensor.tolist reached")
            return original_tolist(tensor)

        with patch.object(runtime.selection, "select", return_value=selected), \
             patch.object(runtime.dispatcher, "execute_device", side_effect=execute_device), \
             patch.object(torch.Tensor, "tolist", no_cuda_tolist):
            result = runtime.attend((state,), 0, query, (1,), phase="decode")
        self.assertEqual(result.provider_metrics["selected_view"], "device")
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["total_calls"], 1)
        self.assertEqual(summary["last"], {
            "engine": "test_cuda_device", "workload": "decode",
            "execution_path": "active_tier_device_selected", "status": "submitted",
            "fallback_reason": None, "residency_path": None, "error": None,
        })
        self.assertEqual(runtime.profile_stats()["provider_routing_summary"]["total_calls"], 0)
        runtime.close()

    def test_explicit_tiered_decode_bridges_once_and_releases_guard(self):
        runtime = self.make_runtime(tiered=True)
        state = runtime.create_request(64)
        try:
            for start in (0, 16, 32, 48):
                key = torch.randn(16, 1, 4, dtype=torch.float16)
                runtime.append((state,), 0, key, key, (16,))
            query = torch.randn(1, 2, 4, dtype=torch.float16)
            batch = runtime.prepare_batch((state,), (1,), 0)
            selected = runtime.selection.select((state,), 0, query, batch)
            self.assertIsInstance(selected, DeviceSelectedPageView)
            expected = tuple(zip(selected.logical_block_ids.tolist(),
                                 selected.page_valid_tokens.tolist()))
            self.assertEqual(len(expected), 2)
            selected_key = runtime._tier_registered_key(
                state.block_table.handles[expected[0][0]]
            )
            # Commits may already have evicted the selected page at the high
            # watermark. Arrange a known resident->cold transition explicitly.
            runtime.active_tier.prefetch(selected_key).wait(timeout_seconds=10.0)
            self.assertTrue(runtime.active_tier._gpu_resident(selected_key, 0))
            runtime.active_tier.evict(selected_key).wait(timeout_seconds=10.0)
            h2d_before = runtime.profile_stats()["h2d_kv_bytes"]
            resolve = DeviceSelectedPageView.resolve_entries
            execute = runtime._tier_streaming_attention.execute
            bridges = []

            def resolve_once(view, *args):
                bridges.append(1)
                return resolve(view, *args)

            def execute_without_guard(request, page_loader, page_metadata=None):
                self.assertEqual(runtime.store.active_execution_guards, 0)
                self.assertEqual(tuple(page_metadata), expected)
                return execute(request, page_loader, page_metadata=page_metadata)

            with patch.object(DeviceSelectedPageView, "resolve_entries", resolve_once), \
                 patch.object(runtime._tier_streaming_attention, "execute",
                              execute_without_guard), \
                 patch.object(runtime.dispatcher, "execute_device",
                              side_effect=AssertionError("device execution reached")):
                result = runtime.attend((state,), 0, query, (1,), phase="decode")
            self.assertEqual(bridges, [1])
            self.assertEqual(result.provider_metrics["provider"],
                             "tiered_streaming_exact_torch")
            profile = runtime.profile_stats()
            self.assertGreater(profile["h2d_kv_bytes"], h2d_before)
            self.assertEqual(profile["active_hot_cache_execution_guards"], 0)
            self.assertEqual(profile["total_pin_count"], 0)
            self.assertEqual(profile["pending_tier_operations"], 0)
            actual = profile["actual_attention_execution_summary"]["last"]
            self.assertEqual(actual["engine"], "tiered_streaming_exact_torch")
            self.assertEqual(actual["workload"], "decode")
            self.assertEqual(actual["execution_path"], "active_tier_streaming")
            self.assertEqual(actual["status"], "completed")
            self.assertEqual(profile["paged_attention_provider"],
                             "reference_paged_exact")
        finally:
            runtime.close()

    def test_tiered_bridge_rejects_stale_snapshot_and_closes_guard(self):
        runtime = self.make_runtime(tiered=True)
        state = runtime.create_request(64)
        try:
            key = torch.randn(16, 1, 4, dtype=torch.float16)
            runtime.append((state,), 0, key, key, (16,))
            query = torch.randn(1, 2, 4, dtype=torch.float16)
            select = runtime.selection.select
            for field, message in (("expected_generations", "generation"),
                                   ("expected_epochs", "epoch"),
                                   ("page_valid_tokens", "valid-token")):
                def stale(*args):
                    selected = select(*args)
                    return replace(selected, **{
                        field: getattr(selected, field) + 1,
                    })

                with patch.object(runtime.selection, "select", side_effect=stale):
                    with self.assertRaisesRegex(RuntimeError, message):
                        runtime.attend((state,), 0, query, (1,), phase="decode")
                self.assertEqual(runtime.profile_stats()["active_hot_cache_execution_guards"], 0)
                self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)
                self.assertEqual(runtime.profile_stats()["pending_tier_operations"], 0)
        finally:
            runtime.close()

    def test_tiered_attention_exception_releases_compute_pin(self):
        runtime = self.make_runtime(tiered=True)
        state = runtime.create_request(64)
        try:
            key = torch.randn(16, 1, 4, dtype=torch.float16)
            runtime.append((state,), 0, key, key, (16,))

            def fail_during_wave(request, page_loader, page_metadata=None):
                self.assertEqual(runtime.store.active_execution_guards, 0)
                with page_loader(0):
                    raise RuntimeError("injected Tiered failure")

            with patch.object(runtime._tier_streaming_attention, "execute",
                              side_effect=fail_during_wave):
                with self.assertRaisesRegex(RuntimeError, "injected Tiered failure"):
                    runtime.attend((state,), 0,
                                   torch.randn(1, 2, 4, dtype=torch.float16),
                                   (1,), phase="decode")
            profile = runtime.profile_stats()
            self.assertEqual(profile["active_hot_cache_execution_guards"], 0)
            self.assertEqual(profile["total_pin_count"], 0)
            self.assertEqual(profile["pending_tier_operations"], 0)
        finally:
            runtime.close()

    def test_1000_device_hit_launches_have_zero_bridge_metrics(self):
        runtime = self.make_runtime()
        state = runtime.create_request(32)
        key = torch.randn(32, 1, 4, dtype=torch.float16)
        runtime.append((state,), 0, key, key, (32,))
        query = torch.randn(1, 2, 4, dtype=torch.float16)
        batch = runtime.prepare_batch((state,), (1,), 0)
        selected = runtime.selection.select((state,), 0, query, batch)
        request_type = __import__(
            "layer_streaming.attention.paged",
            fromlist=["DevicePagedAttentionInput"],
        ).DevicePagedAttentionInput
        key_pool, value_pool = runtime.store.layer_view(0)
        request = request_type(
            query=query,
            key_pool_view=key_pool,
            value_pool_view=value_pool,
            batch_view=batch,
            page_size=runtime.page_size,
            num_query_heads=runtime.num_query_heads,
            num_kv_heads=runtime.num_kv_heads,
            head_dim=runtime.head_dim,
            softmax_scale=runtime.softmax_scale,
            causal=True,
            kv_dtype="fp16",
            output_dtype="fp16",
            selected_pages=selected,
        )

        def execute_device(current, *, phase):
            self.assertEqual(phase, "decode")
            return PagedAttentionOutput(
                output=current.query.clone(),
                logsumexp=None,
                provider_metrics={"workspace_bytes": 0},
            )

        runtime.dispatcher.execute_device = execute_device
        for _ in range(1000):
            guard = runtime.active_tier.begin_hot_cache_execution(
                request_id=state.request_id
            )
            result = runtime.execution._attend_active_tier_device_hit(
                state, 0, request, guard,
                classify_paged_workload(request, phase=PagedWorkload.DECODE),
            )
            self.assertEqual(result.provider_metrics["selected_metadata_d2h"], 0)
        runtime.active_tier.quiesce(request_id=state.request_id)
        profile = runtime.profile_stats()
        self.assertEqual(profile["gpu_hit_device_attention_calls"], 1000)
        self.assertEqual(profile["selected_metadata_d2h"], 0)
        self.assertEqual(profile["host_scalar_readbacks"], 0)
        self.assertEqual(profile["explicit_sync_count"], 0)
        self.assertEqual(profile["python_attention_wave_count"], 0)
        self.assertEqual(profile["device_view_fallback_count"], 0)
        self.assertEqual(profile["active_hot_cache_execution_guards"], 0)
        self.assertEqual(profile["total_ref_count"], profile["logical_owner_count"])
        runtime.close()

    def test_device_execution_integration_has_no_selected_host_bridge(self):
        source = inspect.getsource(
            __import__(
                "layer_streaming.kv.execution", fromlist=["KVExecutionCoordinator"]
            ).KVExecutionCoordinator._attend_active_tier_device_hit
        )
        for forbidden in (
            "resolve_entries(",
            "resolve_handles(",
            ".cpu(",
            ".numpy(",
            ".tolist(",
            ".item(",
            "synchronize(",
        ):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
