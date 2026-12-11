import unittest

import torch

from layer_streaming.kv.fence import KVOperationFence
from layer_streaming.kv.metrics import KVMetrics
from layer_streaming.kv.ownership import OwnershipManager


class KVMetricsSchemaTest(unittest.TestCase):
    def test_attention_audit_is_unavailable_until_observed(self):
        metrics = KVMetrics()
        self.assertEqual(metrics.attention_execution_summary(), "unavailable")
        metrics.record_attention_execution(
            engine="gather_sdpa_prefill", workload="full_prefill",
            execution_path="paged_dispatcher", status="submitted",
            fallback_reason="configured prefill provider",
        )
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="failed",
            error="RuntimeError",
        )
        summary = metrics.attention_execution_summary()
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["fallback_calls"], 1)
        self.assertEqual(summary["failed_calls"], 1)
        self.assertEqual(summary["last"]["status"], "failed")
        self.assertEqual(summary["executions"][0]["status"], "submitted")
        self.assertNotIn("_attention_executions", metrics.as_dict())
        self.assertEqual(metrics.attention_execution_summary()["executions"][0]
                         ["status"], "submitted")
        self.assertFalse(metrics.confirm_attention_execution("missing"))

    def test_attention_confirmation_is_per_call_and_releases_fence(self):
        class Event:
            done = False

            def query(self):
                return self.done

        metrics = KVMetrics()
        events = [Event(), Event()]
        fences = [KVOperationFence(
            operation_id=str(index), request_id=1, kind="attention_call",
            cuda_event=event,
        ) for index, event in enumerate(events)]
        for fence in fences:
            metrics.record_attention_execution(
                engine="generic_cuda", workload="decode",
                execution_path="paged_dispatcher", status="submitted",
                completion_fence=fence,
            )
        self.assertFalse(metrics.confirm_attention_execution("0"))
        self.assertEqual(len(metrics.pending_attention_fence_ids()), 2)
        events[0].done = True
        self.assertTrue(metrics.confirm_attention_execution("0"))
        self.assertEqual(metrics.pending_attention_fence_ids(), ("1",))
        self.assertIsNone(fences[0].cuda_event)
        statuses = {item["status"]: item["count"] for item in
                    metrics.attention_execution_summary()["executions"]}
        self.assertEqual(statuses, {"submitted": 1, "completed": 1})
        self.assertFalse(metrics.confirm_attention_execution("1"))
        events[1].done = True
        self.assertTrue(metrics.confirm_attention_execution("1"))
        self.assertEqual(metrics.pending_attention_fence_ids(), ())
        self.assertEqual(len(metrics._attention_executions), 1)
        self.assertEqual(metrics.attention_execution_summary()["total_calls"], 2)
        self.assertNotIn("_pending_attention", metrics.as_dict())

    def test_no_fence_stays_submitted_and_failed_fence_is_failed(self):
        metrics = KVMetrics()
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
        )
        fence = KVOperationFence(
            operation_id="failed", request_id=1, kind="attention_call",
            cuda_event=type("Event", (), {"query": lambda self: True})(),
            status="failed",
        )
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        self.assertFalse(metrics.confirm_attention_execution("failed"))
        summary = metrics.attention_execution_summary()
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["failed_calls"], 1)
        self.assertEqual({item["status"] for item in summary["executions"]},
                         {"submitted", "failed"})

    def test_guard_or_last_wave_completion_is_not_call_completion(self):
        class Event:
            done = False

            def query(self):
                return self.done

        for path in ("active_tier_device_selected", "active_tier_streaming"):
            with self.subTest(path=path):
                metrics = KVMetrics()
                guard_or_wave = Event()
                final_output = Event()
                fence = KVOperationFence(
                    operation_id=path, request_id=1,
                    kind="attention_call", cuda_event=final_output,
                )
                metrics.record_attention_execution(
                    engine="generic_cuda", workload="decode",
                    execution_path=path, status="submitted",
                    completion_fence=fence,
                )
                guard_or_wave.done = True
                self.assertFalse(metrics.confirm_attention_execution(path))
                self.assertEqual(metrics.attention_execution_summary()["last"]
                                 ["status"], "submitted")
                final_output.done = True
                self.assertTrue(metrics.confirm_attention_execution(path))
                self.assertEqual(metrics.attention_execution_summary()["last"]
                                 ["status"], "completed")

    def test_history_eviction_does_not_remove_pending_association(self):
        metrics = KVMetrics()
        event = type("Event", (), {"done": False,
                                    "query": lambda self: self.done})()
        pending = KVOperationFence(
            operation_id="old", request_id=1, kind="attention_call",
            cuda_event=event,
        )
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=pending,
        )
        owner = OwnershipManager.__new__(OwnershipManager)
        owner._operation_fences = {}
        for index in range(80):
            old = KVOperationFence(
                operation_id=str(index), request_id=1,
                kind="attention_call", status="completed",
            )
            owner._remember_fence(old)
        self.assertEqual(len(owner._operation_fences), 64)
        self.assertNotIn("old", owner._operation_fences)
        event.done = True
        self.assertTrue(metrics.confirm_attention_execution("old"))
        self.assertEqual(metrics.pending_attention_fence_ids(), ())

    def test_repeated_calls_keep_bounded_aggregate(self):
        class DoneEvent:
            def query(self):
                return True

        metrics = KVMetrics()
        for index in range(128):
            fence = KVOperationFence(
                operation_id=str(index), request_id=1, kind="attention_call",
                cuda_event=DoneEvent(),
            )
            metrics.record_attention_execution(
                engine="generic_cuda", workload="decode",
                execution_path="paged_dispatcher", status="submitted",
                completion_fence=fence,
            )
            self.assertTrue(metrics.confirm_attention_execution(str(index)))
        self.assertEqual(metrics.pending_attention_fence_ids(), ())
        self.assertEqual(len(metrics._attention_executions), 1)
        self.assertEqual(metrics.attention_execution_summary()["total_calls"], 128)

    def test_auto_reaps_ten_thousand_completed_events_and_bounds_history(self):
        class DoneEvent:
            def query(self):
                return True

        metrics = KVMetrics()
        owner = OwnershipManager.__new__(OwnershipManager)
        owner._operation_fences = {}
        owner._attention_fence_layers = {}
        for index in range(10000):
            fence = KVOperationFence(
                operation_id=str(index), request_id=1,
                kind="attention_tiered_call", cuda_event=DoneEvent(),
            )
            metrics.record_attention_execution(
                engine="tiered_streaming_exact_torch", workload="decode",
                execution_path="active_tier_streaming", status="submitted",
                completion_fence=fence,
            )
            owner._remember_fence(fence)
            metrics.reap_completed_attention(limit=32)
            owner.prune_completed_fences()
        self.assertEqual(metrics.pending_attention_fence_ids(), ())
        self.assertEqual(len(owner._operation_fences), 64)
        self.assertIsNone(owner._operation_fences["9999"].cuda_event)
        self.assertEqual(owner.wait_attention_fence("9999").status, "completed")
        summary = metrics.attention_execution_summary()
        self.assertEqual(summary["total_calls"], 10000)
        self.assertEqual(summary["pending_calls"], 0)
        self.assertEqual(summary["executions"][0]["count"], 10000)

    def test_unfinished_events_are_retained_and_reaped_fairly(self):
        class Event:
            done = False

            def query(self):
                return self.done

        metrics = KVMetrics()
        events = []
        for index in range(10000):
            event = Event()
            events.append(event)
            metrics.record_attention_execution(
                engine="generic_cuda", workload="decode",
                execution_path="paged_dispatcher", status="submitted",
                completion_fence=KVOperationFence(
                    operation_id=str(index), request_id=1,
                    kind="attention_call", cuda_event=event,
                ),
            )
            metrics.reap_completed_attention(limit=32)
        self.assertEqual(len(metrics.pending_attention_fence_ids()), 10000)
        self.assertEqual(metrics.attention_execution_summary()["pending_calls"],
                         10000)
        events[5000].done = True
        metrics.reap_completed_attention()
        self.assertEqual(len(metrics.pending_attention_fence_ids()), 9999)
        self.assertEqual(metrics.attention_execution_summary()["total_calls"],
                         10000)

    def test_ownership_prunes_completed_history_without_dropping_unfinished(self):
        owner = OwnershipManager.__new__(OwnershipManager)
        owner._operation_fences = {}
        unfinished = []
        for index in range(80):
            fence = KVOperationFence(
                operation_id=f"pending-{index}", request_id=1,
                kind="attention_tiered_call", cuda_event=object(),
            )
            unfinished.append(fence)
            owner._remember_fence(fence)
        for index in range(80):
            owner._remember_fence(KVOperationFence(
                operation_id=f"done-{index}", request_id=1,
                kind="attention_tiered_call", status="completed",
            ))
        self.assertEqual(len(owner._operation_fences), 80 + 64)
        self.assertTrue(all(owner._operation_fences[fence.operation_id] is fence
                            and fence.cuda_event is not None
                            for fence in unfinished))
        self.assertNotIn("done-0", owner._operation_fences)
        self.assertIn("done-79", owner._operation_fences)

    def test_query_error_keeps_event_and_unresolved_evidence(self):
        class BrokenEvent:
            def query(self):
                raise RuntimeError("injected query failure")

        metrics = KVMetrics()
        event = BrokenEvent()
        fence = KVOperationFence(
            operation_id="broken", request_id=1,
            kind="attention_call", cuda_event=event,
        )
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        self.assertEqual(metrics.reap_completed_attention(), 0)
        self.assertIs(fence.cuda_event, event)
        self.assertIsInstance(fence.query_error, RuntimeError)
        self.assertIsNone(fence.error)
        self.assertEqual(fence.status, "submitted")
        self.assertEqual(metrics.attention_execution_summary()
                         ["unresolved_error_calls"], 1)
        self.assertEqual(metrics.reap_completed_attention(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "real CUDA Event unavailable")
    def test_real_cuda_completion_event(self):
        metrics = KVMetrics()
        event = torch.cuda.Event(enable_timing=False)
        tensor = torch.ones(32, device="cuda")
        tensor.add_(1)
        event.record(torch.cuda.current_stream())
        fence = KVOperationFence(
            operation_id="cuda-call", request_id=1, kind="attention_call",
            cuda_event=event,
        )
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        observed = metrics.confirm_attention_execution("cuda-call")
        if not observed:
            self.assertEqual(metrics.attention_execution_summary()["last"]
                             ["status"], "submitted")
            event.synchronize()
            self.assertTrue(metrics.confirm_attention_execution("cuda-call"))
        self.assertEqual(metrics.pending_attention_fence_ids(), ())

    def test_tier_metrics_are_initialized_without_claiming_sampling(self):
        payload = KVMetrics().as_dict()
        self.assertFalse(payload["tier_metrics_sampled"])
        integer_fields = (
            "gpu_kv_capacity_bytes",
            "gpu_kv_used_bytes",
            "gpu_kv_free_bytes",
            "gpu_kv_peak_used_bytes",
            "gpu_kv_peak_used_pages",
            "gpu_kv_capacity_pages",
            "gpu_kv_used_pages",
            "gpu_kv_free_pages",
            "gpu_kv_high_watermark_bytes",
            "gpu_kv_low_watermark_bytes",
            "gpu_kv_high_watermark_pages",
            "gpu_kv_low_watermark_pages",
            "cpu_kv_capacity_bytes",
            "cpu_kv_used_bytes",
            "cpu_kv_reserved_bytes",
            "cpu_kv_free_bytes",
            "cpu_kv_peak_used_bytes",
            "cpu_kv_capacity_pages",
            "cpu_kv_used_pages",
            "cpu_kv_reserved_pages",
            "cpu_kv_free_pages",
            "cpu_kv_high_watermark_bytes",
            "cpu_kv_low_watermark_bytes",
            "gpu_hits",
            "cpu_hits",
            "prefetch_count",
            "prefetch_bytes",
            "prefetch_timeouts",
            "eviction_count",
            "eviction_bytes",
            "h2d_kv_bytes",
            "d2h_kv_bytes",
            "migration_failures",
            "migration_cancellations",
            "authority_changes",
            "tier_version_mismatches",
            "thrashing_count",
            "thrash_window_operations",
            "selected_metadata_d2h",
            "selected_metadata_d2h_bytes",
            "host_scalar_readbacks",
            "explicit_sync_count",
            "python_attention_wave_count",
            "device_view_fallback_count",
            "gpu_hit_device_attention_calls",
        )
        for name in integer_fields:
            self.assertEqual(payload[name], 0, name)
        self.assertEqual(payload["prefetch_wait_ms"], 0.0)
        self.assertFalse(payload["gpu_kv_above_high_watermark"])
        self.assertFalse(payload["gpu_kv_below_low_watermark"])
        self.assertFalse(payload["cpu_kv_above_high_watermark"])
        self.assertFalse(payload["cpu_kv_below_low_watermark"])

    def test_tier_observation_uses_absolute_cumulative_snapshots(self):
        metrics = KVMetrics()
        gpu = {
            "gpu_kv_capacity_bytes": 4096,
            "gpu_kv_used_bytes": 2048,
            "gpu_kv_free_bytes": 2048,
            "gpu_kv_capacity_pages": 4,
            "gpu_kv_used_pages": 2,
            "gpu_kv_free_pages": 2,
            "gpu_kv_peak_used_pages": 3,
            "gpu_kv_peak_used_bytes": 3072,
        }
        cpu = {
            "capacity_bytes": 8192,
            "used_bytes": 2048,
            "reserved_bytes": 1024,
            "free_bytes": 5120,
            "slot_count": 8,
            "free_slots": 5,
            "layer_page_bytes": 1024,
            "high_watermark_bytes": 7168,
            "low_watermark_bytes": 4096,
        }
        migration = {
            "h2d_kv_bytes": 1024,
            "d2h_kv_bytes": 2048,
            "migration_failures": 1,
            "authority_changes": 3,
        }
        operations = {
            "gpu_hits": 7,
            "cpu_hits": 2,
            "prefetch_count": 2,
            "prefetch_bytes": 1024,
            "prefetch_wait_ms": 1.5,
            "eviction_count": 1,
            "thrashing_count": 1,
            "thrash_window_operations": 8,
        }
        metrics.observe_tier(
            gpu_cache=gpu,
            cpu_store=cpu,
            migration=migration,
            operations=operations,
        )
        # Publishing the same cumulative snapshot twice must not double any
        # counter merely because profile_stats() was called twice.
        metrics.observe_tier(
            gpu_cache=gpu,
            cpu_store=cpu,
            migration=migration,
            operations=operations,
        )
        payload = metrics.as_dict()
        self.assertTrue(payload["tier_metrics_sampled"])
        self.assertEqual(payload["gpu_kv_peak_used_pages"], 3)
        self.assertEqual(payload["cpu_kv_used_pages"], 2)
        self.assertEqual(payload["cpu_kv_reserved_pages"], 1)
        self.assertEqual(payload["cpu_kv_free_pages"], 5)
        self.assertEqual(payload["prefetch_count"], 2)
        self.assertEqual(payload["h2d_kv_bytes"], 1024)
        self.assertEqual(payload["authority_changes"], 3)
        self.assertEqual(payload["thrashing_count"], 1)
        self.assertEqual(payload["thrash_window_operations"], 8)

    def test_empty_tier_observation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            KVMetrics().observe_tier()

    def test_decode_execution_audit_metrics_are_explicit_host_deltas(self):
        metrics = KVMetrics()
        metrics.observe_decode_execution(
            selected_metadata_d2h=1,
            selected_metadata_d2h_bytes=128,
            host_scalar_readbacks=2,
            explicit_sync_count=3,
            python_attention_wave_count=16,
            device_view_fallback_count=1,
            gpu_hit_device_attention_calls=4,
        ).observe_decode_execution(
            selected_metadata_d2h_bytes=64,
            gpu_hit_device_attention_calls=1,
        )
        payload = metrics.as_dict()
        self.assertEqual(payload["selected_metadata_d2h"], 1)
        self.assertEqual(payload["selected_metadata_d2h_bytes"], 192)
        self.assertEqual(payload["host_scalar_readbacks"], 2)
        self.assertEqual(payload["explicit_sync_count"], 3)
        self.assertEqual(payload["python_attention_wave_count"], 16)
        self.assertEqual(payload["device_view_fallback_count"], 1)
        self.assertEqual(payload["gpu_hit_device_attention_calls"], 5)
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            metrics.observe_decode_execution(explicit_sync_count=-1)


if __name__ == "__main__":
    unittest.main()
