import unittest
from unittest.mock import patch
from unittest import mock
import threading

import torch

from layer_streaming.kv.runtime import PagedKVRuntime
from layer_streaming.attention.paged import PagedWorkload
from layer_streaming.kv.fence import KVOperationFence
from layer_streaming.kv.errors import KVCapacityError, KVLifecycleError
from layer_streaming.kv_policy import KVPolicy


def _cpu_factory(shape, **kwargs):
    return torch.empty(shape, dtype=kwargs["dtype"], device="cpu")


class ActiveTierRuntimeTest(unittest.TestCase):
    def test_close_recovers_completed_wave_before_request_pages(self):
        for resource_name, post_release in (
            ("page_pool", False), ("page_pool", True),
            ("store", False), ("store", True),
        ):
            with self.subTest(resource=resource_name, post_release=post_release):
                runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
                state = runtime.create_request(6)
                for layer in range(self.layers):
                    key, value = self.payload(layer, 0, 6)
                    runtime.append((state,), layer, key, value, (6,))
                page_key = runtime._tier_registered_key(state.block_table.handles[0])
                wave = runtime.active_tier.acquire_wave(
                    (page_key,), request_id=state.request_id, layer=0,
                )
                resource = getattr(runtime, resource_name)
                original = resource.release_compute_token
                attempts = []

                def fail_once(token):
                    attempts.append(token)
                    if post_release:
                        original(token)
                    raise RuntimeError("injected token release")

                with mock.patch.object(resource, "release_compute_token",
                                       side_effect=fail_once):
                    fence = wave.submit_close()
                    with self.assertRaisesRegex(RuntimeError, "injected token release"):
                        fence.io_future.result(timeout=2)
                self.assertTrue(fence.event_completed)
                self.assertEqual(len(runtime.active_tier._waves), 1)
                self.assertEqual(len(runtime.active_tier._operations), 1)
                self.assertEqual(len(attempts), 1)
                self.assertEqual(runtime.page_pool.allocated_pages, 1)
                runtime.close()
                runtime.close()
                stats = runtime.profile_stats()
                self.assertTrue(runtime._closed)
                self.assertEqual(stats["kv_pool_allocated_pages"], 0)
                self.assertEqual(stats["total_pin_count"], 0)
                self.assertEqual(len(runtime.active_tier._waves), 0)
                self.assertEqual(len(runtime.active_tier._operations), 0)

    def test_close_retry_preserves_wave_when_recovery_fails(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        page_key = runtime._tier_registered_key(state.block_table.handles[0])
        wave = runtime.active_tier.acquire_wave(
            (page_key,), request_id=state.request_id, layer=0,
        )
        original = runtime.page_pool.release_compute_token
        with mock.patch.object(runtime.page_pool, "release_compute_token",
                               side_effect=RuntimeError("worker release failure")):
            fence = wave.submit_close()
            with self.assertRaisesRegex(RuntimeError, "worker release failure"):
                fence.io_future.result(timeout=2)
        with mock.patch.object(runtime.active_tier, "_recover_attention_release",
                               side_effect=RuntimeError("recovery failure")):
            with self.assertRaisesRegex(RuntimeError, "recovery failure"):
                runtime.close()
        self.assertFalse(runtime._closed)
        self.assertEqual(runtime.page_pool.allocated_pages, 1)
        self.assertEqual(runtime.page_pool.compute_token_state(
            wave.pin_records[0].pool_token), "acquired")
        self.assertEqual(len(runtime.active_tier._operations), 1)
        runtime.close()
        self.assertTrue(runtime._closed)
        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)

    def test_close_recovers_one_wave_without_releasing_shared_wave_token(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        page_key = runtime._tier_registered_key(state.block_table.handles[0])
        first = runtime.active_tier.acquire_wave(
            (page_key,), request_id=state.request_id, layer=0,
        )
        second = runtime.active_tier.acquire_wave(
            (page_key,), request_id=state.request_id, layer=0,
        )
        with mock.patch.object(runtime.page_pool, "release_compute_token",
                               side_effect=RuntimeError("first wave failure")):
            fence = first.submit_close()
            with self.assertRaisesRegex(RuntimeError, "first wave failure"):
                fence.io_future.result(timeout=2)
        second.close()
        self.assertEqual(runtime.page_pool.compute_token_state(
            first.pin_records[0].pool_token), "acquired")
        self.assertEqual(runtime.page_pool.compute_token_state(
            second.pin_records[0].pool_token), "released")
        runtime.close()
        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)

    def test_close_keeps_tokens_until_wave_event_completes(self):
        for query_error in (False, True):
            with self.subTest(query_error=query_error):
                runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
                state = runtime.create_request(6)
                for layer in range(self.layers):
                    key, value = self.payload(layer, 0, 6)
                    runtime.append((state,), layer, key, value, (6,))
                entered = threading.Event()
                allow_complete = threading.Event()

                class ControlledEvent:
                    raised = False

                    def query(self):
                        if query_error and not self.raised:
                            self.raised = True
                            raise RuntimeError("injected event query failure")
                        return allow_complete.is_set()

                    def synchronize(self):
                        entered.set()
                        if not allow_complete.wait(10):
                            raise RuntimeError("event did not complete")

                runtime.active_tier._compute_event_factory = ControlledEvent
                page_key = runtime._tier_registered_key(state.block_table.handles[0])
                wave = runtime.active_tier.acquire_wave(
                    (page_key,), request_id=state.request_id, layer=0,
                )
                fence = wave.submit_close()
                self.assertTrue(entered.wait(2))
                with self.assertRaises((RuntimeError, KVLifecycleError)):
                    runtime.close()
                self.assertFalse(runtime._closed)
                self.assertEqual(runtime.page_pool.allocated_pages, 1)
                self.assertEqual(runtime.page_pool.compute_token_state(
                    wave.pin_records[0].pool_token), "acquired")
                self.assertEqual(runtime.store.compute_token_state(
                    wave.pin_records[0].hot_token), "acquired")
                allow_complete.set()
                fence.io_future.result(timeout=2)
                runtime.close()
                self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)
                self.assertEqual(runtime.page_pool.allocated_pages, 0)

    def test_device_decode_residency_route_matrix(self):
        runtime = self.make_runtime(True, logical_pages=2, hot_pages=2,
                                    dtype=torch.bfloat16)
        state = runtime.create_request(32)
        try:
            for layer in range(self.layers):
                key, value = self.payload(layer, 0, 16, torch.bfloat16)
                runtime.append((state,), layer, key, value, (16,))
            self.assertTrue(runtime.execution._device_decode_all_resident(state, 0))

            for layer in range(self.layers):
                key, value = self.payload(layer, 16, 16, torch.bfloat16)
                runtime.append((state,), layer, key, value, (16,))
            keys = tuple(runtime._tier_registered_key(handle)
                         for handle in state.block_table.handles)
            self.assertEqual(runtime.store.used_pages, 1)
            self.assertFalse(runtime.execution._device_decode_all_resident(state, 0))

            hot = next(key for key in keys if runtime.active_tier._gpu_resident(key))
            runtime.active_tier.evict(hot).wait(timeout_seconds=2)
            self.assertEqual(runtime.store.used_pages, 0)
            self.assertFalse(runtime.execution._device_decode_all_resident(state, 0))

            for key in keys:
                runtime.active_tier.prefetch(key, request_id="route-test").wait(
                    timeout_seconds=2)
            self.assertEqual(runtime.store.used_pages, 2)
            self.assertTrue(runtime.execution._device_decode_all_resident(state, 0))
        finally:
            runtime.close()
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)

    def test_runtime_close_retries_group_and_guard_failures(self):
        for kind in ("group", "guard"):
            with self.subTest(kind=kind):
                runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
                tier = runtime.active_tier
                if kind == "group":
                    group = tier.prefetch_group("close")
                    tier._groups["close"] = group
                    target = group.cleanup
                else:
                    guard = tier.begin_hot_cache_execution("close")
                    target = runtime.store.end_execution_guard
                calls = []

                def fail_once(*args, **kwargs):
                    calls.append(1)
                    if len(calls) == 1:
                        raise RuntimeError("late close failure")
                    return target(*args, **kwargs)

                patched = (mock.patch.object(group, "cleanup", side_effect=fail_once)
                           if kind == "group" else
                           mock.patch.object(runtime.store, "end_execution_guard",
                                             side_effect=fail_once))
                with patched:
                    with self.assertRaisesRegex(RuntimeError, "late close failure"):
                        runtime.close()
                    self.assertFalse(runtime._closed)
                    self.assertFalse(tier._closed)
                    self.assertFalse(runtime.store._closed)
                    self.assertTrue(runtime.ownership.attention_pins)
                    runtime.close()
                    runtime.close()
                self.assertTrue(runtime._closed)
                self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)

    def test_runtime_close_retries_post_release_cpu_slot_failure(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        handle = runtime.page_pool.allocate(owner_hint="external")
        runtime.page_pool.activate(handle, 1)
        runtime.page_pool.mark_data_updated(handle, version=1)
        runtime.page_pool.seal(handle, 1)
        tier = runtime.active_tier
        key = tier.register_page("external", handle, valid_tokens=1, data_epoch=1)
        slot = runtime.store.reserve_gpu(key)
        for layer in range(self.layers):
            key_tensor, value_tensor = runtime.store.layer_write_target(key, layer, slot)
            key_tensor.fill_(1)
            value_tensor.fill_(2)
        runtime.store.commit_gpu(key, slot)
        tier.evict(key).wait(timeout_seconds=2.0)
        original = runtime.cpu_store.release
        calls = []

        def release_then_raise(slot, **kwargs):
            calls.append(slot)
            original(slot, **kwargs)
            if len(calls) == 1:
                raise RuntimeError("post-release CPU failure")

        with mock.patch.object(runtime.cpu_store, "release", side_effect=release_then_raise):
            with self.assertRaisesRegex(RuntimeError, "post-release CPU failure"):
                runtime.close()
            self.assertFalse(runtime._closed)
            self.assertEqual(runtime.cpu_store.slot_release_state(calls[0]), "released")
            runtime.close()
        self.assertTrue(runtime._closed)
        self.assertEqual(len(calls), 2)
        self.assertEqual(runtime.cpu_store.used_bytes, 0)
        runtime.page_pool.release(handle)

    def test_runtime_close_preserves_multiple_cleanup_errors(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        tier = runtime.active_tier
        group = tier.prefetch_group("multi")
        tier._groups["multi"] = group
        guard = tier.begin_hot_cache_execution("multi")
        with mock.patch.object(group, "cleanup",
                               side_effect=RuntimeError("group failure")):
            with mock.patch.object(guard, "abort",
                                   side_effect=RuntimeError("guard failure")):
                with self.assertRaisesRegex(RuntimeError, "group failure") as caught:
                    runtime.close()
        self.assertEqual(
            [str(error) for error in caught.exception.kv_cleanup_errors],
            ["guard failure"],
        )
        self.assertFalse(runtime._closed)
        self.assertFalse(tier._closed)
        self.assertFalse(runtime.store._closed)
        self.assertEqual(runtime.store.active_execution_guards, 1)
        runtime.close()
        self.assertTrue(runtime._closed)
        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)

    layers = 2
    query_heads = 2
    kv_heads = 1
    head_dim = 4
    page_size = 16
    logical_pages = 16
    hot_pages = 4

    @property
    def logical_page_bytes(self):
        return (
            2
            * self.layers
            * self.kv_heads
            * self.page_size
            * self.head_dim
            * torch.empty((), dtype=torch.float16).element_size()
        )

    def make_runtime(self, tiered, *, logical_pages=None, hot_pages=None,
                     dtype=torch.float16, experimental_dense=False):
        logical_pages = self.logical_pages if logical_pages is None else logical_pages
        hot_pages = self.hot_pages if hot_pages is None else hot_pages
        page_bytes = self.logical_page_bytes
        policy = KVPolicy(
            experimental_dense_decode=experimental_dense,
            storage="gpu_cpu" if tiered else "gpu",
            dtype="bf16" if dtype == torch.bfloat16 else "fp16",
            selection="none",
            reuse="request_only",
            attention_backend="reference_paged_exact",
            page_size=self.page_size,
            gpu_hot_budget_bytes=(
                hot_pages * page_bytes if tiered else 0
            ),
            cpu_budget_bytes=(
                logical_pages * page_bytes if tiered else 0
            ),
            gpu_high_watermark_bytes=(
                hot_pages * page_bytes if tiered else 0
            ),
            gpu_low_watermark_bytes=(
                (hot_pages - 1) * page_bytes
                if tiered
                else 0
            ),
        )
        return PagedKVRuntime(
            layer_count=self.layers,
            num_query_heads=self.query_heads,
            num_kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            page_count=logical_pages,
            page_size=self.page_size,
            dtype=dtype,
            device="cpu",
            policy=policy,
            allow_reference=True,
            prefetch_timeout_seconds=2.0,
            tier_tensor_factory=(_cpu_factory if tiered else None),
        )

    def payload(self, layer, start, count, dtype=torch.float16):
        values = torch.arange(
            start * self.head_dim,
            (start + count) * self.head_dim,
            dtype=torch.float16,
        ).reshape(count, self.kv_heads, self.head_dim)
        key = values.mul(0.001).add_(float(layer + 1))
        value = values.mul(0.002).add_(float(10 + layer))
        return key.to(dtype), value.to(dtype)

    def query(self, layer, position, dtype=torch.float16):
        base = torch.arange(
            self.query_heads * self.head_dim, dtype=torch.float16
        ).reshape(1, self.query_heads, self.head_dim)
        return base.mul(0.01).add_(float(layer + 1 + position * 0.0001)).to(dtype)

    def test_single_page_bf16_prefill_and_three_tokens(self):
        dense = self.make_runtime(False, logical_pages=1, hot_pages=2,
                                  dtype=torch.bfloat16)
        tiered = self.make_runtime(True, logical_pages=1, hot_pages=2,
                                   dtype=torch.bfloat16)
        dense_state = dense.create_request(9)
        tiered_state = tiered.create_request(9)
        self.assertEqual(tiered.store.gpu_capacity_pages, 1)
        for start, count in ((0, 6), (6, 1), (7, 1), (8, 1)):
            for layer in range(self.layers):
                key, value = self.payload(layer, start, count, torch.bfloat16)
                dense.append((dense_state,), layer, key, value, (count,))
                tiered.append((tiered_state,), layer, key, value, (count,))
                query = self.query(layer, start + count - 1, torch.bfloat16)
                expected = dense.attend((dense_state,), layer, query, (1,),
                                        phase="decode")
                actual = tiered.attend((tiered_state,), layer, query, (1,),
                                       phase="decode")
                self.assertTrue(torch.allclose(actual.output, expected.output,
                                               atol=3e-3, rtol=3e-3))
        stats = tiered.profile_stats()
        actual = stats["actual_attention_execution_summary"]
        self.assertEqual(actual["total_calls"], stats["attention_calls"])
        self.assertEqual({item["workload"] for item in actual["executions"]},
                         {"decode"})
        self.assertEqual({item["engine"] for item in actual["executions"]},
                         {"tiered_streaming_exact_torch"})
        self.assertEqual({item["execution_path"] for item in actual["executions"]},
                         {"active_tier_streaming"})
        self.assertEqual({item["residency_path"] for item in actual["executions"]},
                         {"all_resident"})
        self.assertEqual(tiered_state.sequence_length, 9)
        self.assertEqual(stats["prefetch_count"], 0)
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["active_hot_cache_execution_guards"], 0)
        tiered.reset(tiered_state)
        self.assertEqual(tiered.profile_stats()["kv_pool_allocated_pages"], 0)
        tiered.close()
        dense.close()

    def test_actual_prefill_and_decode_execution_audit(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2,
                                    dtype=torch.bfloat16)
        state = runtime.create_request(9)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6, torch.bfloat16)
            runtime.append((state,), layer, key, value, (6,))
            query = self.query(layer, 5, torch.bfloat16).expand(6, -1, -1)
            runtime.attend((state,), layer, query, (6,), phase="prefill")
        for layer in range(self.layers):
            key, value = self.payload(layer, 6, 1, torch.bfloat16)
            runtime.append((state,), layer, key, value, (1,))
            runtime.attend((state,), layer, self.query(layer, 6, torch.bfloat16),
                           (1,), phase="decode")
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["total_calls"], 4)
        self.assertEqual({(item["workload"], item["count"])
                          for item in summary["executions"]},
                         {("full_prefill", 2), ("decode", 2)})
        runtime.close()

    def test_runtime_reaps_completed_call_on_attend_profile_and_close(self):
        class Event:
            done = False

            def query(self):
                return self.done

        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        events = []
        fences = []

        def completion_fence(result, kind):
            event = Event()
            fence = runtime.ownership._fence(kind, cuda_event=event)
            events.append(event)
            fences.append(fence)
            return fence

        with mock.patch.object(runtime.execution, "_attention_completion_fence",
                               side_effect=completion_fence):
            runtime.attend((state,), 0, self.query(0, 5), (1,), phase="decode")
            self.assertEqual(runtime.profile_stats()
                             ["actual_attention_execution_summary"]["pending_calls"], 1)
            events[0].done = True
            runtime.attend((state,), 0, self.query(0, 5), (1,), phase="decode")
            self.assertIsNone(fences[0].cuda_event)
            self.assertEqual(len(runtime._metrics.pending_attention_fence_ids()), 1)
            events[1].done = True
            self.assertEqual(runtime.profile_stats()
                             ["actual_attention_execution_summary"]["pending_calls"], 0)
        runtime.close()
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["total_calls"], 2)
        self.assertEqual(runtime.page_pool.allocated_pages, 0)

    def test_runtime_close_failure_retains_unresolved_event_for_retry(self):
        class Event:
            done = False

            def query(self):
                return self.done

        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        event = Event()
        fence = runtime.ownership._fence("attention_tiered_call",
                                         cuda_event=event)
        with mock.patch.object(runtime.execution, "_attention_completion_fence",
                               return_value=fence):
            runtime.attend((state,), 0, self.query(0, 5), (1,), phase="decode")
        with mock.patch.object(runtime.ownership, "quiesce",
                               side_effect=RuntimeError("injected close failure")):
            with self.assertRaisesRegex(RuntimeError, "injected close failure"):
                runtime.close()
        self.assertFalse(runtime._closed)
        self.assertIs(fence.cuda_event, event)
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["pending_calls"], 1)
        event.done = True
        runtime.close()
        runtime.close()
        self.assertEqual(runtime.profile_stats()
                         ["actual_attention_execution_summary"]["pending_calls"], 0)
        self.assertIsNone(fence.cuda_event)
        self.assertEqual(runtime.page_pool.allocated_pages, 0)

    def test_runtime_close_retries_request_page_unregister(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        original = runtime.active_tier.unregister_page
        calls = 0

        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("request unregister failure")
            return original(*args, **kwargs)

        with mock.patch.object(runtime.active_tier, "unregister_page",
                               side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "request unregister failure"):
                runtime.close()
            self.assertFalse(runtime._closed)
            self.assertFalse(runtime.store._closed)
            self.assertEqual(runtime.page_pool.allocated_pages, 1)
            self.assertEqual(len(runtime._tier_keys), 1)
            runtime.close()
        self.assertTrue(runtime._closed)
        self.assertEqual(runtime.page_pool.allocated_pages, 0)
        self.assertEqual(runtime.active_tier._registered, {})
        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)

    def test_runtime_close_retries_active_tier_final_unregister(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        handle = runtime.page_pool.allocate(owner_hint="external")
        runtime.page_pool.activate(handle, 1)
        runtime.page_pool.mark_data_updated(handle, version=1)
        runtime.page_pool.seal(handle, 1)
        key = runtime.active_tier.register_page(
            "external", handle, valid_tokens=1, data_epoch=1
        )
        original = runtime.active_tier.unregister_page
        calls = 0

        def fail_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("final unregister failure")
            return original(*args, **kwargs)

        with mock.patch.object(runtime.active_tier, "unregister_page",
                               side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "final unregister failure"):
                runtime.close()
            self.assertFalse(runtime._closed)
            self.assertFalse(runtime.active_tier._closed)
            self.assertFalse(runtime.store._closed)
            self.assertTrue(runtime.ownership.attention_pins)
            self.assertIn(key, runtime.active_tier._registered)
            runtime.close()
            runtime.close()
        self.assertTrue(runtime._closed)
        self.assertEqual(runtime.active_tier._registered, {})
        runtime.page_pool.release(handle)
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)

    def test_public_attend_reaps_ten_thousand_completed_observations(self):
        class DoneEvent:
            def query(self):
                return True

        runtime = self.make_runtime(False, logical_pages=1, hot_pages=2)
        state = runtime.create_request(1)
        calls = 0

        def observe_only(**kwargs):
            nonlocal calls
            fence = runtime.ownership._fence(
                "attention_call", cuda_event=DoneEvent()
            )
            runtime.ownership._remember_fence(fence)
            runtime._metrics.record_attention_execution(
                engine="generic_cuda", workload="decode",
                execution_path="paged_dispatcher", status="submitted",
                completion_fence=fence,
            )
            calls += 1

        # Exercise the public Runtime hook without 10000 redundant CPU kernels.
        with mock.patch.object(runtime.execution, "attend", side_effect=observe_only):
            for _ in range(10000):
                runtime.attend((state,), 0, self.query(0, 0), (1,),
                               phase="decode")
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(calls, 10000)
        self.assertEqual(summary["total_calls"], 10000)
        self.assertEqual(summary["pending_calls"], 0)
        self.assertEqual(len(runtime.ownership._operation_fences), 64)
        runtime.close()

    def test_explicit_fence_wait_reaps_matching_observation(self):
        class DoneEvent:
            def query(self):
                return True

        runtime = self.make_runtime(False, logical_pages=1, hot_pages=2)
        fence = runtime.ownership._fence(
            "attention_call", cuda_event=DoneEvent()
        )
        runtime.ownership._remember_fence(fence)
        runtime._metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        self.assertIs(runtime.wait_attention_fence(fence.operation_id), fence)
        self.assertIsNone(fence.cuda_event)
        self.assertEqual(runtime._metrics.pending_attention_fence_ids(), ())
        runtime.close()

    def test_runtime_close_keeps_event_when_query_fails(self):
        class BrokenEvent:
            def query(self):
                raise RuntimeError("injected event query failure")

        runtime = self.make_runtime(False, logical_pages=1, hot_pages=2)
        event = BrokenEvent()
        fence = runtime.ownership._fence(
            "attention_call", cuda_event=event
        )
        runtime.ownership._remember_fence(fence)
        runtime._metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        runtime.close()
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["pending_calls"], 1)
        self.assertEqual(summary["unresolved_error_calls"], 1)
        self.assertIs(fence.cuda_event, event)
        self.assertIn(fence.operation_id, runtime.ownership._operation_fences)

    def test_close_preserves_primary_and_event_query_error(self):
        class BrokenEvent:
            def query(self):
                raise RuntimeError("injected query failure")

        runtime = self.make_runtime(False, logical_pages=1, hot_pages=2)
        event = BrokenEvent()
        fence = runtime.ownership._fence(
            "attention_call", cuda_event=event
        )
        runtime.ownership._remember_fence(fence)
        runtime._metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence,
        )
        with mock.patch.object(runtime.ownership, "quiesce",
                               side_effect=RuntimeError("primary close failure")):
            with self.assertRaisesRegex(RuntimeError, "primary close failure"):
                runtime.close()
        self.assertFalse(runtime._closed)
        self.assertIsInstance(fence.query_error, RuntimeError)
        self.assertIsNone(fence.error)
        self.assertIn("query failure", str(fence.query_error))
        self.assertIs(fence.cuda_event, event)
        runtime.close()

    def test_failed_attention_call_is_not_counted_completed(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        with mock.patch.object(runtime._tier_streaming_attention, "execute",
                               side_effect=RuntimeError("attention failure")):
            with self.assertRaisesRegex(RuntimeError, "attention failure"):
                runtime.attend((state,), 0, self.query(0, 5), (1,), phase="decode")
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["total_calls"], 1)
        self.assertEqual(summary["failed_calls"], 1)
        self.assertEqual(summary["executions"][0]["status"], "failed")
        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)
        runtime.close()

    def test_dispatcher_fallback_records_selected_engine(self):
        runtime = self.make_runtime(False, logical_pages=1, hot_pages=2)
        runtime.attention_backend.workload_kinds = ("decode",)
        runtime.dispatcher.prefill_provider_name = "gather_sdpa_prefill"
        state = runtime.create_request(6)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
            query = self.query(layer, 5).expand(6, -1, -1)
            runtime.attend((state,), layer, query, (6,), phase="prefill")
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["fallback_calls"], 2)
        self.assertEqual(summary["executions"][0]["engine"],
                         "gather_sdpa_prefill")
        self.assertEqual(summary["executions"][0]["status"], "completed")
        runtime.close()

    def test_two_pages_cross_page_decode_keeps_reserve(self):
        dense = self.make_runtime(False, logical_pages=2, hot_pages=2,
                                  dtype=torch.bfloat16)
        runtime = self.make_runtime(True, logical_pages=2, hot_pages=2,
                                    dtype=torch.bfloat16)
        dense_state = dense.create_request(17)
        state = runtime.create_request(17)
        self.assertEqual(runtime.store.gpu_capacity_pages, 2)
        for start, count in ((0, 6),) + tuple((position, 1)
                                               for position in range(6, 17)):
            for layer in range(self.layers):
                key, value = self.payload(layer, start, count,
                                          torch.bfloat16)
                dense.append((dense_state,), layer, key, value, (count,))
                runtime.append((state,), layer, key, value, (count,))
                query = self.query(layer, start + count - 1,
                                   torch.bfloat16)
                expected = dense.attend((dense_state,), layer, query, (1,),
                                        phase="decode")
                actual = runtime.attend((state,), layer, query, (1,),
                                        phase="decode")
                self.assertTrue(torch.allclose(actual.output, expected.output,
                                               atol=3e-3, rtol=3e-3))
        self.assertEqual(state.sequence_length, 17)
        self.assertEqual(runtime.page_pool.allocated_pages, 2)
        stats = runtime.profile_stats()
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        actual = stats["actual_attention_execution_summary"]
        self.assertEqual(actual["total_calls"], stats["attention_calls"])
        self.assertEqual({item["engine"] for item in actual["executions"]},
                         {"tiered_streaming_exact_torch"})
        self.assertEqual({item["execution_path"] for item in actual["executions"]},
                         {"active_tier_streaming"})
        runtime.reset(state)
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)
        runtime.close()
        dense.close()

    def test_single_page_compute_pin_blocks_append_until_wave_closes(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(9)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        page_key = runtime._tier_registered_key(state.block_table.handles[0])
        wave = runtime.active_tier.acquire_wave(
            (page_key,), request_id="held-wave", layer=0
        )
        with self.assertRaisesRegex(RuntimeError, "injected wave failure"):
            with wave:
                key, value = self.payload(0, 6, 1)
                with self.assertRaisesRegex(KVCapacityError, "idle, complete GPU page"):
                    runtime.append((state,), 0, key, value, (1,))
                self.assertIsNone(state.pending_append)
                self.assertEqual(state.sequence_length, 6)
                self.assertGreater(runtime.profile_stats()["total_pin_count"], 0)
                with self.assertRaisesRegex(KVLifecycleError, "page is in use"):
                    runtime.store.begin_pending(page_key, "held-wave-append")
                with self.assertRaises(KVLifecycleError):
                    runtime.active_tier.evict(page_key)
                raise RuntimeError("injected wave failure")
        for layer in range(self.layers):
            key, value = self.payload(layer, 6, 1)
            runtime.append((state,), layer, key, value, (1,))
        stats = runtime.profile_stats()
        self.assertEqual(state.sequence_length, 7)
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["active_hot_cache_execution_guards"], 0)
        runtime.reset(state)
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)
        runtime.close()

    def test_single_page_rechecks_pin_at_pending_boundary(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(9)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        page_key = runtime._tier_registered_key(state.block_table.handles[0])
        entered = threading.Event()
        resume = threading.Event()
        errors = []
        original = runtime.active_tier.prepare_append

        def pause_before_pending(*args, **kwargs):
            entered.set()
            if not resume.wait(2.0):
                raise TimeoutError("append barrier timed out")
            return original(*args, **kwargs)

        key, value = self.payload(0, 6, 1)
        with mock.patch.object(runtime.active_tier, "prepare_append",
                               side_effect=pause_before_pending):
            thread = threading.Thread(
                target=lambda: self._capture_append_error(
                    runtime, state, key, value, errors
                )
            )
            thread.start()
            try:
                self.assertTrue(entered.wait(2.0))
                wave = runtime.active_tier.acquire_wave(
                    (page_key,), request_id="boundary-wave", layer=0
                )
                try:
                    resume.set()
                    thread.join(timeout=2.0)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual(len(errors), 1)
                    self.assertIsInstance(errors[0], KVCapacityError)
                    self.assertIsNone(state.pending_append)
                    self.assertEqual(state.sequence_length, 6)
                finally:
                    wave.close(timeout=2.0)
            finally:
                resume.set()
                thread.join(timeout=2.0)
        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)
        runtime.reset(state)
        runtime.close()

    def test_single_page_write_blocks_direct_attention_wave(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(9)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        page_key = runtime._tier_registered_key(state.block_table.handles[0])
        entered = threading.Event()
        resume = threading.Event()
        errors = []
        original_append = runtime.kv_kernel_backend.append_kv

        def pause_kernel(*args, **kwargs):
            entered.set()
            if not resume.wait(2.0):
                raise TimeoutError("kernel barrier timed out")
            return original_append(*args, **kwargs)

        key, value = self.payload(0, 6, 1)
        with mock.patch.object(runtime.kv_kernel_backend, "append_kv",
                               side_effect=pause_kernel):
            thread = threading.Thread(
                target=lambda: self._capture_append_error(
                    runtime, state, key, value, errors
                )
            )
            thread.start()
            try:
                self.assertTrue(entered.wait(2.0))
                with self.assertRaisesRegex(
                    KVLifecycleError, "during append"
                ):
                    runtime.active_tier.acquire_wave(
                        (page_key,), request_id="concurrent-wave", layer=0
                    )
            finally:
                resume.set()
                thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        for layer in range(1, self.layers):
            next_key, next_value = self.payload(layer, 6, 1)
            runtime.append((state,), layer, next_key, next_value, (1,))
        stats = runtime.profile_stats()
        self.assertEqual(state.sequence_length, 7)
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["active_hot_cache_execution_guards"], 0)
        runtime.reset(state)
        runtime.close()

    @staticmethod
    def _capture_append_error(runtime, state, key, value, errors):
        try:
            runtime.append((state,), 0, key, value, (1,))
        except BaseException as error:
            errors.append(error)

    def test_single_page_rejects_pending_guard_and_inflight_migration(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(9)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        page_key = runtime._tier_registered_key(state.block_table.handles[0])
        key, value = self.payload(0, 6, 1)
        original_handle = state.block_table.handles[0]
        descriptor = runtime.page_pool.descriptor(original_handle)
        original_epoch = descriptor.data_version
        original_valid_tokens = descriptor.valid_tokens

        runtime.store.begin_pending(page_key, "other-append")
        try:
            with self.assertRaises(KVCapacityError):
                runtime.append((state,), 0, key, value, (1,))
        finally:
            runtime.store.end_pending(page_key, "other-append")

        guard = runtime.active_tier.begin_hot_cache_execution("other-read")
        try:
            with self.assertRaises(KVCapacityError):
                runtime.append((state,), 0, key, value, (1,))
        finally:
            guard.close(timeout=2.0)

        runtime.active_tier.evict(page_key).wait(timeout_seconds=2.0)
        with self.assertRaises(KVCapacityError):
            runtime.append((state,), 0, key, value, (1,))
        entered = threading.Event()
        resume = threading.Event()
        original_copy = runtime.active_tier._copy_pairs

        def pause_migration(*args):
            entered.set()
            if not resume.wait(2.0):
                raise TimeoutError("migration barrier timed out")
            return original_copy(*args)

        with mock.patch.object(runtime.active_tier, "_copy_pairs",
                               side_effect=pause_migration):
            fence = runtime.active_tier.prefetch(page_key)
            try:
                self.assertTrue(entered.wait(2.0))
                with self.assertRaises(KVCapacityError):
                    runtime.append((state,), 0, key, value, (1,))
            finally:
                resume.set()
                fence.wait(timeout_seconds=2.0)
        self.assertEqual(state.block_table.handles, [original_handle])
        self.assertEqual(state.sequence_length, 6)
        self.assertIsNone(state.pending_append)
        self.assertEqual(descriptor.data_version, original_epoch)
        self.assertEqual(descriptor.valid_tokens, original_valid_tokens)
        for layer in range(self.layers):
            next_key, next_value = self.payload(layer, 6, 1)
            runtime.append((state,), layer, next_key, next_value, (1,))
        stats = runtime.profile_stats()
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["active_hot_cache_execution_guards"], 0)
        self.assertTrue(all(slot.inflight_io == 0 and slot.pin_count == 0
                            and not slot.pending_operations
                            for slot in runtime.store._slots))
        runtime.reset(state)
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)
        runtime.close()

    def test_single_page_append_failure_releases_pending(self):
        runtime = self.make_runtime(True, logical_pages=1, hot_pages=2)
        state = runtime.create_request(9)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 6)
            runtime.append((state,), layer, key, value, (6,))
        key, value = self.payload(0, 6, 1)
        with mock.patch.object(runtime.kv_kernel_backend, "append_kv",
                               side_effect=RuntimeError("injected append failure")):
            with self.assertRaisesRegex(RuntimeError, "injected append failure"):
                runtime.append((state,), 0, key, value, (1,))
        self.assertIsNone(state.pending_append)
        self.assertEqual(state.sequence_length, 6)
        stats = runtime.profile_stats()
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["active_hot_cache_execution_guards"], 0)
        runtime.reset(state)
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)
        runtime.close()

    def test_failed_cold_page_prefetch_releases_io_pins(self):
        runtime = self.make_runtime(True, logical_pages=3, hot_pages=2)
        state = runtime.create_request(3 * self.page_size)
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, 2 * self.page_size)
            runtime.append((state,), layer, key, value, (2 * self.page_size,))
        self.assertGreater(runtime.profile_stats()["eviction_count"], 0)
        cold_key = next(
            key for key in (
                runtime._tier_registered_key(handle)
                for handle in state.block_table.handles
            ) if not runtime.active_tier._gpu_resident(key)
        )
        with mock.patch.object(runtime.active_tier, "_copy_pairs",
                               side_effect=RuntimeError("injected migration failure")):
            with self.assertRaisesRegex(RuntimeError, "injected migration failure"):
                runtime.active_tier.prefetch(cold_key).wait(timeout_seconds=2.0)
        stats = runtime.profile_stats()
        self.assertEqual(stats["total_pin_count"], 0)
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["active_hot_cache_execution_guards"], 0)
        self.assertTrue(all(slot.inflight_io == 0 and slot.pin_count == 0
                            and not slot.pending_operations
                            for slot in runtime.store._slots))
        runtime.reset(state)
        self.assertEqual(runtime.profile_stats()["kv_pool_allocated_pages"], 0)
        runtime.close()

    def test_streaming_workloads_validate_before_selection_and_trace_actual_engine(self):
        runtime = self.make_runtime(tiered=True)
        state = runtime.create_request(16)
        key, value = self.payload(0, 0, 6)
        runtime.append((state,), 0, key, value, (6,))
        cases = (
            (6, PagedWorkload.FULL_PREFILL, PagedWorkload.DECODE),
            (5, PagedWorkload.CHUNKED_PREFILL, PagedWorkload.FULL_PREFILL),
            (4, PagedWorkload.SHORT_SUFFIX, PagedWorkload.CHUNKED_PREFILL),
            (1, PagedWorkload.DECODE, PagedWorkload.FULL_PREFILL),
        )
        for length, valid, forged in cases:
            query = torch.randn(length, self.query_heads, self.head_dim)
            result = runtime.attend((state,), 0, query, (length,), phase=valid)
            self.assertEqual(result.provider_metrics["provider"], "tiered_streaming_exact_torch")
            for label in (forged.value, forged):
                with patch.object(runtime.selection, "select", side_effect=AssertionError("selection reached")):
                    with self.assertRaisesRegex(ValueError, forged.value):
                        runtime.attend((state,), 0, query, (length,), phase=label)
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["total_calls"], 4)
        self.assertEqual({item["workload"] for item in summary["executions"]},
                         {item.value for _, item, _ in cases})
        self.assertEqual({item["execution_path"] for item in summary["executions"]},
                         {"active_tier_streaming"})
        self.assertEqual(runtime.profile_stats()["paged_attention_provider"],
                         "reference_paged_exact")
        runtime.close()

    def test_one_token_full_prefill_is_not_decode(self):
        runtime = self.make_runtime(tiered=True)
        state = runtime.create_request(16)
        key, value = self.payload(0, 0, 1)
        runtime.append((state,), 0, key, value, (1,))
        query = torch.randn(1, self.query_heads, self.head_dim)
        result = runtime.attend((state,), 0, query, (1,), phase="full_prefill")
        self.assertEqual(result.provider_metrics["provider"], "tiered_streaming_exact_torch")
        runtime.attend((state,), 0, query, (1,))
        for label in ("decode", PagedWorkload.DECODE):
            with self.assertRaisesRegex(ValueError, "decode"):
                runtime.attend((state,), 0, query, (1,), phase=label)
        summary = runtime.profile_stats()["actual_attention_execution_summary"]
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["last"]["workload"], "full_prefill")
        runtime.close()

    def test_four_hot_pages_run_sixteen_logical_pages_end_to_end(self):
        dense = self.make_runtime(tiered=False)
        tiered = self.make_runtime(tiered=True)
        dense_state = dense.create_request(self.logical_pages * self.page_size)
        tiered_state = tiered.create_request(self.logical_pages * self.page_size)

        total_tokens = self.logical_pages * self.page_size
        # Three pages leave one bounded streaming slot for historical pages.
        chunk_tokens = (self.hot_pages - 1) * self.page_size
        start = 0
        outputs_checked = 0
        while start < total_tokens:
            count = min(chunk_tokens, total_tokens - start)
            for layer in range(self.layers):
                key, value = self.payload(layer, start, count)
                dense.append((dense_state,), layer, key, value, (count,))
                tiered.append((tiered_state,), layer, key, value, (count,))
                query = self.query(layer, start + count - 1)
                dense_result = dense.attend(
                    (dense_state,), layer, query, (1,), phase="decode"
                )
                tiered_result = tiered.attend(
                    (tiered_state,), layer, query, (1,), phase="decode"
                )
                self.assertTrue(
                    torch.allclose(
                        tiered_result.output,
                        dense_result.output,
                        atol=3e-3,
                        rtol=3e-3,
                    )
                )
                self.assertFalse(
                    tiered_result.provider_metrics["full_kv_workspace"]
                )
                self.assertEqual(
                    tiered_result.provider_metrics[
                        "resident_working_set_pages"
                    ],
                    1,
                )
                outputs_checked += 1
            start += count
            for handle in tiered_state.block_table.handles:
                key = tiered._tier_registered_key(handle)
                self.assertIsNotNone(key)
                self.assertEqual(
                    key.data_epoch,
                    tiered.page_pool.descriptor(handle).data_version,
                )

        self.assertEqual(tiered.page_pool.page_count, self.logical_pages)
        self.assertEqual(tiered.store.gpu_capacity_pages, self.hot_pages)
        self.assertEqual(tiered_state.sequence_length, total_tokens)
        self.assertGreater(outputs_checked, 0)
        stats = tiered.profile_stats()
        self.assertTrue(stats["tier_metrics_sampled"])
        self.assertGreater(stats["eviction_count"], 0)
        self.assertGreater(stats["prefetch_count"], 0)
        self.assertGreater(stats["d2h_kv_bytes"], 0)
        self.assertGreater(stats["h2d_kv_bytes"], 0)
        actual = stats["actual_attention_execution_summary"]
        self.assertEqual(actual["total_calls"], stats["attention_calls"])
        self.assertEqual({item["engine"] for item in actual["executions"]},
                         {"tiered_streaming_exact_torch"})
        self.assertEqual({item["execution_path"] for item in actual["executions"]},
                         {"active_tier_streaming"})
        self.assertEqual(stats["pending_tier_operations"], 0)
        self.assertEqual(stats["total_ref_count"], stats["logical_owner_count"])

        tiered.reset(tiered_state)
        reset_stats = tiered.profile_stats()
        self.assertEqual(reset_stats["kv_pool_allocated_pages"], 0)
        self.assertEqual(reset_stats["gpu_kv_used_pages"], 0)
        self.assertEqual(reset_stats["cpu_kv_used_bytes"], 0)
        tiered.close()
        dense.close()

    def test_active_tier_batch_gate_and_close_with_cpu_pages(self):
        runtime = self.make_runtime(tiered=True)
        first = runtime.create_request(6 * self.page_size)
        second = runtime.create_request(6 * self.page_size)
        key, value = self.payload(0, 0, self.page_size)
        with self.assertRaisesRegex(NotImplementedError, "batch 1"):
            runtime.append(
                (first, second),
                0,
                torch.cat((key, key), dim=0),
                torch.cat((value, value), dim=0),
                (self.page_size, self.page_size),
            )
        for start, count in ((0, 3 * self.page_size), (3 * self.page_size, 2 * self.page_size)):
            for layer in range(self.layers):
                chunk_key, chunk_value = self.payload(layer, start, count)
                runtime.append(
                    (first,), layer, chunk_key, chunk_value, (count,)
                )
        before_close = runtime.profile_stats()
        self.assertGreater(before_close["cpu_kv_used_bytes"], 0)
        self.assertEqual(before_close["pending_tier_operations"], 0)
        self.assertEqual(runtime.prefetch_timeout_seconds, 2.0)
        runtime.close()

    def test_continuation_prefetches_an_evicted_partial_tail(self):
        dense = self.make_runtime(tiered=False)
        tiered = self.make_runtime(tiered=True)
        dense_state = dense.create_request(4 * self.page_size)
        tiered_state = tiered.create_request(4 * self.page_size)
        initial = self.page_size + self.page_size // 2
        for layer in range(self.layers):
            key, value = self.payload(layer, 0, initial)
            dense.append((dense_state,), layer, key, value, (initial,))
            tiered.append((tiered_state,), layer, key, value, (initial,))

        tail_handle = tiered_state.block_table.handles[-1]
        old_key = tiered._tier_registered_key(tail_handle)
        tiered.active_tier.evict(old_key).wait(timeout_seconds=2.0)
        self.assertTrue(
            all(
                location.cpu_slot is not None
                for location in tiered.store.location_sets(old_key)
            )
        )
        for layer in range(self.layers):
            key, value = self.payload(layer, initial, 1)
            dense.append((dense_state,), layer, key, value, (1,))
            tiered.append((tiered_state,), layer, key, value, (1,))
            query = self.query(layer, initial)
            dense_result = dense.attend(
                (dense_state,), layer, query, (1,), phase="decode"
            )
            tiered_result = tiered.attend(
                (tiered_state,), layer, query, (1,), phase="decode"
            )
            self.assertTrue(
                torch.allclose(
                    tiered_result.output,
                    dense_result.output,
                    atol=3e-3,
                    rtol=3e-3,
                )
            )
        new_key = tiered._tier_registered_key(tail_handle)
        self.assertGreater(new_key.data_epoch, old_key.data_epoch)
        stats = tiered.profile_stats()
        self.assertGreater(stats["d2h_kv_bytes"], 0)
        self.assertGreater(stats["h2d_kv_bytes"], 0)
        tiered.close()
        dense.close()



class SharedGuardRuntimeRecoveryTest(unittest.TestCase):
    def setUp(self):
        import os
        from tests.test_active_tier_coordinator import _GuardProofEvent
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        fixture = ActiveTierRuntimeTest()
        self.runtime = fixture.make_runtime(True, logical_pages=2, hot_pages=2)
        self.runtime.prefetch_timeout_seconds = 0.0
        self.state = self.runtime.create_request(16)
        for layer in range(fixture.layers):
            key, value = fixture.payload(layer, 0, 6)
            self.runtime.append((self.state,), layer, key, value, (6,))
        self.event = _GuardProofEvent()
        self.tier = self.runtime.active_tier
        self.tier._compute_event_factory = lambda: self.event
        self.guard = self.tier.begin_hot_cache_execution(self.state.request_id)
        self.addCleanup(self.tier._executor.shutdown, wait=True)

    def reject(self):
        with mock.patch.object(self.tier._executor, "submit",
                               side_effect=RuntimeError("submit rejected")) as submit:
            with self.assertRaisesRegex(RuntimeError, "submit rejected"):
                self.guard.submit_close()
        self.assertEqual(submit.call_count, 1)
        self.fence = self.guard.completion_fence
        self.assertEqual(self.fence.status, "failed")

    def kept(self):
        self.assertFalse(self.runtime._closed)
        self.assertEqual(self.runtime.page_pool.allocated_pages, 1)
        self.assertEqual(len(self.state.block_table.handles), 1)
        self.assertIs(self.tier._execution_guards[self.guard.token], self.guard)
        self.assertEqual(self.runtime.store.active_execution_guards, 1)
        self.assertFalse(self.guard.closed)
        for page in self.runtime.page_pool.descriptors:
            self.assertEqual((page.inflight_compute, page.inflight_io), (0, 0))

    def closed(self):
        self.assertTrue(self.runtime._closed)
        self.assertTrue(self.guard.event_completed)
        self.assertEqual(self.fence.status, "failed")
        self.assertIs(self.guard.completion_event, self.event)
        self.assertEqual(self.runtime.page_pool.allocated_pages, 0)
        self.assertEqual(self.runtime.store.active_execution_guards, 0)
        self.assertEqual(self.tier._operations, {})
        self.assertEqual(self.tier._execution_guards, {})
        stats = self.runtime.profile_stats()
        self.assertEqual(stats["total_pin_count"], 0)
        self.runtime.close()

    def test_T06_full_runtime_close_retries_after_event_finishes(self):
        self.reject()
        with self.assertRaises(KVLifecycleError):
            self.runtime.close()
        self.kept()
        self.event.ready.set()
        with mock.patch.object(self.tier._executor, "submit",
                               side_effect=AssertionError("must not submit another worker")):
            self.runtime.close()
        self.closed()

    def test_T16_runtime_retains_request_after_record_failure(self):
        with mock.patch.object(self.tier, "_record_compute_event",
                               side_effect=RuntimeError("record failed")):
            with self.assertRaisesRegex(RuntimeError, "record failed"):
                self.guard.submit_close()
        with self.assertRaises(KVLifecycleError):
            self.runtime.close()
        self.kept()
        with self.assertRaises(KVLifecycleError):
            self.runtime.close()
        self.kept()
        self.assertIsNone(self.guard.completion_event)
        self.assertFalse(self.guard.event_completed)
        self.assertEqual(self.guard.completion_fence.status, "failed")

    def test_T18_provider_error_stays_primary_after_submit_error(self):
        provider_error = RuntimeError("provider queued partial work")
        cleanup_error = RuntimeError("submit rejected")
        submitted = []

        def provider(*args, **kwargs):
            submitted.append("simulated CUDA submission")
            self.runtime.dispatcher._engine_invoked = True
            self.runtime.dispatcher.last_decision = {"attention_backend": "generic_cuda"}
            raise provider_error

        with mock.patch.object(self.runtime.dispatcher, "execute_device", side_effect=provider):
            with mock.patch.object(self.tier._executor, "submit", side_effect=cleanup_error) as submit:
                with self.assertRaisesRegex(RuntimeError, "provider queued") as caught:
                    self.runtime.execution._attend_active_tier_device_hit(
                        self.state, 0, None, self.guard)
        self.assertIs(caught.exception, provider_error)
        self.assertEqual(provider_error.kv_cleanup_errors, (cleanup_error,))
        self.assertEqual(submitted, ["simulated CUDA submission"])
        self.assertEqual(submit.call_count, 1)
        self.fence = self.guard.completion_fence
        self.assertIs(self.fence.error, cleanup_error)
        with self.assertRaises(KVLifecycleError):
            self.runtime.close()
        self.kept()
        self.event.ready.set()
        self.runtime.close()
        self.closed()

    def test_T20_full_runtime_does_not_ignore_missing_operation(self):
        self.reject()
        self.tier._operations.pop(self.fence.operation_id)
        with self.assertRaises(KVLifecycleError):
            self.runtime.close()
        self.kept()
        self.assertEqual(self.tier._operations, {})
        self.event.ready.set()
        self.runtime.close()
        self.closed()



class GuardPublicationRuntimeTest(unittest.TestCase):
    def test_T14_repeated_guard_close_interleaves_with_runtime_close(self):
        import os
        from tests.test_active_tier_coordinator import (
            _GuardProofEvent, _SubmissionPublicationGate, _publication_actor)
        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "-1")
        for failed in (False, True):
            with self.subTest(submit_failed=failed):
                fixture = ActiveTierRuntimeTest()
                runtime = fixture.make_runtime(True, logical_pages=2, hot_pages=2)
                runtime.prefetch_timeout_seconds = 0.0
                state = runtime.create_request(16)
                for layer in range(fixture.layers):
                    key, value = fixture.payload(layer, 0, 6)
                    runtime.append((state,), layer, key, value, (6,))
                tier = runtime.active_tier
                event = _GuardProofEvent()
                tier._compute_event_factory = lambda: event
                guard = tier.begin_hot_cache_execution(state.request_id)
                failure = RuntimeError("publication rejected") if failed else None
                control = _SubmissionPublicationGate(failure)
                actors = []
                self.addCleanup(tier._executor.shutdown, wait=True)
                self.addCleanup(control.release.set)
                with mock.patch.object(tier._executor, "submit", side_effect=control.submit):
                    with mock.patch.object(runtime.store, "end_execution_guard",
                                           wraps=runtime.store.end_execution_guard) as end:
                        thread, result = _publication_actor(actors, guard.submit_close)
                        self.assertTrue(control.entered.wait(3))
                        fence = guard.completion_fence
                        for _ in range(2):
                            with self.assertRaises(KVLifecycleError):
                                guard.close(timeout=0)
                        with self.assertRaises(KVLifecycleError):
                            runtime.close()
                        self.assertFalse(runtime._closed)
                        self.assertEqual(runtime.page_pool.allocated_pages, 1)
                        self.assertIs(tier._execution_guards[guard.token], guard)
                        self.assertIs(tier._operations[fence.operation_id], fence)
                        self.assertIs(guard.completion_event, event)
                        self.assertIsNone(fence.io_future)
                        self.assertEqual(fence.submission_state, "SUBMITTING")
                        self.assertEqual(fence.status, "submitted")
                        self.assertFalse(guard.event_completed)
                        self.assertEqual(end.call_count, 0)
                        control.release.set()
                        thread.join(3)
                        self.assertFalse(thread.is_alive())
                        if failed:
                            self.assertIs(result.get("error"), failure)
                            self.assertEqual(fence.submission_state, "SUBMIT_FAILED")
                            self.assertIsNone(fence.io_future)
                        else:
                            self.assertNotIn("error", result)
                            self.assertIs(result["value"], fence)
                            self.assertEqual(fence.submission_state, "SUBMITTED")
                            self.assertIs(fence.io_future, control.future)
                        with self.assertRaises(KVLifecycleError):
                            runtime.close()
                        self.assertFalse(runtime._closed)
                        self.assertEqual(end.call_count, 0)
                        event.ready.set()
                        if not failed:
                            control.run()
                            self.assertIs(guard.close(), fence)
                        runtime.close()
                        runtime.close()
                        self.assertTrue(runtime._closed)
                        self.assertEqual(runtime.page_pool.allocated_pages, 0)
                        self.assertTrue(guard.closed)
                        self.assertTrue(guard.event_completed)
                        self.assertIs(guard.completion_event, event)
                        self.assertEqual(fence.status, "failed" if failed else "completed")
                        self.assertEqual((control.calls, end.call_count), (1, 1))
                        self.assertEqual(tier._operations, {})
                        self.assertEqual(tier._execution_guards, {})
                        self.assertEqual(runtime.profile_stats()["total_pin_count"], 0)
                        if failed:
                            with self.assertRaises(KVLifecycleError):
                                guard.close(timeout=0)
                            self.assertEqual(fence.status, "failed")


if __name__ == "__main__":
    unittest.main()
