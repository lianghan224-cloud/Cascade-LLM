"""CPU-only regressions for merged policy and completion-report boundaries."""
import types
import unittest
from unittest import mock

from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.kv.metrics import KVMetrics
from layer_streaming.kv_policy import KVPolicy


class CleanupContractTest(unittest.TestCase):
    def test_dense_is_explicitly_experimental_and_default_off(self):
        policy = KVPolicy()
        self.assertIs(policy.experimental_dense_decode, False)
        self.assertIs(policy.as_dict()["experimental_dense_decode"], False)
        runtime = types.SimpleNamespace(
            active_tier_enabled=True,
            selection=types.SimpleNamespace(name="dense"), policy=policy)
        coordinator = KVExecutionCoordinator(runtime)
        with mock.patch.object(coordinator, "_dense_device_environment",
                               side_effect=AssertionError("device probe")):
            self.assertEqual(coordinator._dense_scope_reason(
                (object(),), object(), (1,), "decode"), "experimental_disabled")

    def test_dense_opt_in_rejects_truthy_non_bools(self):
        for value in [None, 0, 1, "false", "true"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                KVPolicy(experimental_dense_decode=value)
        self.assertIs(KVPolicy(experimental_dense_decode=True)
                      .experimental_dense_decode, True)

    def test_metrics_legacy_fields_follow_actual_ledger(self):
        metrics = KVMetrics()
        metrics.record_attention_execution(
            engine="cpu_reference", workload="decode",
            execution_path="paged_dispatcher", status="completed")
        payload = metrics.as_dict()
        self.assertEqual(payload["attention_execution_counts"],
                         metrics.attention_execution_summary()["executions"])
        self.assertEqual(payload["last_attention_execution"]["status"], "completed")
        self.assertEqual(payload["attention_execution_counts"][0]["count"], 1)

    def test_failed_fence_remains_pending_until_completion_proof(self):
        from layer_streaming.kv.fence import KVOperationFence
        metrics = KVMetrics()
        fence = KVOperationFence(operation_id="failed", request_id=1,
                                 kind="attention_call", status="failed",
                                 error=RuntimeError("injected failure"))
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="paged_dispatcher", status="submitted",
            completion_fence=fence)
        self.assertFalse(metrics.confirm_attention_execution("failed"))
        summary = metrics.attention_execution_summary()
        self.assertEqual(summary["failed_calls"], 1)
        self.assertEqual(summary["pending_calls"], 1)

    def test_submitted_without_proof_is_never_reported_completed(self):
        metrics = KVMetrics()
        metrics.record_attention_execution(
            engine="generic_cuda", workload="decode",
            execution_path="active_tier_device_selected", status="submitted")
        self.assertEqual(metrics.as_dict()["last_attention_execution"]["status"],
                         "submitted")
        self.assertEqual(metrics.attention_execution_summary()["pending_calls"], 1)


if __name__ == "__main__":
    unittest.main()
