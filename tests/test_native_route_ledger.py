"""Versioned route + completion reconciliation for old Native CPU fixtures."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.providers.base import PagedProviderBundle
from tests import test_native_b4_short as b4
from tools.research_old_model_replay import verify_route_ledger


class NativeRouteLedgerTests(unittest.TestCase):
    def setUp(self):
        # Use the existing actual CPU KV runtime with isolated native device/op boundaries.
        self.harness = b4.NativeB4ShortCPU()
        self.harness.setUp()
        self.addCleanup(self.harness.doCleanups)

    def run_phases(self):
        with self.harness.runtime() as runtime:
            state = runtime.create_request(8)
            for n, phase in ((2, "prefill"), (1, "decode")):
                def x(h):
                    return torch.ones(n, h, 128, dtype=torch.bfloat16, device="cpu")
                runtime.append((state,), 0, x(8), x(8), (n,))
                runtime.attend((state,), 0, x(32), (n,), phase=phase)
            runtime.quiesce()
            return runtime.profile_stats()

    def test_configured_gather_and_native_completion_reconcile(self):
        stats = self.run_phases()
        ledger, routing = verify_route_ledger(stats, b4.NAME)
        self.assertEqual((ledger["total_calls"], routing["total_calls"]), (2, 2))
        self.assertEqual(verify_route_ledger(stats, b4.NAME,
                         scheduled_calls={"full_prefill": 1, "decode": 1}), (ledger, routing))
        with self.assertRaisesRegex(ValueError, "scheduled layer calls"):
            verify_route_ledger(stats, b4.NAME, scheduled_calls={"full_prefill": 2, "decode": 1})
        with self.assertRaisesRegex(ValueError, "completed phase receipt"):
            verify_route_ledger(stats, b4.NAME, require_cuda=True)
        self.assertEqual(ledger["legacy_fallback_calls"], 1)
        self.assertEqual(routing["legacy_fallback_calls"], 1)
        self.assertEqual(routing["reference_fallback_calls"], 0)
        self.assertEqual({r["selection_mode"] for r in ledger["executions"]},
                         {"native_decode", "configured_prefill"})

    def test_unchanged_names_with_wrong_phase_or_reference_must_reject(self):
        stats = self.run_phases()
        for key, rows, field, value in (
            ("provider_routing_summary", "decisions", "selection_mode", "native_decode"),
            ("provider_routing_summary", "decisions", "is_reference", True),
            ("provider_routing_summary", "decisions", "requested", "generic_cuda"),
            ("actual_attention_execution_summary", "executions", "engine", b4.NAME),
            ("actual_attention_execution_summary", "executions", "workload", "decode"),
            ("actual_attention_execution_summary", "executions", "fallback_reason", "unexpected"),
        ):
            data = deepcopy(stats)
            row = next(r for r in data[key][rows] if r["workload"] == "full_prefill")
            row[field] = value
            with self.subTest(key=key, field=field), self.assertRaises(ValueError):
                verify_route_ledger(data, b4.NAME)

    def test_ledger_must_correspond_to_every_returned_phase(self):
        stats = self.run_phases()
        for mutation in ("no_execution", "missing_phase", "pending", "count", "no_count", "legacy"):
            data = deepcopy(stats)
            ledger = data["actual_attention_execution_summary"]
            routing = data["provider_routing_summary"]
            if mutation == "no_execution":
                ledger["executions"].pop()
                ledger["total_calls"] -= 1
            elif mutation == "missing_phase":
                del routing["decisions"][0]["workload"]
            elif mutation == "pending":
                ledger["executions"][0]["status"] = "submitted"
            elif mutation == "count":
                ledger["executions"][0]["count"] += 1
                ledger["total_calls"] += 1
            elif mutation == "no_count":
                del ledger["executions"][0]["count"]
            else:
                ledger.pop("schema_version", None)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                verify_route_ledger(data, b4.NAME)

    def test_replaced_bound_decode_object_rejected_even_with_same_name(self):
        d = self.harness.d
        original = d.registry.get(b4.NAME)
        impostor = type(original.attention_backend)()
        d.registry.register(PagedProviderBundle(b4.NAME, impostor, original.kv_kernel_backend),
                            replace=True)
        with patch.object(impostor, "prepare_decode") as prepare, self.assertRaises(KVUnsupportedError):
            d.execute(b4.make_batch(), phase="decode")
        prepare.assert_not_called()
        self.assertFalse(d._engine_invoked)
