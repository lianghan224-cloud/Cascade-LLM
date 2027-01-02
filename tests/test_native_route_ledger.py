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

    def run_phases(self, width=1, manager=None):
        with manager or self.harness.runtime() as runtime:
            states = [runtime.create_request(8) for _ in range(width)]
            def step(selected, lengths, phase):
                def x(h):
                    return torch.ones(sum(lengths), h, 128, dtype=torch.bfloat16, device="cpu")
                runtime.append(selected, 0, x(runtime.num_kv_heads), x(runtime.num_kv_heads), lengths)
                runtime.attend(selected, 0, x(runtime.num_query_heads), lengths, phase=phase)
            for row, state in enumerate(states):
                step((state,), (2 + row,), "prefill")
            step(tuple(states), (1,) * width, "decode")
            runtime.quiesce()
            return runtime.profile_stats()

    def test_dense_and_mha_serial_rows_are_two_calls_not_one_varlen(self):
        from layer_streaming.attention.paged.native_flash_sdpa_b2 import NativeFlashSDPAMHASerialRowsBackend
        from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import NativeFlashSDPAB2_2KSerialAttentionBackend
        for cls, heads, kv, page_count, leaf in (
            (NativeFlashSDPAMHASerialRowsBackend,16,16,16,"native_flash_sdpa_decode_mha"),
            (NativeFlashSDPAB2_2KSerialAttentionBackend,32,8,258,"native_flash_sdpa_decode_2k"),
        ):
            reg = b4.default_paged_registry(load_cuda=False)
            backend = cls()
            reg.register(PagedProviderBundle(cls.name, backend, b4.TorchPagedKVKernelBackend()))
            with patch("layer_streaming.kv.runtime.validate_runtime_provider",return_value=backend):
                manager = b4.PagedKVRuntime(layer_count=1, num_query_heads=heads, num_kv_heads=kv,
                    head_dim=128, page_count=page_count, page_size=16, device="cpu",
                    dtype=torch.bfloat16, policy=b4.KVPolicy(attention_backend=cls.name),
                    prefill_backend="gather_sdpa_prefill", provider_registry=reg)
            ledger, _ = verify_route_ledger(self.run_phases(2, manager), cls.name,
                                            scheduled_calls={"full_prefill":2, "decode":1})
            row = next(r for r in ledger["executions"] if r["workload"]=="decode")
            self.assertEqual((row["actual_attention_provider"], row["attention_operator_calls"]),
                             (leaf, 2))

    def test_equal_phase_totals_cannot_hide_a_different_width_distribution(self):
        stats = self.run_phases(2)
        good = {("full_prefill", 1): 2, ("decode", 2): 1}
        phases = {"full_prefill": 2, "decode": 1}
        verify_route_ledger(stats, b4.NAME, scheduled_calls=phases, scheduled_widths=good)
        for width in (1, 4):
            wrong = {("full_prefill", 1): 2, ("decode", width): 1}
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "width distribution"):
                verify_route_ledger(stats, b4.NAME, scheduled_calls=phases, scheduled_widths=wrong)

    def test_lower_width_leaf_and_packed_op_are_not_attributed_to_wrapper(self):
        for width in (1, 2, 4):
            stats = self.run_phases(width)
            ledger, _ = verify_route_ledger(stats, b4.NAME,
                scheduled_calls={"full_prefill":width, "decode":1})
            row = next(r for r in ledger["executions"] if r["workload"] == "decode")
            self.assertEqual(row["attention_operator_calls"], 1)
            self.assertEqual(row["work_item_width"], width)
            self.assertEqual(row["actual_attention_provider"],
                             {1:"native_flash_sdpa_decode", 2:b4.B2_NAME, 4:b4.NAME}[width])
            for key, value in (("actual_attention_provider", "reference_paged_exact"),
                               ("attention_operator_calls", 0), ("native_op", None),
                               ("returned_provider", None), ("work_item_width", 3)):
                bad = deepcopy(stats)
                next(r for r in bad["actual_attention_execution_summary"]["executions"]
                     if r["workload"] == "decode")[key] = value
                with self.subTest(width=width, key=key), self.assertRaises(ValueError):
                    verify_route_ledger(bad, b4.NAME)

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
