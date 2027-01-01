"""Offline contract tests for 70B. No model, CUDA or device discovery."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import l40s_large as large


class LargePlan(unittest.TestCase):
    def test_g3_requires_explicit_boolean_allowance_and_192_gib(self):
        auth = dict(expires_at=time.time() + 100, host_memory_mib=192 * 1024)
        scope = dict(mode="rental", sm="sm89", name="NVIDIA L40S", authorization=auth)
        for diag in (None, {}, {"run_large": False}, {"run_large": 1}, {"run_large": "true"}):
            with self.assertRaisesRegex(ValueError, "run_large"):
                large._admit_large(dict(scope, diagnostic=diag))
        scope["diagnostic"] = {"run_large": True}
        large._admit_large(scope)
        auth["host_memory_mib"] -= 1
        with self.assertRaisesRegex(ValueError, "192"):
            large._admit_large(scope)

    def test_run_requires_binding_before_model_or_output_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            out = Path(tmp) / "new"
            with self.assertRaisesRegex(ValueError, "missing device authorization"):
                large.main(["run", "--models", tmp, "--pins", tmp, "--out", str(out)])
            self.assertFalse(out.exists())

    def test_pins_require_full_shard_inventory_and_lowercase_digests(self):
        names = large.SHARDS | large.FRONTEND | {"config.json", large.INDEX}
        rows = {k: dict(bytes=1, sha256="a" * 64) for k in names}
        model = dict(files=rows, bytes=len(rows), name=large.MODEL, tensors=723, dtype="BF16", shards=30)
        large._pins(dict(large=model))
        for delta in (dict(shards=29), dict(bytes=0), dict(tensors=722), dict(dtype="FP16"),
                      dict(files=dict(rows, extra={})), dict(files=dict(rows, **{"config.json": dict(
                          bytes=1, sha256="x" * 64)}))):
            with self.assertRaises(ValueError):
                large._pins(dict(large=dict(model, **delta)))
        rows.pop(next(iter(large.SHARDS)))
        with self.assertRaises(ValueError):
            large._pins(dict(large=model))

    def test_three_forwards_include_only_consumed_embeddings(self):
        e = large._expected()
        self.assertEqual(e["payload_bytes"], 141107412992)
        self.assertEqual(e["transformer_bytes_per_forward"], 136902082560)
        self.assertEqual(e["total_request_h2d_bytes"], 410708377600)
        self.assertEqual(e["total_request_h2d_bytes"], e["prefill_h2d_bytes"] + 2 * e["decode_h2d_bytes"])
        self.assertEqual(e["transfer_slots_bytes"], 1792 * large.MIB)
        self.assertEqual(e["kv_bytes"], 45 * large.MIB)
        self.assertEqual(e["full_resident_layers"], 0)
        self.assertIsNone(e["physical_pcie_bytes"])

    def test_residency_is_only_an_upper_bound_after_reserves(self):
        estimate = large._residency_estimate(8903998748, 3983032320)
        self.assertTrue(estimate["estimate_only"])
        self.assertFalse(estimate["implemented_in_this_route"])
        self.assertEqual(estimate["nominal_max_additional_full_layers"], 24)
        self.assertEqual(estimate["saved_weight_h2d_bytes_per_forward"], 41070624768)
        self.assertLess(estimate["remaining_after_reserves_bytes"], estimate["layer_matrix_bytes"])
        self.assertGreaterEqual(estimate["remaining_after_reserves_bytes"], 0)
        self.assertEqual(estimate["current_resident_layers"], 0)


def contract_rows(tick):
    """Build in-memory parser inputs, independent of any device bindings."""
    sizes = large._expected()["unit_bytes"]
    entries = [dict(unit=f"layer_{layer:04d}.{op}", slot=i % 2, commands=1, payload_bytes=size,
                    events=large.EVENTS, shards=[("tensor", "region", 0, size, 0)])
               for layer in range(80) for i, (op, size) in enumerate(sizes.items())]
    row = dict(entries=entries, request_ids=[1], starts=[(0, 128, 129)[tick]],
               phase="decode" if tick else "prefill", device="cuda:0", store_mode="pinned_staging",
               resident_units=[], checked_physical_pcie=False, scope="streamed_transformer_units_only",
               commands=320, expected_units=320, actual_units=320, payload_bytes=136902082560)
    stats = dict(completed_work_items=tick+1, cumulative_completed_copy_payload_bytes=136902082560*(tick+1),
                 cumulative_completed_copy_commands=320*(tick+1), failed_or_quarantined=False, capture_errors=0,
                 owned_transfer_slots_live=0, unproved_transfer_slots=0)
    return row, stats, tick, 16384 if tick else 2097152


class TransferEvidence(unittest.TestCase):
    def test_each_step_reconciles(self):
        steps = [large._step(*contract_rows(i)) for i in range(3)]
        self.assertEqual(sum(s["completed_weight_h2d_bytes"] for s in steps), 410708377600)
        self.assertTrue(all(s["physical_pcie_bytes"] is None for s in steps))

    def test_reject_bad_counters_owners_fences_bytes_and_duplicates(self):
        row, stats, tick, emb = contract_rows(1)
        for delta in (dict(starts=[0]), dict(request_ids=[2]), dict(phase="prefill"), dict(device="cpu"),
                      dict(resident_units=["unit"]), dict(checked_physical_pcie=True), dict(actual_units=319)):
            with self.assertRaises(ValueError):
                large._step(dict(row, **delta), stats, tick, emb)
        for key in stats:
            with self.assertRaises(ValueError):
                large._step(row, dict(stats, **{key: 1}), tick, emb)
        for delta in (dict(slot=2), dict(unit="layer_0000.qkv"), dict(commands=2), dict(events=[]),
                      dict(payload_bytes=1), dict(shards=[])):
            bad, *_ = contract_rows(tick)
            bad["entries"][1].update(delta)
            with self.assertRaises(ValueError):
                large._step(bad, stats, tick, emb)
        with self.assertRaises(ValueError):
            large._step(row, stats, tick, 0)
