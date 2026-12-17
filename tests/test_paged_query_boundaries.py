"""CPU regressions for per-request position and ownership boundaries."""
import unittest
from unittest.mock import patch

import torch

from layer_streaming.kv.errors import KVLifecycleError
from tests import test_active_tier_runtime as fixtures


class BatchBoundaryTest(unittest.TestCase):
    def make(self, tiered=False):
        f = fixtures.ActiveTierRuntimeTest()
        r = f.make_runtime(tiered=tiered, experimental_dense=tiered)
        self.addCleanup(r.close)
        s = r.create_request(16)
        for layer in range(f.layers):
            k, v = f.payload(layer, 0, 6)
            r.append((s,), layer, k, v, (6,))
        return r, s, f.query(0, 5)

    def reject(self, r, s, q, positions):
        before = tuple(s.layer_lengths), tuple(s.block_table.handles)
        calls = r._metrics.attention_calls
        with patch.object(r.selection, "select",
                          side_effect=AssertionError("selection reached")) as select:
            with self.assertRaises((ValueError, TypeError, KVLifecycleError)):
                r.attend((s,), 0, q, (1,), query_positions=positions, phase="decode")
            select.assert_not_called()
        self.assertEqual(before, (tuple(s.layer_lengths), tuple(s.block_table.handles)))
        self.assertEqual(calls, r._metrics.attention_calls)

    def reject_append(self, r, states, lengths):
        def snapshot():
            return (r._metrics.append_calls, r._metrics.append_tokens,
                    r.page_pool.allocated_pages,
                    [(s.as_dict(), tuple(s.layer_lengths), s.pending_append)
                     for s in states])

        k, v = fixtures.ActiveTierRuntimeTest().payload(0, 6, len(states))
        before = snapshot()
        with patch.object(r.ownership, "begin_append",
                          side_effect=AssertionError("transaction reached")) as begin:
            with self.assertRaises((TypeError, ValueError, KVLifecycleError)):
                r.append(states, 0, k, v, lengths)
            begin.assert_not_called()
        self.assertEqual(snapshot(), before)

    def test_append_rejects_coercion_before_transaction(self):
        r, s, _ = self.make()
        for item in (True, 1.0, "1", torch.tensor(1)):
            with self.subTest(item=item):
                self.reject_append(r, (s,), (item,))

    def test_append_rejects_foreign_before_first_transaction(self):
        r, own, _ = self.make()
        other, foreign, _ = self.make()
        self.assertEqual(own.request_id, foreign.request_id)
        self.reject_append(r, (foreign,), (1,))
        second = other.create_request(16)
        self.reject_append(r, (own, second), (1, 1))
        self.assertTrue(other.request_table.owns(foreign))
        self.assertTrue(other.request_table.owns(second))

    def test_append_single_use_lengths_commit(self):
        r, s, _ = self.make()
        f = fixtures.ActiveTierRuntimeTest()
        for layer in range(f.layers):
            k, v = f.payload(layer, 6, 1)
            r.append((s,), layer, k, v, (n for n in [1]))
        self.assertEqual(s.sequence_length, 7)
        self.assertEqual(tuple(s.layer_lengths), (7,) * f.layers)
        self.assertIsNone(s.pending_append)

    def test_bad_positions(self):
        for tiered in (False, True):
            r, s, q = self.make(tiered)
            for value in (-1, 6, 0.5, True, "5", torch.tensor([0.5])):
                with self.subTest(tiered=tiered, value=value):
                    item = value if isinstance(value, torch.Tensor) else [value]
                    self.reject(r, s, q, (item,))

    def test_ragged_positions_use_each_populated_length(self):
        r, s, q = self.make()
        t = r.create_request(16)
        k, v = fixtures.ActiveTierRuntimeTest().payload(0, 0, 2)
        r.append((t,), 0, k, v, (2,))
        valid = r.prepare_batch((s, t), (1, 1), 0, query_positions=([5], [1]))
        self.assertEqual(valid.query_positions.tolist(), [5, 1])
        with self.assertRaises((ValueError, KVLifecycleError)):
            r.prepare_batch((s, t), (1, 1), 0, query_positions=([5], [2]))

    def test_foreign_request_cannot_select_local_pages(self):
        r, own, q = self.make()
        other, foreign, _ = self.make()
        self.assertTrue(other.request_table.owns(foreign))
        self.assertFalse(r.request_table.owns(foreign))
        self.reject(r, foreign, q, None)
        self.assertTrue(r.request_table.owns(own))

    def test_legal_q1_matches_inferred_position(self):
        for tiered in (False, True):
            r, s, q = self.make(tiered)
            implicit = r.attend((s,), 0, q, (1,), phase="decode")
            positions = iter((torch.tensor([5], dtype=torch.int64),))
            explicit = r.attend((s,), 0, q, (1,), phase="decode",
                                query_positions=positions)
            torch.testing.assert_close(explicit.output, implicit.output,
                                       rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
