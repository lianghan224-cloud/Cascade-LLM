"""Reject stale parent IDs while retaining legitimate branch commits."""
import unittest
from unittest.mock import patch

from layer_streaming.kv.errors import KVLifecycleError
from tests import test_active_tier_runtime as fixtures


class StaleParentTest(unittest.TestCase):
    def make(self):
        f = fixtures.ActiveTierRuntimeTest()
        runtime = f.make_runtime(tiered=False)
        self.addCleanup(runtime.close)
        parent = runtime.create_request(16)
        for layer in range(f.layers):
            k, v = f.payload(layer, 0, 6)
            runtime.append((parent,), layer, k, v, (6,))
        return runtime, parent, runtime.fork(parent)

    def test_reused_parent_id_rejected_before_drain(self):
        r, parent, child = self.make()
        old_id = parent.request_id
        r.release(parent)
        replacement = r.create_request(16, request_id=old_id)
        self.assertEqual(replacement.request_id, child.parent_request_id)
        self.assertIsNot(replacement, parent)
        self.assertTrue(r.request_table.owns(child))
        self.assertTrue(r.request_table.owns(replacement))

        def snapshot():
            return (r.page_pool.allocated_pages, len(r.request_table),
                    [(s.as_dict(), tuple(s.block_table.handles),
                      tuple(s.layer_lengths), r.request_table.owns(s))
                     for s in (child, replacement)])

        before = snapshot()
        with patch.object(r.ownership, "drain_handles",
                          side_effect=AssertionError("drain reached")) as drain:
            with self.assertRaises(KVLifecycleError):
                r.commit_branch(replacement, child)
            drain.assert_not_called()
        self.assertEqual(snapshot(), before)

    def test_reset_child_detaches_before_drain(self):
        r, parent, child = self.make()
        f = fixtures.ActiveTierRuntimeTest()

        def logical():
            return (parent.sequence_length, parent.tail_valid_tokens,
                    tuple(parent.layer_lengths), parent.version,
                    parent.block_table.version, tuple(parent.block_table.handles),
                    r.request_table.owns(parent))

        before = logical()
        r.reset(child)
        self.assertEqual(logical(), before)
        self.assertEqual(child.sequence_length, 0)
        for length in (0, 3):
            if length:
                for layer in range(f.layers):
                    k, v = f.payload(layer, 0, length)
                    r.append((child,), layer, k, v, (length,))
            self.assertEqual(logical(), before)
            before_commit = parent.as_dict()
            with patch.object(r.ownership, "drain_handles",
                              side_effect=AssertionError("drain reached")) as drain:
                with self.assertRaises(KVLifecycleError):
                    r.commit_branch(parent, child)
                drain.assert_not_called()
            self.assertEqual(parent.as_dict(), before_commit)
            self.assertEqual(logical(), before)
            self.assertTrue(r.request_table.owns(child))
            self.assertEqual(child.sequence_length, length)
        r.discard_branch(child)
        self.assertFalse(r.request_table.owns(child))
        self.assertEqual(logical(), before)
        r.release(parent)
        self.assertEqual(r.page_pool.allocated_pages, 0)

    def test_legal_commit(self):
        r, parent, child = self.make()
        handles = tuple(child.block_table.handles)
        self.assertIs(r.commit_branch(parent, child), parent)
        self.assertTrue(r.request_table.owns(parent))
        self.assertFalse(r.request_table.owns(child))
        self.assertEqual(parent.sequence_length, 6)
        self.assertEqual(tuple(parent.block_table.handles), handles)
        r.release(parent)
        self.assertEqual(r.page_pool.allocated_pages, 0)


if __name__ == "__main__":
    unittest.main()
