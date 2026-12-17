"""Foreign KV requests must not access local transactions or tier metadata."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

from layer_streaming.kv.errors import KVLifecycleError
from tests import test_active_tier_runtime as fixtures


class ForeignLifecycleTest(unittest.TestCase):
    def make(self, tiered=False):
        f = fixtures.ActiveTierRuntimeTest()
        r = f.make_runtime(tiered=tiered)
        self.addCleanup(r.close)
        s = r.create_request(16)
        for layer in range(f.layers):
            k, v = f.payload(layer, 0, 6)
            r.append((s,), layer, k, v, (6,))
        return r, s

    def pair(self, tiered=False):
        r, local = self.make(tiered)
        other, foreign = self.make(tiered)
        self.assertEqual(local.request_id, foreign.request_id)
        self.assertTrue(other.request_table.owns(foreign))
        self.assertFalse(r.request_table.owns(foreign))
        self.pairs = [(r, local), (other, foreign)]
        return r, local, other, foreign

    def reject(self, op, args, *guards):
        def snapshot():
            return [(r.request_table.owns(s), len(r.request_table),
                     r.page_pool.allocated_pages, r._metrics.release_count,
                     s.as_dict(), tuple(s.layer_lengths), s.pending_append)
                    for r, s in self.pairs]

        before = snapshot()
        with ExitStack() as stack:
            spies = [stack.enter_context(patch.object(
                owner, name, side_effect=AssertionError(name + " reached")))
                for owner, name in guards]
            with self.assertRaises(KVLifecycleError):
                op(*args)
            for spy in spies:
                spy.assert_not_called()
        self.assertEqual(before, snapshot())

    def test_foreign_ownership_operations(self):
        r, _, _, s = self.pair()
        for name, extra in (("commit", ()), ("abort_append", ()),
                            ("rollback", (3,)), ("fork", ()), ("reset", ())):
            with self.subTest(operation=name):
                self.reject(getattr(r, name), (s,) + extra, (r.ownership, name))
        self.reject(r.release, (s,), (r.ownership, "drain_handles"),
                    (r.page_pool, "release"))

    def test_foreign_reuse_never_reaches_provider(self):
        r, _, _, s = self.pair()
        with self.subTest(operation="session_fork"):
            self.reject(r.session_fork, (s,), (r.reuse, "fork"))
        with self.subTest(operation="register_prefix"):
            self.reject(r.register_prefix, (s, tuple(range(6))),
                        (r.reuse, "register_prefix"))

    def test_commit_branch_checks_both_identities(self):
        r, local, other, foreign = self.pair()
        own_child, foreign_child = r.fork(local), other.fork(foreign)
        self.pairs.extend(((r, own_child), (other, foreign_child)))
        for parent, branch in ((foreign, own_child), (local, foreign_child)):
            with self.subTest(foreign_parent=parent is foreign):
                self.reject(r.commit_branch, (parent, branch),
                            (r.ownership, "commit_branch"))

    def test_active_tier_foreign_rejected_before_tier_changes(self):
        r, _, _, s = self.pair(tiered=True)
        for name in ("abort_append", "release", "reset"):
            tier = ("_tier_abort_append" if name == "abort_append"
                    else "_tier_unregister_state")
            with self.subTest(operation=name):
                self.reject(getattr(r, name), (s,), (r, tier), (r.ownership, name))

    def test_local_release_idempotent_with_reused_id(self):
        for tiered in (False, True):
            with self.subTest(tiered=tiered):
                r, s = self.make(tiered)
                r.release(s)
                count = r._metrics.release_count
                replacement = r.create_request(16, request_id=s.request_id)
                r.release(s)
                self.assertTrue(r.request_table.owns(replacement))
                self.assertEqual(r._metrics.release_count, count)


if __name__ == "__main__":
    unittest.main()
