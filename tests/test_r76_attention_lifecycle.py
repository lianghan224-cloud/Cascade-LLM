"""Coordinates are validated before a rollback can disturb a legal KV transaction."""
from enum import IntEnum
import unittest

import torch

from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.allocator import decide_admission, pages_for_tokens


def runtime():
    return PagedKVRuntime(layer_count=2, num_query_heads=2, num_kv_heads=1, head_dim=8,
                          page_count=2, page_size=16, device="cpu", allow_reference=True)


def append(kv, state, n, layer):
    vector = torch.full((n, 1, 8), layer + 1, dtype=torch.bfloat16)
    kv.append((state,), layer, vector, -vector, (n,))


class LifecycleCoordinatesTest(unittest.TestCase):
    def test_invalid_rollback_preserves_in_flight_append(self):
        # New page allocated but only the first layer has written it.
        for reason in ("same_version", "float_version", "typed_version", "bad_length", "future"):
            with self.subTest(reason=reason), runtime() as kv:
                state = kv.create_request(17)
                for layer in (0, 1):
                    append(kv, state, 16, layer)
                append(kv, state, 1, 0)
                transaction = state.pending_append
                self.assertEqual(transaction.completed_layers, {0})
                frozen = state.as_dict()
                version = state.version
                length, target = {"same_version": (16, version), "float_version": (16, version + 1.5),
                                  "typed_version": (16, str(version + 1)), "bad_length": (15.5, None),
                                  "future": (17, None)}[reason]
                with self.assertRaises(ValueError):
                    kv.rollback(state, length, target)
                self.assertIs(state.pending_append, transaction)
                self.assertEqual(state.as_dict(), frozen)
                self.assertEqual(state.layer_lengths, [17, 16])
                append(kv, state, 1, 1)
                self.assertEqual((state.sequence_length, state.version), (17, version + 1))
                kv.release(state)
                self.assertEqual(kv.page_pool.free_pages, 2)

    def test_committed_rollback_coordinates(self):
        for bad in (True, 1.5, 1., "1", torch.tensor(1)):
            with self.subTest(bad=bad), runtime() as kv:
                state = kv.create_request(17)
                for layer in (0, 1):
                    append(kv, state, 17, layer)
                frozen = state.as_dict()
                with self.assertRaises(ValueError):
                    kv.rollback(state, bad)
                self.assertEqual(state.as_dict(), frozen)
                kv.release(state)

    def test_valid_rollback_and_new_append(self):
        class Cut(IntEnum):
            BOUNDARY = 16
        with runtime() as kv:
            state = kv.create_request(17)
            for layer in (0, 1):
                append(kv, state, 16, layer)
            version = state.version + 3
            append(kv, state, 1, 0)
            kv.rollback(state, Cut.BOUNDARY, version)
            self.assertEqual((state.sequence_length, state.version, kv.page_pool.free_pages), (16, version, 1))
            self.assertIsNone(state.pending_append)
            for layer in (0, 1):
                append(kv, state, 1, layer)
            self.assertEqual((state.sequence_length, state.version, kv.page_pool.free_pages), (17, version+1, 0))
            kv.commit_speculative(state, 15, 0)
            self.assertEqual((state.sequence_length, state.tail_valid_tokens, kv.page_pool.free_pages), (15, 15, 1))
            kv.rollback(state, 0)
            self.assertEqual((state.sequence_length, state.tail_valid_tokens, kv.page_pool.free_pages), (0, 0, 2))
            kv.release(state)

    def test_capacity_and_admission_agree(self):
        with runtime() as kv:
            self.assertIsNone(kv.capacity()["requested_pages"])
            for n in (0, 15, 16, 17, 31, 32, 33):
                with self.subTest(n=n):
                    decision = decide_admission(n, 16, 2)
                    capacity = kv.capacity(n)
                    self.assertEqual((capacity["requested_pages"], decision.required_pages), ((n+15)//16,)*2)
                    self.assertEqual((capacity["admissible"], decision.admitted), (n<=32,)*2)
            for n in (True, 16.5, 16., "16", torch.tensor(16), -1):
                with self.subTest(n=n), self.assertRaises(ValueError):
                    kv.capacity(n)
            for delta in (-1, 0, 1):
                pages = 1 << 50  # Metadata only. Float division rounds away the final token.
                length = pages * 16 + delta
                with self.subTest(delta=delta):
                    self.assertEqual(pages_for_tokens(length, 16), pages + (delta>0))
                    self.assertEqual(decide_admission(length, 16, pages).admitted, delta<=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
