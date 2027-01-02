"""Only validated page counts enter budget, reservation and pool ownership."""
import unittest
from enum import IntEnum
from unittest.mock import patch

import torch

from layer_streaming.adapter import ModelGeometry
from layer_streaming.memory import MemoryPlanner
from layer_streaming.kv import KVPagePoolV1, PagedKVRuntime
from layer_streaming.kv.allocator import decide_admission


class Nonnegative(IntEnum):
    ZERO = 0
    ONE = 1
    TWO = 2


def pool(count=2, reserved=1):
    return KVPagePoolV1(count, "gpu", "bf16", reserved_free_pages=reserved)


def runtime(reserved):
    return PagedKVRuntime(1, 2, 1, 8, 2, page_size=16, reserved_free_pages=reserved,
                          device="cpu", allow_reference=True)


def plan(reserved):
    geometry = ModelGeometry("fixture", "llama", 16, 32, 1, 2, 1, 8, 32, 64)
    return MemoryPlanner(None, geometry, max_context=32, kv_reserved_free_pages=reserved)


class PageReserveContract(unittest.TestCase):
    def test_invalid_page_counts_before_transfer(self):
        for invalid in (True, 1.5, 1., "1", torch.tensor(1)):
            for field, probe in (
                ("free", lambda: decide_admission(1, 16, invalid)),
                ("reserved", lambda: decide_admission(1, 16, 2, invalid)),
                ("pool_size", lambda: pool(invalid, 0)),
                ("pool_reserve", lambda: pool(2, invalid)),
                ("count", lambda: pool().can_allocate(invalid)),
                ("plan", lambda: plan(invalid)),
            ):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    probe()
            with self.subTest(field="runtime", invalid=invalid), self.assertRaises(ValueError):
                with runtime(invalid):
                    pass

    def test_bad_reservation_precedes_store_allocation(self):
        for value in (-1, 2, 3, 1.5):
            with self.subTest(value=value), patch("layer_streaming.kv.runtime.GPUKVStore",
                                                 side_effect=AssertionError("store entered")):
                with self.assertRaises(ValueError):
                    runtime(value)

    def test_untrusted_flags_do_not_spend_reserved_pages(self):
        for invalid in (1, "false", None, torch.tensor(True)):
            with self.subTest(invalid=invalid):
                p = pool()
                p.allocate()
                with self.assertRaises(ValueError):
                    p.allocate(include_reserve=invalid)
                self.assertEqual(p.free_pages, 1)
                self.assertFalse(p.can_allocate(1))
                self.assertTrue(p.can_allocate(1, include_reserve=True))

    def test_overcommit_and_zero_reserve(self):
        for free, reserve, expected in ((-1, 0, False), (1, 2, False), (1, 1, False),
                                        (1, 0, True), (2, 1, True), (0, 0, False)):
            with self.subTest(free=free, reserve=reserve):
                decision = decide_admission(16, 16, free, reserve)
                self.assertIs(decision.admitted, expected)
                self.assertEqual(decision.available_pages, max(0, free-reserve))
                self.assertEqual(decision.reserved_pages, reserve)
                self.assertEqual(decision.reason, None if expected else "insufficient_free_pages")
        with self.subTest(reserve=-1), self.assertRaises(ValueError):
            decide_admission(1, 16, 0, -1)

    def test_integer_subtypes_and_exact_boundary(self):
        p = pool(Nonnegative.TWO, Nonnegative.ONE)
        self.assertTrue(p.can_allocate(Nonnegative.ONE))
        self.assertFalse(p.can_allocate(Nonnegative.TWO))
        p.allocate()
        self.assertFalse(p.can_allocate(Nonnegative.ONE))
        p.allocate(include_reserve=True)
        self.assertEqual(p.free_pages, 0)
        self.assertTrue(decide_admission(16, 16, Nonnegative.TWO, Nonnegative.ONE).admitted)
        self.assertEqual(plan(Nonnegative.ONE).kv_reserved_free_pages, 1)
        with runtime(Nonnegative.ONE) as kv:
            self.assertTrue(kv.capacity(16)["admissible"])
            self.assertFalse(kv.capacity(17)["admissible"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
