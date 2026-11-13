from dataclasses import dataclass
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from layer_streaming.moe import (
    ExpertCache,
    ExpertKey,
    ExpertResidencyManager,
    ExpertResidencyState,
    FrequencyAwareExpertPolicy,
    LRUExpertPolicy,
    MoEMemoryPlanner,
    UnifiedResidentWeightBudget,
)
from layer_streaming.moe.runtime import (
    ExpertDeviceArena, ExpertScheduler, ExpertTransferEngine,
)


class ResidencyTest(unittest.TestCase):
    def setUp(self):
        self.manager = ExpertResidencyManager()
        self.key = ExpertKey(2, 7)
        self.manager.register(self.key)

    def _ready(self):
        self.manager.mark_inflight(self.key)
        return self.manager.mark_ready(self.key, location="slot-1", ready_event="event")

    def test_acquire_release_pin_and_eviction_protection(self):
        self._ready()
        self.manager.acquire(self.key)
        self.assertEqual(self.manager.require(self.key).state, ExpertResidencyState.IN_USE)
        with self.assertRaisesRegex(RuntimeError, "protected"):
            self.manager.evict(self.key)
        self.manager.release(self.key)
        self.manager.pin(self.key)
        with self.assertRaisesRegex(RuntimeError, "protected"):
            self.manager.evict(self.key)
        self.manager.unpin(self.key)
        self.manager.evict(self.key)
        self.assertEqual(
            self.manager.require(self.key).state, ExpertResidencyState.CPU_RESIDENT
        )

    def test_inflight_failure_rolls_back(self):
        def fail(_record):
            raise OSError("copy submission failed")

        with self.assertRaisesRegex(OSError, "submission"):
            self.manager.ensure_resident(self.key, fail)
        record = self.manager.require(self.key)
        self.assertEqual(record.state, ExpertResidencyState.CPU_RESIDENT)
        self.assertIsNone(record.ready_event)

    def test_exception_lease_releases_and_close_requires_quiescence(self):
        self._ready()
        with self.assertRaisesRegex(RuntimeError, "body"):
            with self.manager.lease(self.key):
                raise RuntimeError("body")
        self.assertEqual(self.manager.stats()["use_count"], 0)
        self.manager.pin(self.key)
        with self.assertRaisesRegex(RuntimeError, "non-quiescent"):
            self.manager.close()
        self.manager.unpin(self.key)
        self.manager.close()
        self.assertTrue(self.manager.stats()["closed"])

    def test_reset_rejects_inflight_then_reaches_quiescence(self):
        self.manager.mark_inflight(self.key)
        self.assertFalse(self.manager.quiescent())
        with self.assertRaisesRegex(RuntimeError, "non-quiescent"):
            self.manager.reset()
        self.manager.rollback_inflight(self.key)
        self.manager.reset()
        self.assertTrue(self.manager.quiescent())


class ExpertCacheTest(unittest.TestCase):
    def setUp(self):
        self.manager = ExpertResidencyManager()
        self.keys = [ExpertKey(0, value) for value in range(6)]
        for key in self.keys:
            self.manager.register(key)

    def _cache(self, count, policy=None):
        return ExpertCache(
            self.manager,
            UnifiedResidentWeightBudget(
                total_bytes=100 + count * 10,
                fixed_resident_bytes=100,
            ),
            policy=policy,
        )

    def _load(self, cache, key):
        cache.reserve(key, 10)
        self.manager.mark_inflight(key)
        self.manager.mark_ready(key, location="gpu:" + str(key.expert_id), ready_event=object())
        cache.mark_ready(key, location="gpu:" + str(key.expert_id), ready_event=object())
        # A completed but unused cache entry is immediately evictable.
        self.manager.acquire(key)
        self.manager.release(key)

    def test_budget_one_forces_whole_expert_eviction(self):
        cache = self._cache(1)
        self._load(cache, self.keys[0])
        self._load(cache, self.keys[1])
        self.assertFalse(cache.contains(self.keys[0]))
        self.assertTrue(cache.contains(self.keys[1]))
        self.assertEqual(cache.stats()["evictions"], 1)
        self.assertEqual(cache.stats()["used_bytes"], 10)

    def test_budget_two_lru_alternating_and_repeated_hits(self):
        cache = self._cache(2)
        self._load(cache, self.keys[0])
        self._load(cache, self.keys[1])
        self.assertIsNotNone(cache.lookup(self.keys[0]))
        self._load(cache, self.keys[2])
        self.assertTrue(cache.contains(self.keys[0]))
        self.assertFalse(cache.contains(self.keys[1]))
        self.assertIsNone(cache.lookup(self.keys[3]))
        for _ in range(4):
            self.assertIsNotNone(cache.lookup(self.keys[0]))
        stats = cache.stats()
        self.assertEqual(stats["hits"], 5)
        self.assertEqual(stats["misses"], 1)
        self.assertAlmostEqual(stats["hit_rate"], 5 / 6)

    def test_pinned_inflight_and_in_use_entries_cannot_be_evicted(self):
        cache = self._cache(2)
        self._load(cache, self.keys[0])
        cache.reserve(self.keys[1], 10)
        self.manager.mark_inflight(self.keys[1])
        self.manager.pin(self.keys[0])
        with self.assertRaisesRegex(MemoryError, "no evictable"):
            cache.reserve(self.keys[2], 10)
        self.manager.unpin(self.keys[0])
        self.manager.rollback_inflight(self.keys[1])
        cache.rollback_reservation(self.keys[1])

    def test_hot_frequency_policy_retains_frequent_entry(self):
        cache = self._cache(2, FrequencyAwareExpertPolicy(frequency_weight=10.0))
        self._load(cache, self.keys[0])
        self._load(cache, self.keys[1])
        for _ in range(10):
            cache.lookup(self.keys[0])
        self._load(cache, self.keys[2])
        self.assertTrue(cache.contains(self.keys[0]))
        self.assertFalse(cache.contains(self.keys[1]))

    def test_budget_n_holds_all_and_oversize_fails(self):
        cache = self._cache(6, LRUExpertPolicy())
        for key in self.keys:
            self._load(cache, key)
        self.assertEqual(cache.stats()["entries"], 6)
        empty = self._cache(1)
        with self.assertRaisesRegex(MemoryError, "one Expert"):
            empty.reserve(self.keys[0], 11)

    def test_failed_reservation_does_not_partially_evict(self):
        cache = self._cache(3)
        for key in self.keys[:3]:
            self._load(cache, key)
        self.manager.pin(self.keys[1])
        self.manager.pin(self.keys[2])
        before = (dict(cache.entries), cache.stats().copy(), self.manager.stats())
        with self.assertRaisesRegex(MemoryError, "no evictable"):
            cache.reserve(self.keys[3], 20)
        self.assertEqual(dict(cache.entries), before[0])
        self.assertEqual(cache.stats(), before[1])
        self.assertEqual(self.manager.stats(), before[2])
        with self.assertRaisesRegex(ValueError, "already cached"):
            cache.reserve(self.keys[0], 10)

    def test_unfinished_use_event_prevents_slot_reuse(self):
        class Event:
            done = False

            def query(self):
                return self.done

        cache = self._cache(1)
        self._load(cache, self.keys[0])
        event = Event()
        cache.acquire(self.keys[0])
        cache.release(self.keys[0], event=event)
        with self.assertRaisesRegex(MemoryError, "no evictable"):
            cache.reserve(self.keys[1], 10)
        event.done = True
        cache.reserve(self.keys[1], 10)

    def test_fragmented_arena_preflight_keeps_directory_unchanged(self):
        cache = ExpertCache(self.manager, UnifiedResidentWeightBudget(40, 0))
        for key in self.keys[:3]:
            self._load(cache, key)
        arena = ExpertDeviceArena.__new__(ExpertDeviceArena)
        arena._allocations = {
            self.keys[0]: (0, 10), self.keys[1]: (10, 10),
            self.keys[2]: (20, 10),
        }
        arena._free = [(30, 10)]
        engine = ExpertTransferEngine.__new__(ExpertTransferEngine)
        engine.cache = cache
        engine.arena = arena
        before = (dict(cache.entries), cache.stats().copy(),
                  dict(arena._allocations), list(arena._free), self.manager.stats())
        with self.assertRaisesRegex(MemoryError, "fragmented"):
            engine._remove_for_space(self.keys[3], 15)
        self.assertEqual(dict(cache.entries), before[0])
        self.assertEqual(cache.stats(), before[1])
        self.assertEqual(arena._allocations, before[2])
        self.assertEqual(arena._free, before[3])
        self.assertEqual(self.manager.stats(), before[4])

    def test_schedule_pins_hits_before_submitting_misses(self):
        cache = self._cache(2)
        self._load(cache, self.keys[0])
        self._load(cache, self.keys[1])

        class Engine:
            def __init__(self, cache):
                self.cache = cache
                self._tickets = {}

            def submit(self, key, unit):
                self.cache.reserve(key, unit)
                return key

        scheduler = ExpertScheduler(Engine(cache), lambda _key: 10)
        schedule = scheduler.build_schedule(0, (0, 2))
        self.assertTrue(cache.contains(self.keys[0]))
        self.assertFalse(cache.contains(self.keys[1]))
        self.assertEqual(self.manager.require(self.keys[0]).pin_count, 1)
        self.manager.unpin(self.keys[0])
        self.manager.mark_inflight(self.keys[2])
        self.manager.rollback_inflight(self.keys[2])
        cache.rollback_reservation(self.keys[2])
        self.assertEqual(schedule.resident_keys, (self.keys[0],))

    def test_repeated_inflight_miss_reuses_ticket(self):
        cache = self._cache(1)
        cache.reserve(self.keys[0], 10)
        self.manager.mark_inflight(self.keys[0])
        ticket = object()
        engine = ExpertTransferEngine.__new__(ExpertTransferEngine)
        engine._closed = False
        engine._tickets = {self.keys[0]: ticket}
        engine.cache = cache
        self.assertIs(engine.submit(self.keys[0], None), ticket)
        scheduler = ExpertScheduler(engine, lambda _key: None)
        schedule = scheduler.build_schedule(0, (0, 0))
        self.assertEqual(schedule.tickets, (ticket,))
        self.manager.rollback_inflight(self.keys[0])
        cache.rollback_reservation(self.keys[0])

    def test_single_cache_slot_advances_misses_after_use_event(self):
        cache = self._cache(1)
        events = []

        class Event:
            done = False

            def record(self, stream):
                return None

            def query(self):
                return self.done

            def synchronize(self):
                events.append("wait")
                self.done = True

        class Engine:
            profile = False
            compute_stream = object()
            _compute_timing_pairs = []

            def __init__(self):
                self.cache = cache
                self._tickets = {}

            def submit(self, key, unit):
                cache.reserve(key, unit.transfer_bytes)
                cache.residency.mark_inflight(key)
                ticket = SimpleNamespace(key=key, unit=unit, ready_event=Event())
                self._tickets[key] = ticket
                events.append(("submit", key))
                return ticket

            def activate(self, ticket):
                cache.residency.mark_ready(ticket.key, location="slot")
                cache.mark_ready(ticket.key, location="slot")
                self._tickets.pop(ticket.key)
                return "slot"

        engine = Engine()
        scheduler = ExpertScheduler(
            engine, lambda key: SimpleNamespace(transfer_bytes=10)
        )
        schedule = scheduler.build_schedule(0, (0, 1))
        self.assertEqual(len(schedule.tickets), 1)
        with patch("torch.cuda.stream", side_effect=lambda stream: nullcontext()), patch(
            "torch.cuda.Event", side_effect=lambda **kwargs: Event()
        ):
            results = scheduler.execute(schedule, lambda key, views: key.expert_id)
        self.assertEqual(results, {self.keys[0]: 0, self.keys[1]: 1})
        self.assertEqual(events, [
            ("submit", self.keys[0]), "wait", ("submit", self.keys[1]),
        ])
        self.assertEqual(cache.stats()["used_bytes"], 10)


@dataclass
class _Estimate:
    resident_parameters_bytes: int = 100
    estimated_gpu_peak_bytes: int = 1000
    gpu_weight_budget_bytes: int = 180

    def as_dict(self):
        return dict(self.__dict__)


class _DensePlanner:
    def estimate(self):
        return _Estimate()


class MoEMemoryPlannerTest(unittest.TestCase):
    def test_zero_cache_keeps_one_temporary_slot_in_separate_budget(self):
        result = MoEMemoryPlanner(
            _DensePlanner(), 120, 0, temporary_expert_slot_bytes=20
        ).estimate()
        self.assertEqual(result.expert_cache_bytes, 0)
        self.assertEqual(result.temporary_expert_slot_bytes, 20)
        self.assertEqual(result.estimated_gpu_peak_bytes, 1020)
        self.assertEqual(result.gpu_weight_budget_bytes, 200)
        self.assertEqual(
            UnifiedResidentWeightBudget(120, 100, 20).expert_capacity_bytes, 0
        )
        with self.assertRaisesRegex(ValueError, "temporary slots exceed"):
            UnifiedResidentWeightBudget(119, 100, 20)

    def test_cache_is_added_to_existing_peak_and_weight_budget(self):
        result = MoEMemoryPlanner(_DensePlanner(), 300, 150, 20).estimate()
        self.assertEqual(result.estimated_gpu_peak_bytes, 1170)
        self.assertEqual(result.gpu_weight_budget_bytes, 330)
        self.assertEqual(result.fixed_resident_weight_bytes, 100)

    def test_expert_cache_cannot_escape_unified_budget(self):
        with self.assertRaisesRegex(MemoryError, "gpu-resident-weight-budget"):
            MoEMemoryPlanner(_DensePlanner(), 200, 101).estimate()


if __name__ == "__main__":
    unittest.main()
