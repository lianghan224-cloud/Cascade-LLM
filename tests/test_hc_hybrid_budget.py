"""No-card exact unit, budget, and binding-forgery controls."""
import unittest
from layer_streaming.state_resources import BudgetGroup, StateSpec, StateCoordinator
from tests.test_qwen4_group_service import fixture, group

class TypedResourceEnvelope(unittest.TestCase):
    def test_pages_are_not_bytes_and_admission_is_joint(self):
        specs = (StateSpec("pages", per_unit=1, unit_tokens=4, unit="pages"),
                 StateSpec("history", per_unit=2), StateSpec("scratch", fixed=3))
        capacity = {"pages": 3, "history": 24, "scratch": 6}
        for name in ("pages", "missing"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "aggregate"):
                StateCoordinator(specs, capacity, groups=(BudgetGroup("host", (name,), 24),))
        with self.assertRaisesRegex(ValueError, "mix resource units"):
            StateCoordinator(specs + (StateSpec("pages", fixed=4),), capacity)
        g = BudgetGroup("host", ("history", "scratch"), 4 + 2*(5+4) + 2*3, shared=4)
        owner = StateCoordinator(specs, capacity, groups=(g,))
        a, b = owner.reserve(1, 5), owner.reserve(2, 4)
        self.assertEqual(owner.snapshot()["used"], {"pages": 3, "history": 18, "scratch": 6})
        owner.release(a); owner.release(b)
        self.assertFalse(any(owner.snapshot()["used"].values()))
        for cap,budget in ((dict(capacity,pages=2),g),
                (capacity,BudgetGroup("host",g.resources,g.limit-1,g.shared))):
            owner = StateCoordinator(specs, cap, groups=(budget,))
            a=owner.reserve(1,5); before=owner.snapshot()
            with self.assertRaises(BufferError):
                owner.reserve(2,4)
            self.assertEqual(owner.snapshot(),before)
            owner.release(a)

    def test_live_streaming_binding_refuses_changed_aggregate_before_reserve(self):
        config, weights=fixture()
        binding, scheduler = group(config, weights)
        original=binding.coordinator.groups
        try:
            binding.coordinator.groups=()
            with self.assertRaisesRegex(RuntimeError, "binding changed"):
                binding.check_contract()
            self.assertEqual(binding.coordinator.snapshot()["owners"], 0)
        finally:
            binding.coordinator.groups=original
            scheduler.close()

class DeclaredPrivateStateABI(unittest.TestCase):
    def test_exact_factory_identity_and_state_version_required(self):
        from layer_streaming.qualification import require_hybrid_service
        from layer_streaming.qwen4_group_binding import Qwen4GroupResearchSim
        fake = type(Qwen4GroupResearchSim.__name__, (), {"__module__":Qwen4GroupResearchSim.__module__})()
        with self.assertRaisesRegex(ValueError,"no registered"):
            require_hybrid_service(fake,fake,fake,mode="research")
        config,w=fixture()
        b,s=group(config,w)
        try:
            with self.assertRaisesRegex(ValueError,"no registered"):
                require_hybrid_service(b,b,object(),mode="research")
            for version in (True, 0, 2, "1"):
                b.state_layout_abi=version
                with self.assertRaisesRegex(ValueError,"ABI/version"):
                    require_hybrid_service(b,b,b,mode="research")
            del b.state_layout_abi
            specs=b.coordinator.specs
            try:
                b.coordinator.specs=tuple(reversed(specs))
                with self.assertRaisesRegex(ValueError,"kinds or units"):
                    require_hybrid_service(b,b,b,mode="research")
            finally: b.coordinator.specs=specs
            self.assertIsNone(require_hybrid_service(b,b,b,mode="research"))
            with self.assertRaisesRegex(ValueError,"no exact production"):
                require_hybrid_service(b,b,b,mode="production")
        finally:
            s.close()
