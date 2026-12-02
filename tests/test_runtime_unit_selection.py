"""Per-layer streaming selections reject unknown or repeated transfer units."""

from types import SimpleNamespace
import unittest

from layer_streaming.mixed_runtime import MixedDtypeRuntime


class RuntimeUnitSelectionTest(unittest.TestCase):
    def test_selection_validates_before_any_cuda_work(self):
        unit = SimpleNamespace(unit_id="attention-0")
        runtime = object.__new__(MixedDtypeRuntime)
        runtime._closed = False
        runtime.plan = SimpleNamespace(units=(unit,))
        runtime.resident_units = ()
        runtime.streamed_units = ()
        state = object()
        self.assertIs(runtime.run_units(lambda *_: None, state, units=()), state)
        with self.assertRaisesRegex(ValueError, "unique planned units"):
            runtime.run_units(lambda *_: None, state, units=(unit, unit))
        with self.assertRaisesRegex(ValueError, "unique planned units"):
            runtime.run_units(lambda *_: None, state,
                        units=(SimpleNamespace(unit_id="expert-1"),))


if __name__ == "__main__":
    unittest.main()
