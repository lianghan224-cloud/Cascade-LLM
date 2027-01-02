import unittest
from unittest import mock

from layer_streaming.hardware import (
    HardwareDetector,
    HardwareProfile,
    RuntimeFeatureProfile,
    architecture_for_compute_capability,
    fake_hardware_profile,
)


class HardwareProfileTest(unittest.TestCase):
    def test_known_and_unknown_architecture_mapping(self):
        for major, minor, expected in (
            (7, 5, "sm75"),
            (8, 0, "sm80"),
            (8, 6, "sm86"),
            (8, 9, "sm89"),
            (9, 0, "sm90"),
            (9, 1, "unknown"),
        ):
            self.assertEqual(
                architecture_for_compute_capability(major, minor), expected
            )

    def test_profiles_round_trip(self):
        profile = fake_hardware_profile("sm89", 24 * 1024 ** 3)
        self.assertEqual(
            HardwareProfile.from_dict(profile.as_dict()), profile
        )
        runtime = RuntimeFeatureProfile(
            cuda_available=True,
            cuda_graph_available=True,
            pinned_memory_available=True,
            cutlass_extension_loaded=False,
            provider_abi_versions=(1, 2),
            compiled_architectures=("sm86", "sm89"),
            deterministic_mode=False,
        )
        self.assertEqual(
            RuntimeFeatureProfile.from_dict(runtime.as_dict()), runtime
        )

    def test_detector_keeps_loaded_identity_separate_from_metadata(self):
        from types import SimpleNamespace
        from layer_streaming.hardware.detector import _registered_provider_runtime
        impostor = SimpleNamespace(
            provider_name="fake_cutlass", provider_version=2, name="other",
            info=SimpleNamespace(supported_gpu_architectures=("sm89",)),
        )
        actual = SimpleNamespace(
            provider_name="cutlass_sm86_w8a16", provider_version=2,
            name="fused_w8a16",
            info=SimpleNamespace(supported_gpu_architectures=("sm86",)),
            loaded_provider_bindings=lambda: (
                ("cutlass_w8a16_sm86_abi2", "fused_w8a16", 2, "sm86"),
            ),
        )
        with mock.patch("layer_streaming.backends.default_backend_registry",
                        return_value={"fake":impostor}), mock.patch(
                            "pathlib.Path.glob", return_value=()):
            loaded, abis, sms, bindings = _registered_provider_runtime()
            self.assertFalse(loaded)
            self.assertEqual(bindings, ())
        with mock.patch("layer_streaming.backends.default_backend_registry",
                        return_value={"fake":impostor, "fused_w8a16":actual}), mock.patch(
                            "pathlib.Path.glob", return_value=()):
            loaded, abis, sms, bindings = _registered_provider_runtime()
            self.assertTrue(loaded)
            self.assertEqual(abis, (2,))
            self.assertEqual(sms, ("sm86","sm89"))
            self.assertEqual(bindings,
                (("cutlass_w8a16_sm86_abi2","fused_w8a16",2,"sm86"),))

    def test_detector_does_not_cache_mutable_provider_registry(self):
        binding = ("cutlass_w8a16_sm86_abi2","fused_w8a16",2,"sm86")
        with mock.patch("torch.cuda.is_available", return_value=False), mock.patch(
            "layer_streaming.hardware.detector._registered_provider_runtime",
            side_effect=[(True,(2,),("sm86",),(binding,)), (False,(),(),())]
        ):
            detector = HardwareDetector()
            _, first = detector.detect(0, refresh=True)
            _, second = detector.detect(0)
            self.assertEqual(first.loaded_provider_bindings,(binding,))
            self.assertEqual(second.loaded_provider_bindings,())

    def test_detector_returns_unknown_without_cuda(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            hardware, runtime = HardwareDetector().detect(0, refresh=True)
        self.assertEqual(hardware.architecture, "unknown")
        self.assertFalse(runtime.cuda_available)


if __name__ == "__main__":
    unittest.main()
