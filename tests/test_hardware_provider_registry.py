import unittest

from layer_streaming.hardware import (
    ProviderCapability,
    ProviderRegistry,
    default_provider_registry,
)


class HardwareProviderRegistryTest(unittest.TestCase):
    def test_default_status_boundary(self):
        providers = {
            item.provider_name: item
            for item in default_provider_registry().list_providers()
        }
        self.assertEqual(
            providers["cutlass_w8a16_sm86_abi2"].historical_qualification_status,
            "performance_qualified",
        )
        self.assertEqual(providers["cutlass_w8a16_sm86_abi2"].qualification_status, "declared")
        for architecture in ("sm80", "sm89", "sm90"):
            self.assertEqual(
                providers[
                    "cutlass_w8a16_{}_abi1".format(architecture)
                ].qualification_status,
                "declared",
            )

    def test_generic_geometry_matches_launch_envelope(self):
        from types import SimpleNamespace
        from layer_streaming.providers.generic_cuda.paged_attention import (
            GenericCUDAPagedAttentionBackend, GenericCUDAPagedKVKernelBackend,
        )
        from layer_streaming.kv.errors import KVProviderError
        attention = GenericCUDAPagedAttentionBackend()
        append = GenericCUDAPagedKVKernelBackend()
        cap = attention.capability()
        self.assertEqual(cap.head_dims, append.capability().head_dims)
        for dim in (0, 1, 32, 64, 80, 128, 255, 256, 257):
            request = SimpleNamespace(
                head_dim=dim, kv_dtype="bf16", page_size=16,
                num_query_heads=4, num_kv_heads=2,
                batch_view=SimpleNamespace(batch_size=3, max_query_length=1),
            )
            with self.subTest(dim=dim):
                reason = cap.unsupported_reason(request, "sm89", "decode")
                if 1 <= dim <= 256:
                    self.assertIsNone(reason)
                    self.assertGreaterEqual(attention._threads(dim), dim)
                else:
                    self.assertIn("head dim", reason)
                    with self.assertRaises(KVProviderError):
                        attention._threads(dim)
        self.assertEqual(cap.qualification_status, "compiled")

    def test_sm86_attention_does_not_claim_production(self):
        from layer_streaming.providers.sm86.paged_attention import SM86PagedAttentionBackend
        self.assertEqual(SM86PagedAttentionBackend().capability().qualification_status,
                         "compiled")

    def test_duplicate_and_conflict_are_rejected(self):
        registry = ProviderRegistry()
        capability = ProviderCapability(
            provider_name="test_provider",
            provider_version="1",
            provider_abi=1,
            supported_architectures=("sm89",),
            supported_weight_formats=("int8",),
            supported_activation_dtypes=("bf16",),
            supported_scale_dtypes=("bf16",),
            supported_group_sizes=(),
            supported_phases=("decode",),
            min_m=1,
            max_m=1,
            alignment_m=1,
            alignment_n=1,
            alignment_k=1,
            requires_preprocessed_layout=False,
            physical_layout_names=("row_major",),
            workspace_policy="none",
            qualification_status="declared",
            backend_name="test_backend",
        )
        registry.register(capability)
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(capability)

    def test_invalid_status_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "qualification status"):
            ProviderCapability(
                provider_name="bad",
                provider_version="1",
                provider_abi=1,
                supported_architectures=("sm89",),
                supported_weight_formats=("int8",),
                supported_activation_dtypes=("bf16",),
                supported_scale_dtypes=("bf16",),
                supported_group_sizes=(),
                supported_phases=("decode",),
                min_m=1,
                max_m=1,
                alignment_m=1,
                alignment_n=1,
                alignment_k=1,
                requires_preprocessed_layout=False,
                physical_layout_names=("row_major",),
                workspace_policy="none",
                qualification_status="unqualified",
                backend_name="bad",
            )


if __name__ == "__main__":
    unittest.main()
