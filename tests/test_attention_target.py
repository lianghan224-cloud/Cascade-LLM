"""No CUDA use. These contracts grant no hardware or numerical qualification."""
from dataclasses import FrozenInstanceError
from unittest import TestCase, mock
from types import SimpleNamespace
from layer_streaming.attention_target import AttentionTarget, PAGED_SMS
from tools import qualify_generic_decode as entry


class TargetIdentity(TestCase):
    def test_defaults_and_supported_pairs(self):
        self.assertEqual(AttentionTarget().sm, "sm86")
        for name, pair in zip(("sm80", "sm86", "sm89", "sm90"), ((8,0),(8,6),(8,9),(9,0))):
            self.assertIn(name, PAGED_SMS)
            self.assertTrue(AttentionTarget(name).matches(pair))

    def test_malformed_or_unsupported(self):
        for name in ("sm75", "sm100", None, "sm089", 89, "auto", "sm8x"):
            with self.assertRaises(ValueError):
                AttentionTarget(name)
        for pair in ([8,9.0], [8,"9"], [8,9,0], None, "89", [8,6]):
            self.assertFalse(AttentionTarget("sm89").matches(pair))

    def test_target_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            AttentionTarget().sm = "sm89"

    def test_legacy_capture_cannot_be_relabelled(self):
        AttentionTarget().check_capture({"sm":[8,6]})
        for meta in ({"sm":[8,9]}, {"sm":[8,6],"target_sm":"sm89"},
                     {"sm":[8,9],"target_sm":"sm86"}):
            with self.assertRaises(ValueError):
                AttentionTarget("sm89").check_capture(meta)

    def test_identity_includes_hardware_runtime_and_source(self):
        target = AttentionTarget("sm89")
        meta = dict(sm=[8,9],target_sm="sm89",device="cuda:0",numeric_env={"gpu_uuid":"a"},
                    torch="a",cuda_build="a",transformers="a",source={"tree":"a"})
        target.check_peer(meta,meta.copy())
        for key in meta:
            with self.subTest(key=key), self.assertRaises(ValueError):
                target.check_peer(meta,dict(meta,**{key:"other"}))

    def test_one_visible_matching_device(self):
        cuda = mock.Mock()
        cuda.device_count.return_value = 1
        cuda.get_device_capability.return_value = (8,9)
        framework = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.1"),
                                    __version__="2.4.1+cu121", device=str)
        with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES":"3"}):
            with self.assertRaisesRegex(ValueError,"SM86"):
                entry.gpu(framework)
            cuda.set_device.assert_not_called()
            target = AttentionTarget("sm89")
            self.assertEqual(entry.gpu(framework,target),"cuda:0")
            cuda.set_device.assert_called_once_with(0)
            cuda.device_count.return_value = 2
            with self.assertRaises(ValueError):
                entry.gpu(framework,target)

    def test_cpu_cannot_claim_gpu(self):
        import io
        with mock.patch("sys.stderr",io.StringIO()), self.assertRaises(SystemExit):
            entry.main(["--arm","hf-cpu","--target-sm","sm89","--output","unused"])


class NativeTarget(TestCase):
    def test_registry_isolated_and_width_bounded(self):
        from layer_streaming.attention.paged import default_paged_registry
        from layer_streaming.attention.paged import native_flash_sdpa as n
        old = default_paged_registry()
        lab = default_paged_registry(native_b1_target=AttentionTarget("sm89"))
        for name in old.list():
            a,b = (r.get(name).attention_backend for r in (old,lab))
            if name in (n.NATIVE_FLASH_SDPA_DECODE,n.NATIVE_FLASH_SDPA_MHA_DECODE):
                self.assertEqual(a.capability().architectures, ("sm86",))
                self.assertEqual(b.capability().architectures, ("sm89",))
                self.assertEqual(b.admission_profile.architecture,"sm89")
                self.assertEqual(b.capability().qualification_status,"experimental")
                self.assertEqual(b.admission_profile.max_visible_length,64)
            elif hasattr(a, "admission_profile"):
                self.assertEqual(a.capability(), b.capability())
                self.assertIs(a.admission_profile,b.admission_profile)
        self.assertEqual(lab.get(n.NATIVE_FLASH_SDPA_DECODE).attention_backend.name,
                         n.NATIVE_FLASH_SDPA_DECODE)

    def test_long_guard(self):
        from layer_streaming.attention.paged import native_flash_sdpa as n
        with self.assertRaises(n.KVUnsupportedError):
            n.NativeFlashSDPA2KDecodeBackend(experimental_target=AttentionTarget("sm89"))

    def test_static_native_admission(self):
        from layer_streaming.attention.paged import native_flash_sdpa as n
        from layer_streaming.kv_policy import KVPolicy
        for cls in (n.NativeFlashSDPADecodeBackend, n.NativeFlashSDPAMHADecodeBackend):
            backend = cls(experimental_target=AttentionTarget("sm89"))
            args = (KVPolicy(attention_backend=backend.name),n.PREFILL,"cuda:0",backend.geometry)
            with mock.patch.object(n.torch.cuda,"get_device_capability",return_value=(8,9)), \
                    mock.patch.object(n,"native_flash_op") as op:
                backend.validate_profile(*args)
                op.assert_called_once_with(pinned=False)
                with self.assertRaises(n.KVUnsupportedError):
                    cls().validate_profile(*args)
                with self.assertRaises(n.KVUnsupportedError):
                    backend.validate_profile(*args,allow_reference=True)
                self.assertEqual(op.call_count,1)

    def test_cuda_abi_mismatch_never_falls_back(self):
        from layer_streaming.attention.paged import native_flash_sdpa as n
        op = SimpleNamespace(_schema="not the expected ABI")
        aten = SimpleNamespace(_scaled_dot_product_flash_attention=SimpleNamespace(default=op))
        with mock.patch.object(n.torch,"ops",SimpleNamespace(aten=aten)), \
                mock.patch.object(n.torch._C,"_dispatch_has_kernel_for_dispatch_key",return_value=True):
            with self.assertRaisesRegex(n.KVUnsupportedError,"op/schema"):
                n.native_flash_op.__wrapped__(pinned=False)
            op._schema = n.OP_SCHEMA
            self.assertIs(n.native_flash_op.__wrapped__(pinned=False),op)

    def test_generic_receipt_cannot_cross_architectures(self):
        from tests.test_generic_decode_route import _receipt
        from tools.generic_decode_route import validate_witness_receipt
        receipt,steps = _receipt()
        kwargs = dict(prefill_provider="reference_paged_exact",layer_count=1,steps=steps)
        target = AttentionTarget("sm89")
        with self.assertRaises(ValueError):
            validate_witness_receipt(receipt,target=target,**kwargs)
        receipt["rows"][1]["physical"]["architecture"]="sm89"
        self.assertTrue(validate_witness_receipt(receipt,target=target,**kwargs))
        with self.assertRaises(ValueError):
            validate_witness_receipt(receipt,**kwargs)
