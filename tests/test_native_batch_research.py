"""CPU-only research-scope controls; none of these qualify a real CUDA device."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import torch

from layer_streaming.attention_target import AttentionTarget, PAGED_SMS
from layer_streaming.attention.paged.native_batch_research import NativeBatchResearchPlan
from layer_streaming.attention.paged.dispatcher import default_paged_registry
from layer_streaming.attention.paged import native_flash_sdpa as b1
from layer_streaming.attention.paged import native_flash_sdpa_b2 as b2
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k import NAME as PACKED_LONG
from layer_streaming.attention.paged.native_flash_sdpa_b2_2k_serial import NAME as SERIAL
from layer_streaming.attention.paged.native_flash_sdpa_b4_short import NAME as B4
from layer_streaming.batch_service_plan import resolve_phased_batch_service
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv_policy import KVPolicy
from tests.test_native_b2_provider import pair

B2 = b2.NAME
MHA = b2.NativeFlashSDPAMHASerialRowsBackend.name
PRE = "gather_sdpa_prefill"

def scoped(name, sm="sm89", index=0):
    p = NativeBatchResearchPlan(name, AttentionTarget(sm), index)
    r = p.registry()
    return p, r, r.get(name).attention_backend


class ResearchScopeCPU(unittest.TestCase):
    def test_all_targets_reuse_limits_not_qualification(self):
        legacy = default_paged_registry()
        for sm in PAGED_SMS:
            for name in (B2, B4, SERIAL, MHA):
                with self.subTest(sm=sm, name=name):
                    p,r,b=scoped(name, sm); old=legacy.get(name).attention_backend
                    self.assertEqual(r.list(), tuple(sorted([name, PRE])))
                    self.assertEqual(b.admission_profile, replace(old.admission_profile, architecture=sm))
                    self.assertEqual(b.capability().architectures,(sm,))
                    self.assertEqual(old.capability().architectures,("sm86",))
                    s=p.resolve_service(r)
                    original=resolve_phased_batch_service(legacy,decode=name,prefill=PRE)
                    self.assertEqual(s.capability,original.capability)
                    self.assertEqual((s.decode_workspace_bytes,s.prefill_workspace_bytes,s.min_pages),
                                     (original.decode_workspace_bytes,original.prefill_workspace_bytes,original.min_pages))
                    with self.assertRaises(ValueError): resolve_phased_batch_service(r,decode=name,prefill=PRE)

    def test_excluded_unqualified_long_packed_or_unbounded_targets(self):
        for name in (PACKED_LONG, b1.NATIVE_FLASH_SDPA_DECODE_2K,"auto","B8"):
            with self.assertRaises(ValueError): NativeBatchResearchPlan(name,AttentionTarget("sm89"))
        for index in (True,-1,"0"):
            with self.assertRaises(ValueError): scoped(B2,index=index)
        with self.assertRaises(KVUnsupportedError):
            b1.NativeFlashSDPA2KDecodeBackend(experimental_target=AttentionTarget("sm89"))

    def test_metadata_ordinal_check_never_probes_device(self):
        p,_,_=scoped(SERIAL,index=1)
        with patch.object(torch.cuda,"get_device_capability",side_effect=AssertionError("metadata probed CUDA")) as actual:
            self.assertEqual(p.check_ordinal("cuda:1"),torch.device("cuda:1"))
            for known_bad in ("cpu","cuda","cuda:0"):
                with self.assertRaises(KVUnsupportedError):p.check_ordinal(known_bad)
            actual.assert_not_called()

    def test_wrong_device_or_cpu_rejected_before_kernel(self):
        p,_,b=scoped(B2,index=1)
        with patch.object(torch.cuda,"get_device_capability",return_value=(8,0)) as target, patch.object(b1,"native_flash_op") as op:
            for device in ("cpu","cuda","cuda:0","cuda:1"):
                with self.subTest(device=device),self.assertRaises(KVUnsupportedError):
                    b.validate_profile(KVPolicy(attention_backend=B2),PRE,device,b.geometry)
            self.assertEqual(target.call_count,1);op.assert_not_called()

    def test_packed_and_serial_require_distinct_real_operator_resolvers(self):
        for name in (B2,B4,SERIAL,MHA):
            p,_,b=scoped(name)
            with self.subTest(name=name),patch.object(torch.cuda,"get_device_capability",return_value=(8,9)),patch.object(b1,"native_flash_op") as dense,patch.object(b2,"native_varlen_flash_op") as packed:
                b.validate_profile(KVPolicy(attention_backend=name),PRE,"cuda:0",b.geometry)
                dense.assert_called_once_with()
                self.assertEqual(packed.call_count, int(name in (B2,B4)))

    def test_every_physical_leaf_is_same_target_and_limits(self):
        for name in (B2,B4,SERIAL,MHA):
            p,_,b=scoped(name); leaf=b.singleton
            self.assertIs(leaf._bound_target(),p.target)
            self.assertIsNot(leaf, type(b).singleton)
            self.assertEqual(leaf.name,{SERIAL:b1.NATIVE_FLASH_SDPA_DECODE_2K,MHA:b1.NATIVE_FLASH_SDPA_MHA_DECODE}.get(name,b1.NATIVE_FLASH_SDPA_DECODE))
            if name==B4:
                self.assertIs(b.lower._bound_target(),p.target)
                self.assertIs(b.lower.singleton,leaf)
            self.assertEqual(b.admission_profile.max_visible_length,2050 if name==SERIAL else 64)
            with self.assertRaises(KVUnsupportedError): b.validate_request_length(2052 if name==SERIAL else 65)

    def test_drift_and_other_plan_registry_rejected(self):
        p,r,b=scoped(B4); other,rr,oo=scoped(B4)
        with self.assertRaises(ValueError): p.resolve_service(rr)
        for attr,obj in [('singleton',oo.singleton),('lower',oo.lower),('admission_profile',replace(b.admission_profile))]:
            with self.subTest(attr=attr),patch.object(b,attr,obj),self.assertRaises(KVUnsupportedError):
                b._bound_target()
        for attr,obj in [('admission_profile',replace(b.singleton.admission_profile)),
                         ('_research_scope',None),('_experimental_target',p.target)]:
            with self.subTest(leaf_attr=attr),patch.object(b.singleton,attr,obj),self.assertRaises(KVUnsupportedError):
                p.resolve_service(r)
        with patch.object(b.lower,'singleton',oo.singleton),self.assertRaises(KVUnsupportedError):
            p.resolve_service(r)
        with self.assertRaises(KeyError): r.get(PACKED_LONG)
        with self.assertRaises(ValueError): other.resolve_service(r)
        r.register(rr.get(PRE),replace=True)
        with self.assertRaises(ValueError): p.resolve_service(r)

    def test_direct_cpu_request_cannot_run_scoped_decode(self):
        for name in (B2,B4):
            p,r,b=scoped(name)
            with self.subTest(name=name),patch.object(b2,"native_varlen_flash_op") as op, self.assertRaises(KVUnsupportedError):
                b.prepare_decode(pair())
            op.assert_not_called()
