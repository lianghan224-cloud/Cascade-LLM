"""Independent D1 validator inputs. No CUDA, socket, or issued live receipt."""
from copy import deepcopy
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from layer_streaming.entry_manifest import load_manifest
from layer_streaming.resource_accounting import (
    OWNERS, _LiveGPURun, check_drain_window, validate_soak, check_short_observation,
)
from tools.d3_observe import loaded_weights
from tools.over_vram_qualification import weight_inventory
from tools.soak_route_proof import verify_weights, verify_work
from tools.soak_dense_release import drive

SDPA = "native_practical_sdpa"
OLD = "native_varlen_research"
VARLEN = "aten::_flash_attention_forward"
ATTENTION = "aten::scaled_dot_product_attention"


def diagnostic(profile, phase):
    ids = [11, 14, 19]
    decode = phase == "decode"
    packed = decode and profile == OLD
    q = [1,1,1] if decode else [2,5,1]
    s = [17,23,21] if decode else [2,13,1]
    name = "native_flash_sdpa_decode_varlen_research" if profile == OLD else SDPA
    provider = name if decode else "gather_sdpa_prefill"
    row = dict(phase=phase, request_ids=ids, input_lengths=q, sequence_lengths=s,
               routes=[], operands=[], leaf_events=[])
    for layer in range(2):
        tail = (["requestwise_gather_sdpa", ATTENTION, 1, 3] if profile == SDPA else
                ["native_packed_varlen", VARLEN, 3, 1] if packed else [None]*4)
        row["routes"].append(dict(
            layer=layer, request_ids=ids.copy(), engine=provider, dispatcher_backend=provider,
            dispatcher_selected=provider, engine_invoked=True, status="submitted", error=None,
            fallback_reason=None, workload="decode" if decode else "chunked_prefill",
            execution_path="paged_dispatcher", fence=f"kv-attention_call-{layer+1}",
            binding=[name,provider,"native_decode" if decode else "configured_prefill",
                     False,"cuda_event",provider,provider,phase,3,*tail]))
        if packed:
            shape = [[3,4,16],[61,4,16],[61,4,16]]
            row["operands"].append(dict(layer=layer, owners=ids.copy(), leaf=VARLEN, qkv=shape,
                                        offsets=[[4],[4]], cuq=[0,1,2,3], cuk=[0,17,40,61]))
            row["leaf_events"].append(dict(layer=layer, op=VARLEN, shapes=shape+[[4],[4]]))
        else:
            for i, rid in enumerate(ids):
                shape = [[1,4,q[i],16],[1,4,s[i],16],[1,4,s[i],16]]
                row["operands"].append(dict(layer=layer, owners=[rid], leaf="gather", qkv=shape))
                row["leaf_events"].append(dict(layer=layer, op="aten::_scaled_dot_product_flash_attention",
                                               shapes=deepcopy(shape), sdpa_input=deepcopy(shape)))
    return row


def check(row, profile, profiled=True):
    return verify_work(row, profile, 2, (4,2,16), profiled=profiled)


class WorkEvidence(unittest.TestCase):
    def test_two_profiles_two_phases_logical_three(self):
        for profile in (OLD,SDPA):
            for phase in ("prefill","decode"):
                row = diagnostic(profile, phase)
                result = check(row, profile)
                packed = phase == "decode" and profile == OLD
                self.assertEqual(result[1:], (VARLEN,3,1) if packed else (ATTENTION,1,3))
                with self.assertRaises(ValueError):
                    check(row, OLD if profile == SDPA else SDPA)
                row["leaf_events"].clear()
                self.assertEqual(check(row, profile, False), result)
                with self.assertRaises(ValueError):
                    check(row, profile)
                row["operands"].pop()
                with self.assertRaises(ValueError):
                    check(row, profile, False)

    def test_wrong_phase_calls_owners_fallback_and_events(self):
        for phase in ("decode","prefill"):
            for edit in (lambda r: r["routes"].pop(),
                         lambda r: r["routes"][0].update(engine="gather"),
                         lambda r: r["routes"][0].update(engine_invoked=False),
                         lambda r: r["routes"][0].update(fallback_reason="unsupported"),
                         lambda r: r["routes"][1].update(layer=0),
                         lambda r: r["routes"][1].update(fence=r["routes"][0]["fence"]),
                         lambda r: r["routes"][0]["binding"].__setitem__(11, True),
                         lambda r: r["routes"][1]["binding"].__setitem__(12, 1),
                         lambda r: r["routes"][1]["binding"].__setitem__(9, "native_packed_varlen"),
                         lambda r: r["routes"][1]["request_ids"].reverse(),
                         lambda r: r["operands"][0].update(owners=[14]),
                         lambda r: r["operands"][3]["qkv"][1].__setitem__(2, 100),
                         lambda r: r["leaf_events"].pop(),
                         lambda r: r["leaf_events"][0].update(sdpa_input=[]),
                         lambda r: r["leaf_events"][0].update(layer=4)):
                row = diagnostic(SDPA, phase)
                edit(row)
                with self.assertRaises(ValueError):
                    check(row, SDPA)
        row = diagnostic(OLD, "decode")
        row["operands"][0]["cuk"][1] += 1
        with self.assertRaises(ValueError):
            check(row, OLD)
        row = diagnostic(OLD, "prefill")
        row["routes"][0]["binding"][9:] = ["requestwise_gather_sdpa", ATTENTION, 1, 3]
        with self.assertRaises(ValueError):
            check(row, OLD)

    def test_real_checkpoint_and_loaded_tensor_swap(self):
        from tests.entry_manifest_fixture import fixture
        with TemporaryDirectory() as root:
            model,path = fixture(root)
            m = load_manifest(path)
            inv = weight_inventory(m.checkpoint, entry=dict(weights_sha256=m.weights.weights_sha256,
                                                           model_config_sha256=m.weights.model_config_sha256))
            tensors = model.state_dict()
            verify_weights(inv, loaded_weights(tensors.items()))
            a,b = (f"model.layers.{i}.self_attn.q_proj.weight" for i in (0,1))
            tensors[a],tensors[b] = tensors[b],tensors[a]
            changed = loaded_weights(tensors.items())
            self.assertEqual(changed["unique_payload_multiset_sha256"], inv["payload_multiset_sha256"])
            with self.assertRaisesRegex(ValueError, "weight roles"):
                verify_weights(inv, changed)

    def test_sdpa_rejects_missing_device_authorization_before_service(self):
        from types import SimpleNamespace
        with patch.dict(os.environ, {"CASCADE_DEVICE_BINDING":""}):
            with self.assertRaisesRegex(ValueError, "authorization"):
                drive(lambda _: self.fail("must not launch"), {}, gpu=True,
                      manifest=SimpleNamespace(profile=SDPA))
            with self.assertRaisesRegex(ValueError, "authorization"):
                drive(lambda _: self.fail("must not launch"), {}, gpu=True,
                      manifest=SimpleNamespace(profile=SDPA), short=True)
        for profile,gpu in ((OLD,True), (SDPA,False)):
            with self.assertRaisesRegex(ValueError,"explicit Native SDPA"):
                drive(lambda _: self.fail("must not launch"), {}, gpu=gpu,
                      manifest=SimpleNamespace(profile=profile), short=True)


class WindowEvidence(unittest.TestCase):
    def test_thresholds_and_ownership_cannot_issue_a_gpu_pass(self):
        sample = dict(schema="cascade.d1.snapshot.v1", device="cuda:0", scheduler="open",
                      ownership=dict.fromkeys(OWNERS,0), kv=dict(reserved_request_pages=0,live_bytes=0),
                      rss=2000, estimate=dict(gpu_total_bytes=200),
                      card=dict(device_total=800,device_used=100),
                      allocator=dict(active=32,reserved=64,peak_active=48,peak_reserved=128),
                      persistent_allocations=dict(resident=2,transfers=2,workspace=2,kv=2),
                      run_identity=dict(hardware=dict(physical_vram_bytes=800,cuda_visible_bytes=800)))
        drains = [dict(sample,time=i*3600) for i in range(9)]
        counts = dict(submitted=1050,finished=1000,cancelled=50,failed=0,replacements=50,
                      cross_page=1,mixed_lengths=1)
        self.assertIsNone(check_drain_window(drains,counts,gpu=True))
        for fake in (None, object.__new__(_LiveGPURun)):
            with self.assertRaisesRegex(ValueError, "live receipts"):
                check_short_observation(drains[:2],counts,fake)
            with self.assertRaisesRegex(ValueError, "live receipts"):
                validate_soak(drains,counts,gpu=True,live_run=fake)
        with self.assertRaisesRegex(ValueError,"insufficient"):
            check_drain_window(drains[:2],counts,gpu=True)
        for altered in (dict(counts,finished=999,submitted=1049),dict(counts,failed=1),
                        dict(counts,cross_page=0),dict(counts,replacements=0)):
            with self.assertRaises(ValueError):
                check_drain_window(drains,altered,gpu=True)
        for last in (dict(time=8*3600-1),dict(time=8*3600+61),
                     dict(ownership=dict(sample["ownership"],weight_fences=1)),
                     dict(allocator=dict(sample["allocator"],peak_active=201))):
            with self.assertRaises(ValueError):
                check_drain_window([*drains[:-1],dict(drains[-1],**last)],counts,gpu=True)
