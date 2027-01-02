"""P0 profile/ABI admission with CPU tensors and explicit simulated SM86."""

import json
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest import mock

import torch

from layer_streaming.attention.paged import PagedAttentionDispatcher, default_paged_registry
from layer_streaming.attention.paged.native_flash_sdpa import (
    NATIVE_FLASH_CAPABILITY_PROFILES, NATIVE_FLASH_SDPA_DECODE as SHORT,
    NATIVE_FLASH_SDPA_DECODE_2K as LONG, NATIVE_FLASH_SDPA_MHA_DECODE as MHA,
)
from layer_streaming.kv.errors import KVUnsupportedError
from layer_streaming.kv_policy import KVPolicy
from layer_streaming.providers.base import PagedProviderBundle
from tests.test_device_paged_attention_abi import _device_request
from tests.test_native_flash_2k_decode import fixture as long_fixture
from tests.test_native_flash_sdpa_decode import fixture


_GATHER = "gather_sdpa_prefill"
_ARCH = "layer_streaming.attention.paged.dispatcher.detected_architecture"


class NativeProfileAdmissionTests(unittest.TestCase):
    def new_dispatcher(self, name=SHORT, prefill=_GATHER, ref=False):
        return PagedAttentionDispatcher(default_paged_registry(), name,
                                        allow_reference=ref, prefill_provider_name=prefill)

    def test_public_registry_distinguishes_exact_phase_layout_and_caps(self):
        report = json.loads(json.dumps(default_paged_registry().capabilities()))
        self.assertNotIn("admission_profile", report["generic_cuda"])
        self.assertNotIn("admission_profile", report[_GATHER])
        for name, geom, layout, visible, reserved, workspace in (
            (SHORT, [32, 8, 128], "repeat_kv", 64, 64, 4 << 20),
            (LONG, [32, 8, 128], "repeat_kv", 2050, 2051, 64 << 20),
            (MHA, [16, 16, 128], "compact_mha_kv", 64, 64, 4 << 20),
        ):
            with self.subTest(provider=name):
                self.assertEqual(report[name]["qualification_status"], "experimental")
                self.assertFalse(report[name]["supports_prefill"])
                self.assertEqual(report[name]["admission_profile"], {
                    "decode_provider": name, "geometry": geom, "operand_layout": layout,
                    "max_visible_length": visible, "max_request_length": reserved,
                    "workspace_bytes": workspace, "page_size": 16, "architecture": "sm86",
                    "dtype": "bf16", "kv_layout": "contiguous_hnd",
                    "prefill_provider": _GATHER, "prefill_workloads": ["full_prefill", "chunked_prefill"],
                    "failure_fallback": False,
                })
                table = NATIVE_FLASH_CAPABILITY_PROFILES
                with self.assertRaises(FrozenInstanceError):
                    table[name].max_visible_length = 99
                with self.assertRaises(TypeError):
                    table[name] = None

    def test_sibling_gqa_policy_cannot_bind_short_profile(self):
        backend = self.new_dispatcher(SHORT).attention_backend
        with mock.patch.object(torch.cuda, "get_device_capability") as probe:
            with self.assertRaisesRegex(KVUnsupportedError, "profile/provider"):
                backend.validate_profile(KVPolicy(attention_backend=LONG),
                                         _GATHER, "cuda:0", (32, 8, 128))
        probe.assert_not_called()

    def test_q1_prefill_and_cached_decode_remain_distinct(self):
        d = self.new_dispatcher()
        with mock.patch(_ARCH, return_value="sm86"), \
             mock.patch.object(d.attention_backend, "decode", return_value="D") as decode, \
             mock.patch.object(d.registry.get(_GATHER).attention_backend,
                               "_execute", return_value="P") as prefill:
            self.assertEqual(d.execute(fixture(1, 1)), "P")
            self.assertEqual(d.last_decision["selection_mode"], "configured_prefill")
            self.assertEqual(d.execute(fixture(17, 5), phase="chunked_prefill"), "P")
            self.assertEqual(d.execute(fixture(17, 1)), "D")
            self.assertEqual(d.last_decision["selection_mode"], "native_decode")
            for req, phase, reason in (
                (fixture(17, 1), "prefill", "unsupported workload short_suffix"),
                (fixture(17, 2), None, "unsupported workload short_suffix"),
                (fixture(17, 2), "decode", "does not match"),
                (fixture(1, 1), "decode", "does not match"),
            ):
                with self.subTest(phase=phase, reason=reason), \
                     self.assertRaisesRegex((ValueError, KVUnsupportedError), reason):
                    d.execute(req, phase=phase)
                self.assertFalse(d._engine_invoked)
            self.assertEqual(prefill.call_count, 2)
            decode.assert_called_once()
            evidence = d.routing_summary()
            self.assertEqual(evidence["total_calls"], 3)
            self.assertEqual(evidence["legacy_fallback_calls"], 2)
            self.assertEqual(evidence["fallback_calls"], 0)
            self.assertEqual(evidence["reference_fallback_calls"], 0)

    def test_forged_host_lengths_and_selected_view_reject(self):
        d = self.new_dispatcher()
        req = fixture(1, 1)
        for req, reason in (
            (replace(req, batch_view=replace(req.batch_view, host_query_lengths=None,
                                             host_sequence_lengths=None)), "host length metadata"),
            (replace(req, selected_pages=replace(req.selected_pages, exact=False)),
             "exact dense"),
            (replace(req, selected_pages=replace(req.selected_pages, flat_page_ids=torch.tensor([0]))),
             "exact dense"),
        ):
            with self.subTest(reason=reason), mock.patch(_ARCH, return_value="sm86"), \
                 mock.patch.object(d.registry.get(_GATHER).attention_backend, "_execute") as prefill:
                with self.assertRaisesRegex((ValueError, KVUnsupportedError), reason):
                    d.execute(req)
                prefill.assert_not_called()
                self.assertFalse(d._engine_invoked)

    def test_visible_and_reserved_are_not_interchangeable(self):
        for name, valid, invalid in ((SHORT, 64, 65), (LONG, 2050, 2051)):
            d = self.new_dispatcher(name)
            with self.subTest(provider=name), mock.patch(_ARCH, return_value="sm86"), \
                 mock.patch.object(d.attention_backend, "decode", return_value="D") as decode:
                d.attention_backend.validate_request_length(invalid if name == LONG else valid)
                with self.assertRaisesRegex(KVUnsupportedError, "max_length"):
                    d.attention_backend.validate_request_length(invalid + (name == LONG))
                self.assertEqual(d.execute(long_fixture(valid)[0]), "D")
                with self.assertRaisesRegex(KVUnsupportedError, "bounded .*token context"):
                    d.execute(long_fixture(invalid)[0])
                decode.assert_called_once()
                self.assertFalse(d._engine_invoked)

    def test_wrong_sm_geometry_dtype_and_scale_cannot_reach_prefill(self):
        d = self.new_dispatcher()
        req = fixture(1, 1)
        # The shared ABI rejects non-integral metadata before provider admission.
        with self.subTest(reason="head type"), mock.patch(_ARCH, return_value="sm86"), \
             mock.patch.object(d.registry.get(_GATHER).attention_backend, "_execute") as prefill:
            with self.assertRaisesRegex(ValueError, "^num_query_heads must be an integer$"):
                d.execute(replace(req, num_query_heads=32.0))
            prefill.assert_not_called()
            self.assertFalse(d._engine_invoked)
        for bad, arch, reason in (
            (req, "cpu", "SM86"),
            (req, "sm80", "SM86"),
            (replace(req, query=req.query[:, :24, :], num_query_heads=24), "sm86", "geometry"),
            (replace(req, query=req.query.half()), "sm86", "BF16"),
            (replace(req, output_dtype="fp16"), "sm86", "BF16"),
            (replace(req, softmax_scale=1.0), "sm86", "canonical scale"),
        ):
            with self.subTest(reason=reason), mock.patch(_ARCH, return_value=arch), \
                 mock.patch.object(d.registry.get(_GATHER).attention_backend, "_execute") as prefill:
                with self.assertRaisesRegex(KVUnsupportedError, reason):
                    d.execute(bad)
                prefill.assert_not_called()
                self.assertFalse(d._engine_invoked)

    def test_both_pool_shapes_devices_and_native_hnd_strides(self):
        d = self.new_dispatcher()
        req = fixture(1, 1)
        # Valid contiguous layer views may have a nonzero storage offset.
        k = torch.stack((req.key_pool_view, req.key_pool_view))[1]
        self.assertGreater(k.storage_offset(), 0)
        with mock.patch(_ARCH, return_value="sm86"), \
             mock.patch.object(d.registry.get(_GATHER).attention_backend,
                               "_execute", return_value="P") as prefill:
            self.assertEqual(d.execute(replace(req, key_pool_view=k)), "P")
            for field in ("key_pool_view", "value_pool_view"):
                pool = getattr(req, field)
                for tensor, reason in (
                    (pool[:, :, :, :127], "HND|shape"),
                    (pool.to("meta"), "device"),
                    (pool[..., None].expand(*pool.shape, 2).contiguous()[..., 0],
                     "contiguous HND strides"),
                ):
                    with self.subTest(field=field, reason=reason), \
                         self.assertRaisesRegex((ValueError, KVUnsupportedError), reason):
                        d.execute(replace(req, **{field: tensor}))
                    self.assertFalse(d._engine_invoked)
            prefill.assert_called_once()

    def test_both_abis_reject_wrong_k_or_v_dtype_without_device_assert(self):
        for valid in (fixture(), _device_request()):
            valid.validate()
            for field in ("key_pool_view", "value_pool_view"):
                with self.subTest(abi=type(valid).__name__, field=field), \
                     mock.patch.object(torch, "_assert_async") as device_assert:
                    bad = replace(valid, **{field: getattr(valid, field).float()})
                    with self.assertRaisesRegex(ValueError, "KV dtype"):
                        bad.validate()
                    device_assert.assert_not_called()

    def test_no_alternate_provider_even_if_registered_or_reference_enabled(self):
        for prefill, reference in (("reference_paged_exact", True), (_GATHER, True),
                                   ("page_local_sdpa", False)):
            d = self.new_dispatcher(prefill=prefill, ref=reference)
            p = d.registry.get(prefill).attention_backend
            with self.subTest(prefill=prefill, allow_reference=reference), \
                 mock.patch.object(p, "prefill") as not_called, \
                 mock.patch.object(d.attention_backend, "decode") as decode:
                for req in (fixture(1, 1), fixture()):
                    with self.assertRaisesRegex(KVUnsupportedError, "requires explicit"):
                        d.execute(req)
                not_called.assert_not_called()
                decode.assert_not_called()
                self.assertFalse(d._engine_invoked)
        d = self.new_dispatcher()
        fake = d.registry.get("page_local_sdpa")
        with mock.patch.object(fake.attention_backend, "name", _GATHER), \
             mock.patch.object(fake.attention_backend, "prefill") as not_called:
            d.registry.register(PagedProviderBundle(_GATHER, fake.attention_backend,
                                                   fake.kv_kernel_backend), replace=True)
            with self.assertRaisesRegex(KVUnsupportedError, "does not match native profile"):
                d.execute(fixture(1, 1))
            not_called.assert_not_called()

    def test_both_explicit_provider_failures_propagate_with_no_retry(self):
        d = self.new_dispatcher()
        original = RuntimeError("injected provider failure")
        for name, method, req in ((SHORT, "decode", fixture()), (_GATHER, "_execute", fixture(1, 1))):
            target = d.registry.get(name).attention_backend
            other = d.registry.get(_GATHER if name == SHORT else SHORT).attention_backend
            with self.subTest(provider=name), mock.patch(_ARCH, return_value="sm86"), \
                 mock.patch.object(target, method, side_effect=original) as invoke, \
                 mock.patch.object(other, "_execute" if name == SHORT else "decode") as not_called:
                with self.assertRaises(RuntimeError) as got:
                    d.execute(req)
                self.assertIs(got.exception, original)
                self.assertTrue(d._engine_invoked)
                invoke.assert_called_once()
                not_called.assert_not_called()
                self.assertEqual(d.routing_summary()["total_calls"], 0)


    def test_native_prefill_rejects_duplicate_slots_holes_and_nonterminal_queries(self):
        d = self.new_dispatcher()
        whole = fixture(17, 17)
        chunk = fixture(17, 5)
        ids = torch.tensor((0, 0), dtype=torch.int32)
        hole = torch.tensor((15, 1), dtype=torch.int32)
        nonterminal = torch.tensor((11, 13, 14, 15, 16), dtype=torch.int32)
        # Mutate both views identically; pointer and label checks alone cannot reject these.
        duplicate_req = replace(whole,
            batch_view=replace(whole.batch_view, flat_block_table=ids),
            selected_pages=replace(whole.selected_pages, flat_page_ids=ids))
        hole_req = replace(whole,
            batch_view=replace(whole.batch_view, flat_page_valid_tokens=hole),
            selected_pages=replace(whole.selected_pages, page_valid_tokens=hole))
        positions_req = replace(chunk,
            batch_view=replace(chunk.batch_view, query_positions=nonterminal))
        with mock.patch(_ARCH, return_value="sm86"), mock.patch(
            "layer_streaming.attention.paged.reference.F.scaled_dot_product_attention"
        ) as sdpa:
            for bad in (duplicate_req, hole_req, positions_req):
                with self.subTest(req=bad.batch_view.query_positions.numel()), self.assertRaisesRegex(
                    KVUnsupportedError, "unique physical slots, a canonical dense prefix/tail"
                ):
                    d.execute(bad)
                self.assertFalse(d._engine_invoked)
            sdpa.assert_not_called()

    def test_native_prefill_snapshots_once_and_explicit_gather_keeps_mask_semantics(self):
        from layer_streaming.attention.paged import reference
        native = self.new_dispatcher()
        direct = self.new_dispatcher(_GATHER)
        whole = fixture(17, 17)
        chunk = fixture(17, 5)
        self.assertEqual(tuple(whole.flat_block_table.tolist()), (3, 1))
        nonterminal = torch.tensor((11, 13, 14, 15, 16), dtype=torch.int32)
        masked_chunk = replace(chunk,
            batch_view=replace(chunk.batch_view, query_positions=nonterminal))
        with mock.patch(_ARCH, return_value="sm86"), mock.patch.object(
            reference, "_gather_sdpa_rows", wraps=reference._gather_sdpa_rows
        ) as rows, mock.patch.object(
            reference.F, "scaled_dot_product_attention",
            side_effect=lambda q, k, v, **kwargs: torch.zeros_like(q),
        ) as sdpa:
            for req in (whole, chunk):
                out = native.execute(req)
                self.assertEqual(out.output.shape, req.query.shape)
            self.assertEqual([c.kwargs for c in rows.call_args_list],
                             [{"exact_dense": True}, {"exact_dense": True}])
            self.assertEqual(sdpa.call_count, 2)
            self.assertTrue(sdpa.call_args_list[0].kwargs["is_causal"])
            self.assertIsNotNone(sdpa.call_args_list[1].kwargs["attn_mask"])
            direct.execute(masked_chunk)
            self.assertEqual(rows.call_count, 3)
            self.assertEqual(rows.call_args.kwargs, {})
            self.assertEqual(sdpa.call_count, 3)
            self.assertTrue(torch.is_tensor(sdpa.call_args.kwargs["attn_mask"]))
