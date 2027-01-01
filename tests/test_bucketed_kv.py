"""CPU contracts for physical HND Gather, poisoned tails and phase admission."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import native_varlen_research as native
from layer_streaming.attention.paged.bucketed_kv import (
    bind_bucket_pages, bucketed_breakdown, bucketed_rows, bucketed_workspace, prepare_gather,
)
from layer_streaming.attention.paged.bucketed_sdpa import plan_buckets
from layer_streaming.attention.paged.reference import GatherSDPAPrefillBackend
from layer_streaming.kv.batch_state import PagedBatchViewV2
from layer_streaming.kv.errors import KVLifecycleError, KVUnsupportedError
from layer_streaming.kv.execution import KVExecutionCoordinator
from layer_streaming.kv.slot_mapping import SlotMapping
from tests.test_native_ragged_prefill_scope import shape, oracle
from tests.test_native_varlen_research import request, plan


def grouped(**kwargs):
    return plan(**dict(dict(provider=native.SDPA, attention_mode="bucketed_sdpa",
                            max_prefill_tokens=8, max_prefill_batch_tokens=24,
                            max_visible_length=64, max_batch_requests=3), **kwargs))


class Admission(unittest.TestCase):
    def test_live_provider_and_admission_must_match_original_plan(self):
        p = grouped()
        provider = p.registry().get(native.SDPA).attention_backend
        other = grouped().registry().get(native.SDPA).attention_backend
        runtime = SimpleNamespace(_provider_admission=provider, active_tier_enabled=False,
                                  dispatcher=SimpleNamespace(attention_backend=provider),
                                  selection=SimpleNamespace(name="dense"))
        coordinator = KVExecutionCoordinator(runtime)
        self.assertIs(coordinator._checked_admission(), provider)
        for obj, key, value in ((runtime, "_provider_admission", None),
                                (runtime.dispatcher, "attention_backend", other),
                                (provider, "plan", other.plan), (runtime, "active_tier_enabled", True),
                                (runtime.selection, "name", "rgkv")):
            with patch.object(obj, key, value), self.assertRaisesRegex(KVLifecycleError, "bucketed"):
                coordinator._checked_admission()

    def test_opt_in_capability_and_private_registry(self):
        p = grouped()
        service = p.resolve_service(p.registry())
        self.assertIs(service.capability.execution, p.execution)
        self.assertFalse(p.execution.requestwise_decode)
        self.assertEqual(p.execution.operator_shape("decode", 3), (None, None))
        self.assertEqual(p.execution.operator_shape("prefill", 1), (1, 1))
        self.assertEqual(p.execution.report()["attention_mode"], "bucketed_sdpa")
        self.assertEqual(service.attention_workspace_bytes,
                         p.execution.prefill_required_bytes + p.workspace_bytes)
        old = plan(provider=native.SDPA)
        self.assertNotIn("attention_mode", old.execution.report())
        self.assertEqual(old.execution.operator_shape("decode", 3), (1, 3))
        for changes in (dict(provider=native.NAME), dict(attention_mode=True), dict(attention_mode="auto"),
                        dict(geometry=(4, 2, 30)), dict(workspace_bytes=p.execution.decode_required_bytes-1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                grouped(**changes)
        with self.assertRaises(ValueError):
            replace(p.execution, requestwise_decode=True)
        with self.assertRaises(ValueError):
            p.execution.operator_shape("decode", 4)
        backend = service.registry.get(native.SDPA).attention_backend
        backend.operand_layout = old.layout
        with self.assertRaises(KVUnsupportedError):
            p.verify_registry(service.registry, native.SDPA, native.PREFILL)

    def test_p128_full_live_budget_and_minimum_reservation(self):
        options = dict(geometry=(32, 8, 128), max_visible_length=133, max_prefill_tokens=64,
                       max_prefill_batch_tokens=192)
        p = grouped(**options, workspace_bytes=128<<20)
        self.assertEqual(p.execution.prefill_required_bytes, 26393799)
        self.assertEqual(p.execution.decode_required_bytes, 10631199)
        self.assertEqual(p.execution.total_reserved_bytes, 160611527)
        for q, required in ((1, 10631199), (64, 26393799)):
            parts = bucketed_breakdown(3, 133, q, 3*q, 32, 8, 128, 2, 16)
            self.assertEqual(parts.pop("total_bytes"), required)
            self.assertEqual(sum(parts.values()), required)
            self.assertEqual(parts["gather_kv_bytes"], 3*133*8*128*4)
            self.assertEqual(parts["gqa_expanded_kv_bytes"], 3*133*32*128*4)
            self.assertGreaterEqual(parts["mask_bytes"], 3*q*(136*2+133))
        self.assertEqual(grouped(**options, workspace_bytes=10631199).execution.decode_required_bytes, 10631199)
        with self.assertRaisesRegex(ValueError, "budget"):
            grouped(**options, workspace_bytes=10631198)
        for args in ((2, 7, 2, 1, 4, 2, 16, 2, 16), (1, 7, 1, 1, 4, 3, 16, 2, 16),
                     (True, 7, 1, 1, 4, 2, 16, 2, 16), (1, 2**30, 2**30, 2**30, 32, 8, 128, 2, 16)):
            with self.assertRaises(ValueError):
                bucketed_workspace(*args)


class BucketGather(unittest.TestCase):
    def test_bulk_snapshot_rejects_wrong_dtype_shape_and_nonterminal_slots(self):
        req = request((17, 18))
        slots = SlotMapping(torch.tensor([2, 0]), torch.tensor([0, 1]))
        req = replace(req, batch_view=replace(req.batch_view, slot_mapping=slots))
        with patch.object(torch, "cat", wraps=torch.cat) as packed:
            self.assertEqual(len(bucketed_rows(req)), 2)
        self.assertEqual(packed.call_count, 1)
        for bad in (req.flat_block_table.float(), req.flat_block_table.view(2, 2)):
            selected = replace(req.selected_pages, flat_page_ids=bad)
            with self.assertRaisesRegex(KVUnsupportedError, "metadata vector"):
                bucketed_rows(replace(req, selected_pages=selected))
        slots.offsets[1] = 2
        with self.assertRaisesRegex(KVUnsupportedError, "terminal span"):
            bucketed_rows(req)

    def test_scrambled_pages_grouped_reads_poisoned_tails_and_original_owner_order(self):
        for page, geometry in ((16, (6, 2, 16)), (32, (3, 1, 8)), (16, (4, 4, 16))):
            spans = (page+2, page-1, page+1, 2*page+1)
            req = request(spans, geometry, page)
            rows = bucketed_rows(req)
            read = prepare_gather(req, rows)
            groups = plan_buckets((1,)*4, spans, phase="decode")
            self.assertTrue(any(len(group.indices)>1 for group in groups))
            for group in groups:
                with patch.object(torch, "index_select", wraps=torch.index_select) as observed:
                    key, value = read(group)
                self.assertEqual(observed.call_count, 2)
                for i, owner in enumerate(group.indices):
                    for pool, output in ((req.key_pool_view, key), (req.value_pool_view, value)):
                        expected = torch.stack([pool[p, :, t] for p, _, valid in rows[owner].pages
                                                for t in range(valid)])
                        self.assertTrue(torch.equal(output[i, :spans[owner]], expected))
                        self.assertFalse(output[i, spans[owner]:].count_nonzero())

    def test_bucketed_execution_both_phases_matches_independent_fp64(self):
        backend = GatherSDPAPrefillBackend()
        execution = grouped().execution
        for phase, lengths in (("prefill", (6, 7, 5)), ("prefill", (1, 1, 1)), ("decode", (1, 1, 1))):
            spans = (17, 18, 19)
            req = shape(spans, lengths)
            bound = bucketed_workspace(3, 19, max(lengths), sum(lengths), 6, 2, 16, 2, 16)
            with patch.object(torch, "index_select", side_effect=AssertionError("read before admission")):
                with self.assertRaisesRegex(KVUnsupportedError, "workspace"):
                    backend.prepare_budgeted_dense(req, bound-1, phase=phase, execution=execution)
            out = backend.prepare_budgeted_dense(req, bound, phase=phase, execution=execution)()
            self.assertEqual(out.provider_metrics["workspace_bytes"], bound)
            self.assertEqual(out.provider_metrics["attention_batch_sizes"], (3,))
            self.assertEqual(out.provider_metrics["attention_operator_calls"], 1)
            torch.testing.assert_close(out.output.double(), oracle(req), rtol=.05, atol=.05)

    def test_alias_shared_page_wrong_bucket_or_tail_cannot_reach_gather(self):
        req = request((17, 18))
        rows = bucketed_rows(req)
        read = prepare_gather(req, rows)
        group, = plan_buckets((1, 1), (17, 18), phase="decode")
        with patch.object(torch, "index_select", side_effect=AssertionError("unsafe read")):
            for kw in (dict(indices=(1,1)), dict(indices=(0,2)), dict(max_kv=24), dict(kv_lengths=(18,17))):
                with self.assertRaises(KVUnsupportedError):
                    read(replace(group, **kw))
            with self.assertRaisesRegex(ValueError, "overlap"):
                prepare_gather(replace(req, value_pool_view=req.key_pool_view), rows)
            shared = ((rows[0].pages[0][0], 0, 16), rows[1].pages[1])
            for bad in (shared, (rows[1].pages[0], (0,1,3)), ((-1,0,16), rows[1].pages[1])):
                with self.assertRaises(KVUnsupportedError):
                    prepare_gather(req, (rows[0], replace(rows[1], pages=bad)))

    def test_pinned_page_generation_alias_and_owner_changes_rejected(self):
        req = request((17, 18))
        batch = req.batch_view
        ids = batch.flat_block_table.tolist()
        handles = tuple(SimpleNamespace(page_id=i, generation=2) for i in ids)
        owners = [SimpleNamespace(request_id=i, layer_lengths=[s],
                  block_table=SimpleNamespace(handles=handles[2*i:2*i+2]))
                  for i, s in enumerate((17, 18))]
        generation = torch.full((4,), 2, dtype=torch.int64)
        args = dict(vars(batch))
        args.pop("version")
        req = replace(req, batch_view=PagedBatchViewV2(**args, flat_page_generations=generation))
        manager = SimpleNamespace(attention_pins=[list(handles)])
        bound = bind_bucket_pages(req, owners, handles, 0, ownership=manager)
        self.assertEqual(bucketed_rows(bound), bucketed_rows(req))
        generation[0] = 1
        with self.assertRaisesRegex(KVUnsupportedError, "generation"):
            bucketed_rows(bound)
        generation[0] = 2
        reader = prepare_gather(bound, bucketed_rows(bound))
        manager.attention_pins[0] = list(handles)
        with self.assertRaisesRegex(KVUnsupportedError, "pins"):
            reader(plan_buckets((1, 1), (17, 18), phase="decode")[0])
        with self.assertRaises(KVUnsupportedError):
            bind_bucket_pages(req, owners, handles[::-1], 0)
        with self.assertRaises(KVUnsupportedError):
            bind_bucket_pages(req, owners[::-1], handles, 0)
