"""Individual negative controls never share a live namespace with another negative case."""
from dataclasses import replace
from enum import IntEnum
from types import SimpleNamespace as NS
import unittest

import torch

from layer_streaming.attention.paged.bucketed_kv import prepare_gather
from layer_streaming.attention.paged.bucketed_sdpa import plan_buckets
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.errors import KVCapacityError, KVUnsupportedError
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.kv.request_table import RequestTable


class AdjacentGeometryTest(unittest.TestCase):
    def test_fresh_owner_namespaces(self):
        class Key(IntEnum):
            START = 0
            ONE = 1
        for owner in Key:
            for wrong in (bool(owner), int(owner)+.25, float(owner), str(int(owner)), torch.tensor(int(owner))):
                for operation in ("create", "get", "request", "pop", "contains"):
                    with self.subTest(owner=owner, alias=repr(wrong), operation=operation):
                        table = RequestTable(16, 2, 1)
                        if operation == "create":
                            with self.assertRaises(ValueError):
                                table.create(17, wrong)
                            self.assertEqual(len(table), 0)
                        else:
                            live = table.create(17, owner)
                            lookup = table.__contains__ if operation == "contains" else getattr(table, operation)
                            with self.assertRaises(ValueError):
                                lookup(wrong)
                            self.assertIs(table.request(owner), live)
                        if owner == Key.ONE and operation == "create":
                            with self.assertRaises(ValueError):
                                table.create(wrong, owner)

    def test_host_capacity_around_exact_integer_limit(self):
        # Metadata only, no storage at this scale. A floating division loses a token.
        pages = 1 << 50
        for length in ((pages << 4) - 1, pages << 4):
            self.assertEqual(RequestTable(16, pages, 1).create(length).block_table.max_length, length)
        with self.assertRaises(KVCapacityError):
            RequestTable(16, pages, 1).create((pages << 4) + 1)

    def test_owner_cancellation_and_physical_page_reuse(self):
        with PagedKVRuntime(layer_count=2, num_query_heads=2, num_kv_heads=1, head_dim=8, page_count=2,
                            page_size=16, device="cpu", allow_reference=True) as kv:
            old = kv.create_request(17, 1)
            stale = WorkItemMeta.capture("prefill", (old,), (17,))
            values = torch.ones((17, 1, 8), dtype=torch.bfloat16)
            kv.append((old,), 0, values, values, (17,))
            self.assertIsNotNone(old.pending_append)
            kv.release(old)  # Abort between layers with a partial page. Reuse the same two physical pages.
            new = kv.create_request(17, 1)
            with self.assertRaises(ValueError):
                stale.check_live((new,))
            cache = RaggedBatchKVCache(kv, (new,))
            for phase, width in (("prefill", 15), ("prefill", 1), ("decode", 1)):
                cache.work_item_meta = WorkItemMeta.capture(phase, (new,), (width,))
                cache.set_work_item((width,))
                pos = cache.create_work_positions("cpu")
                key = values[:width].transpose(0, 1).unsqueeze(0)
                for layer in range(2):
                    v = key * -(layer+1)
                    cache.append_only(layer, key, v)
                    y = cache.attend(layer, key.expand(1, 2, width, 8), kv_groups=2, position_ids=pos)
                    torch.testing.assert_close(y, v.expand_as(y), rtol=0, atol=0)
            kv.release(new)
            kv.quiesce()
            profile = kv.profile_stats()
            self.assertEqual((profile["page_allocations"], profile["page_releases"]), (4, 4))
            self.assertEqual(profile["active_requests"], 0)

    def test_pinned_bucket_checks_lengths_before_any_read(self):
        for span in (15, 16, 17):
            with self.subTest(span=span):
                k = torch.arange(2*16*8, dtype=torch.float32).view(2, 1, 16, 8)
                request = NS(key_pool_view=k, value_pool_view=-k, num_kv_heads=1, page_size=16, head_dim=8)
                pages = tuple((i, i, min(16, span-16*i)) for i in range((span+15)//16))
                read = prepare_gather(request, (NS(visible_length=span, query_length=1, pages=pages),))
                b, = plan_buckets((1,), (span,), phase="decode")
                self.assertTrue(torch.equal(read(b)[0].view(span,8), k.view(32,8)[:span]))
                for field, alias in (("q_lengths", (True,)), ("kv_lengths", (float(span),)),
                                     ("kv_pad", 0.0), ("max_q", True)):
                    with self.subTest(field=field), self.assertRaises(KVUnsupportedError):
                        read(replace(b, **{field: alias}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
