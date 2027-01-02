"""CPU page ownership across an interrupted shared tail and another live append."""
from unittest import TestCase, main

import torch

from layer_streaming import KVLifecycleError, PagedKVRuntime
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv.api import RequestKVCacheV1


class InterleavedPages(TestCase):
    def work(self, runtime, owner, prefix, tokens):
        start, count = len(prefix), len(tokens)
        cache = RequestKVCacheV1(runtime, owner)
        meta = WorkItemMeta.capture("prefill", (owner,), (count,))
        cache.work_item_meta = meta
        positions = cache.create_work_positions("cpu")
        self.assertEqual(positions.tolist(), [list(range(start, start+count))])
        history = prefix + tokens
        for layer in (0, 1):
            k = torch.zeros(1, 1, count, 8, dtype=torch.bfloat16)
            v = k.clone()
            v[0, 0, :, 0] = torch.tensor(tokens) + layer
            cache.append_only(layer, k, v)
            self.assertEqual(owner.sequence_length, len(history) if layer else start)
            if not layer:
                self.assertEqual(owner.pending_append.completed_layers, {0})
            else:
                self.assertIsNone(owner.pending_append)
            values = runtime.store.layer_view(layer)[1]
            pages = owner.block_table.handles
            actual = [values[pages[i//16].page_id, 0, i%16, 0].item() for i in range(len(history))]
            self.assertEqual(actual, [x+layer for x in history])
            out = cache.attend(layer, k, position_ids=positions)
            expected = torch.zeros_like(out)
            expected[0, 0, :, 0] = torch.tensor(
                [sum(history[:i])/i+layer for i in range(start+1, len(history)+1)])
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            yield meta

    def test_shared_prefix_abort_and_page_reuse(self):
        for cut in (15, 16, 17):
            for overlap in (False, True):
                with self.subTest(cut=cut, overlap=overlap), PagedKVRuntime(
                    2, 1, 1, 8, 6, 16, device="cpu", dtype=torch.bfloat16, allow_reference=True
                ) as kv:
                    prefix = list(range(1, cut+1))
                    parent = kv.create_request(32, 11)
                    list(self.work(kv, parent, [], prefix))
                    child = kv.fork(parent, request_id=20)
                    original = tuple(parent.block_table.handles)
                    self.assertEqual(tuple(child.block_table.handles), original)
                    for h in original:
                        self.assertEqual(kv.page_pool.descriptor(h).ref_count, 2)
                    branch = self.work(kv, child, prefix, [43, 51])
                    stale = next(branch)
                    private = [h for h in child.block_table.handles if h not in original]
                    # Only full pages may still alias after a divergent append.
                    self.assertEqual(len(private), 2-cut//16)
                    self.assertEqual(tuple(parent.block_table.handles), original)
                    tail = self.work(kv, parent, prefix, [cut+1, cut+2])
                    if overlap:
                        next(tail)
                    kv.release(child)
                    self.assertIsNone(child.pending_append)
                    self.assertEqual(len(list(tail)), 1 if overlap else 2)
                    self.assertEqual(parent.sequence_length, cut+2)
                    self.assertEqual(kv.page_pool.free_pages, 4)
                    new = kv.create_request(64, 20)
                    with self.assertRaises(ValueError):
                        stale.check_owners((new,))
                    # Allocate every remaining slot, independent of free-list order.
                    list(self.work(kv, new, [], [31]*64))
                    # The live parent may have claimed a retired slot before the new owner.
                    reused = {h.page_id: h for st in (parent, new) for h in st.block_table.handles}
                    self.assertEqual(len(reused), 6)
                    for old in private:
                        self.assertNotEqual(reused[old.page_id].generation, old.generation)
                        with self.assertRaises(KVLifecycleError):
                            kv.page_pool.descriptor(old)
                    list(self.work(kv, parent, prefix+[cut+1, cut+2], [cut+3]))
                    kv.release(parent)
                    kv.release(new)
                    kv.page_pool.validate_invariants()
                    self.assertEqual(kv.page_pool.free_pages, 6)


if __name__ == "__main__":
    main(verbosity=2)
