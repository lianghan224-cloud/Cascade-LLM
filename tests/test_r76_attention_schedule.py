"""Ownership, phase, GQA and probability support are tested on the actual CPU KV paths."""
import math
import unittest

import torch

from layer_streaming.attention.paged import bucketed_sdpa as physical
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import PagedKVRuntime
from layer_streaming.kv.api import FixedBatchKVCache, RequestKVCacheV1
from layer_streaming.kv.errors import KVCapacityError
from layer_streaming.kv.ragged_api import RaggedBatchKVCache

SEED = 623409


def runtime(heads, kv, dim, page, count):
    return PagedKVRuntime(layer_count=1, num_query_heads=heads, num_kv_heads=kv, head_dim=dim,
                          page_count=count, page_size=page, dtype=torch.bfloat16, device="cpu",
                          allow_reference=True)


class CacheBoundaryTest(unittest.TestCase):
    def test_id_and_capacity_are_host_indices(self):
        with runtime(1, 1, 8, 16, 2) as cache:
            live = cache.create_request(32, 1)
            for wrong in (True, 1.5, 1.0, "1", torch.tensor(1)):
                with self.subTest(coordinate="lookup", wrong=wrong), self.assertRaises(ValueError):
                    cache.request(wrong)
                with self.subTest(coordinate="capacity", wrong=wrong), self.assertRaises(ValueError):
                    cache.create_request(wrong, 9)
            self.assertIs(cache.request(1), live)
            cache.release(live)
            for wrong in (True, 1.5, 1.0, "1", torch.tensor(1)):
                with self.subTest(coordinate="create", wrong=wrong), self.assertRaises(ValueError):
                    cache.create_request(32, wrong)
            with self.assertRaises(KVCapacityError):
                cache.create_request(33, 2)

    def test_explicit_then_automatic_request_and_reuse(self):
        with runtime(1, 1, 8, 16, 4) as cache:
            owner = cache.create_request(17, 1)
            old = WorkItemMeta.capture("prefill", [owner], [1])
            adjacent = cache.create_request(17)
            self.assertNotEqual(owner.request_id, adjacent.request_id)
            self.assertIs(cache.request(1), owner)
            with self.assertRaises(ValueError):
                cache.create_request(17, 1)
            cache.release(owner)
            next_owner = cache.create_request(17, 1)
            with self.assertRaises(ValueError):
                old.check_live((next_owner,))
            cache.release(next_owner)
            cache.release(adjacent)

    def test_gqa_integer_counts_across_all_adapters(self):
        for g in (1, 3):
            for adapter in (RequestKVCacheV1, FixedBatchKVCache, RaggedBatchKVCache):
                with runtime(g, 1, 8, 16, 2) as cache:
                    owner = cache.create_request(17, 11)
                    a = adapter(cache, owner if adapter is RequestKVCacheV1 else (owner,))
                    if adapter is RaggedBatchKVCache:
                        a.work_item_meta = WorkItemMeta.capture("prefill", [owner], [1])
                        a.set_work_item((1,))
                    q = torch.zeros(1, g, 1, 8, dtype=torch.bfloat16)
                    kv = q[:, :1].contiguous()
                    pos = torch.zeros(1, 1, dtype=torch.long)
                    a.append_only(0, kv, kv)
                    for wrong in (g+0.5, str(g), torch.tensor(g), True, g+1):
                        with self.subTest(groups=g, adapter=adapter.__name__, wrong=wrong), self.assertRaises(ValueError):
                            a.attend(0, q, kv_groups=wrong, position_ids=pos)
                    with self.subTest(groups=g, adapter=adapter.__name__):
                        self.assertTrue(torch.equal(a.attend(0, q, kv_groups=g, position_ids=pos), q))
                        self.assertEqual(cache.dispatcher.routing_summary()["total_calls"], 1)
                    cache.release(owner)


def probes(page, heads, kv, d, owner):
    # The first n value columns are the identity. Output exposes each key's probability
    # directly. The final column independently marks the KV head and request owner.
    n = page + 5
    rng = torch.Generator().manual_seed(SEED+owner)
    q, k = [(torch.randn((n, h, d), generator=rng)/2).bfloat16() for h in (heads, kv)]
    value = torch.zeros(n, kv, d, dtype=torch.bfloat16)
    value[:, :, :n] = torch.eye(n, dtype=value.dtype)[:, None]
    value[:, :, -1] = (owner*kv + torch.arange(kv)).float()/16
    group = torch.arange(heads) // (heads // kv)
    logits = torch.einsum("thd,shd->ths", q.double(), k.double()[:, group]) / math.sqrt(d)
    logits.masked_fill_(torch.ones(n, n, dtype=torch.bool).triu(1)[:, None], -torch.inf)
    probs = logits.softmax(-1)
    # Neither native product attention nor a second CUDA softmax is an oracle.
    for i in (0, page-1, page, n-1):
        for h in range(heads):
            dot = [math.fsum(a*b for a,b in zip(q[i,h].tolist(), k[j,group[h]].tolist()))
                   / math.sqrt(d) for j in range(i+1)]
            weights = [math.exp(x-max(dot)) for x in dot]
            self_normalized = [x / math.fsum(weights) for x in weights]
            torch.testing.assert_close(probs[i,h,:i+1], torch.tensor(self_normalized, dtype=torch.float64),
                                       atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(probs.sum(-1), torch.ones(n, heads, dtype=torch.float64), atol=1e-12, rtol=0)
    gold = torch.einsum("ths,shd->thd", probs, value.double()[:, group])
    return q, k, value, gold


def check_output(actual, gold, n):
    y = actual.double()
    torch.testing.assert_close(y, gold, atol=.008, rtol=.008)
    torch.testing.assert_close(y[..., :n].sum(-1), torch.ones_like(y[..., 0]), atol=.008, rtol=0)
    assert torch.equal(y[..., :n] > 0, gold[..., :n] > 0), "incorrect live key set"
    assert torch.equal(y[..., -1], gold[..., -1].bfloat16().double()), "wrong KV head or owner"


class GeneratedSuffixTest(unittest.TestCase):
    def test_cut_order_restore_and_cold_reuse(self):
        for page, heads, kv, d in ((16, 3, 1, 24), (16, 4, 4, 24), (32, 6, 2, 40)):
            fixture = [probes(page, heads, kv, d, i) for i in range(3)]
            with runtime(heads, kv, d, page, 6) as cache:
                for tail in (1, 2, 3):
                    for variant in ("whole", "tail", "split", "reordered"):
                        config = (page, heads, kv, d, tail, variant)
                        with self.subTest(seed=SEED, geometry=config):
                            self.run_schedule(cache, fixture, config)

    def run_schedule(self, cache, fixture, config):
        p, h, b, d, tail, variant = config
        # Same owner and tail, with one varying total and one varying cut.
        ids = (0,) if variant == "whole" else ((2, 0, 1) if variant == "reordered" else (0, 1, 2))
        totals = [p+1, p+tail, p+3]
        endings = [tail, 1, 2]
        steps = [[totals[i] for i in ids]]
        if variant != "whole":
            steps = [[totals[i]-endings[i] for i in ids], [endings[i] for i in ids]]
            if variant != "tail":
                steps = [[x-1 for x in steps[0]], [1]*len(ids), steps[-1]]
        steps.append([1]*len(ids))
        states = tuple(cache.create_request(p+5, 11+i) for i in ids)
        prior = [0]*len(ids)
        for index, lengths in enumerate(steps):
            phase = "decode" if index+1 == len(steps) else "prefill"
            ends = [x+y for x, y in zip(prior, lengths)]
            meta = WorkItemMeta.capture(phase, states, lengths)
            ragged = RaggedBatchKVCache(cache, states)
            ragged.work_item_meta = meta
            ragged.set_work_item(lengths)
            positions = ragged.create_work_positions("cpu")
            self.assertEqual(positions.tolist(), [[t for x,y in zip(prior, ends) for t in range(x,y)]])
            q, k, v, gold = [torch.cat([fixture[i][kind][x:y] for i,x,y in zip(ids,prior,ends)])
                              for kind in range(4)]
            def heads_first(t):
                return t.transpose(0, 1).unsqueeze(0).contiguous()
            ragged.append_only(0, heads_first(k), heads_first(v))
            y = ragged.attend(0, heads_first(q), kv_groups=h//b, position_ids=positions)
            actual = y.squeeze(0).transpose(0, 1)
            check_output(actual, gold, p+5)
            self.assertEqual([s.sequence_length for s in states], ends)
            expected_phase = ("decode" if phase == "decode" else "full_prefill" if index == 0 else "short_suffix")
            self.assertEqual(cache.dispatcher.last_decision["workload"], expected_phase)
            def gather(bucket):
                return tuple(torch.nn.utils.rnn.pad_sequence([fixture[ids[j]][kind][:ends[j]]
                             for j in bucket.indices], batch_first=True) for kind in (1,2))
            batches = physical.plan_buckets(lengths, ends, phase=phase)
            grouped = physical.execute_bucketed(q, batches, gather, owner_ids=ids, phase=phase)
            check_output(grouped, gold, p+5)
            prior = ends
        for owner in reversed(states):
            cache.release(owner)
        cache.quiesce()
        report = cache.profile_stats()
        self.assertEqual(report["active_requests"], 0)
        self.assertEqual(report["page_allocations"], report["page_releases"])
        self.assertEqual(report["pending_attention_fences"], 0)
        self.assertEqual(report["pending_append_fences"], 0)

    def test_wrong_upper_left_suffix_is_detected(self):
        q, k, v, gold = probes(16, 3, 1, 24, 2)
        for suffix in (1, 2, 3):
            # A deliberately wrong first-row instead of last-row visibility.
            with self.subTest(width=suffix), self.assertRaises(AssertionError):
                check_output(gold[:suffix], gold[-suffix:], len(q))


if __name__ == "__main__":
    unittest.main(verbosity=2)
