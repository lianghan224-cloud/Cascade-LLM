"""Deterministic trace fragments. The pure reader never probes CUDA."""
from copy import deepcopy
from unittest import TestCase

from tools.t08_kv_receipts import KVReceipts, checked_cpu_pages


def page(owner, logical, block, generation=1):
    return dict(page_id=block, generation=generation, logical_block=logical, owner_id=owner, pool="aa147e6a036b4ce8af6aad54bae913ad")


def stage(initial=True):
    a, b = page(8, 0, 5), page(8, 1, 3)
    ops = []
    if initial:
        job = dict(ids=[8], starts=[0], lengths=[4])
        done = dict(kv_pages=[[[5, 1]]])
        visible = [a]
        epoch = 1
    else:
        job = dict(ids=[8], starts=[4], lengths=[1])
        done = dict(kv_pages=[[[5, 1], [3, 1]]])
        visible = [a, b]
        epoch = 9

    def tap(point, **kw):
        ops.append(dict(point=point, event="tap", **deepcopy(kw)))

    tap("kv_allocate", **visible[-1])
    write = dict(layer=0, stream=3, event_id=12, operation_id=f"kv-append-{epoch}", pages=visible[-1:])
    tap("kv_write", **write)
    if initial:
        tap("kv_stream_wait", target_stream=3, **write)
    else:
        tap("kv_wait", **write)
        epoch += 1
        tap("kv_wait", layer=0, stream=3, event_id=13, operation_id="kv-attention_layer_0-2", pages=[a])
        epoch += 1
    tap("kv_last_read", layer=0, stream=3, event_id=13,
        operation_id=f"kv-attention_layer_0-{epoch+1}", pages=visible)
    ops.append(dict(event="attention_route",
                    route=dict(layer=0, completion_fence_id=f"kv-attention_call-{epoch+2}")))
    return ops, job, done


class KVLedger(TestCase):
    @staticmethod
    def verify(first, second):
        state, lanes = KVReceipts(), {}
        for ops, job, done in (first, second):
            state.stage(ops, job, done, 4, 1, lanes, (1, 3))
        return state

    def test_direct_or_stream_wait_and_observed_cross_ticket_drain(self):
        first, second = stage(), stage(False)
        live = self.verify(first, second)
        self.assertEqual(live.events, {("kv_write", 0):12, ("kv_last_read", 0):13})
        self.assertEqual(live.epoch, 13)
        drain = dict(first[0][1], point="kv_wait")
        first[0].append(drain)
        self.verify(first, second)
        first[0].append(drain)
        with self.assertRaises(ValueError):
            self.verify(first, second)

    def test_unbound_wait_alias_and_extra_drain(self):
        for change in (lambda rows: rows[1].update(event_id=True),
                       lambda rows: rows[2].update(target_stream=2),
                       lambda rows: rows[2].update(event_id=7),
                       lambda rows: rows[2].update(operation_id="kv-append-999"),
                       lambda rows: rows.insert(3, dict(rows[1], point="kv_wait")),
                       lambda rows: rows.pop(2),
                       lambda rows: rows[3].update(stream=2),
                       lambda rows: rows[3].update(layer=1),
                       lambda rows: rows[3].update(event_id=12),
                       lambda rows: rows[3].update(operation_id="kv-append-2"),
                       lambda rows: rows[4]["route"].update(completion_fence_id="kv-attention_call-5")):
            first = stage()
            change(first[0])
            with self.assertRaises(ValueError):
                self.verify(first, stage(False))

    def test_paged_prefix_events_and_epochs(self):
        for change in (lambda rows: rows.pop(0),
                       lambda rows: rows[0].update(generation=True),
                       lambda rows: rows[0].update(logical_block=0),
                       lambda rows: rows[0].update(pool="other"),
                       lambda rows: rows[1].update(pages=rows[4]["pages"]),
                       lambda rows: rows[3]["pages"][0].update(page_id=3),
                       lambda rows: rows[4].update(event_id=18),
                       lambda rows: rows[4]["pages"].reverse(),
                       lambda rows: rows[4]["pages"][1].update(owner_id=9),
                       lambda rows: rows[4].update(pages=rows[1]["pages"])):
            second = stage(False)
            change(second[0])
            with self.assertRaises(ValueError):
                self.verify(stage(), second)
        second = stage(False)
        second[0][4]["operation_id"] = "kv-attention_layer_0-11"
        second[0][5]["route"]["completion_fence_id"] = "kv-attention_call-12"
        with self.assertRaises(ValueError):
            self.verify(stage(), second)

    def test_no_drain_between_read_and_route(self):
        second = stage(False)
        ops = second[0]
        earlier = ops.pop(3)
        ops[3]["operation_id"] = "kv-attention_layer_0-11"
        ops.insert(4, earlier)
        with self.assertRaisesRegex(ValueError, "interrupted KV read"):
            self.verify(stage(), second)

    def test_cpu_reuse_requires_new_generation(self):
        limits = dict(page_size=4, page_count=2)

        def batch(epoch):
            return [dict(event="admitted", request_id=0, epoch=epoch),
                    dict(event="stage_start", ids=[0], starts=[0], lengths=[3], epochs=[epoch]),
                    dict(event="tap", point="kv_allocate", **page(0, 0, 1, epoch)),
                    dict(event="stage_done", ids=[0], kv_lengths=[3], kv_pages=[[[1, epoch]]]),
                    dict(event="terminal", id=0, epoch=epoch, free_pages=2)]

        for pool in ("a", "a"*32, "aa147e6a036b4ce8af6aad54bae913ad".upper()):
            altered = batch(1)
            altered[2]["pool"] = pool
            with self.assertRaises(ValueError):
                list(checked_cpu_pages(altered, limits))
        valid = batch(1)+batch(2)
        self.assertEqual(list(checked_cpu_pages(valid, limits)), valid)
        for change in (lambda rows: rows[2].update(generation=1),
                       lambda rows: rows[3].update(kv_pages=[[[1,1]]]),
                       lambda rows: rows[2].update(point="kv_release"),
                       lambda rows: rows[2].update(pool="invalid"),
                       lambda rows: rows[3].update(kv_lengths=[4]),
                       lambda rows: rows[4].update(free_pages=1),
                       lambda rows: rows.pop(2)):
            altered = batch(2)
            change(altered)
            with self.assertRaises(ValueError):
                list(checked_cpu_pages(batch(1)+altered, limits))
        altered = batch(2)
        altered[2]["generation"] = 1
        altered[3]["kv_pages"] = [[[1,1]]]
        with self.assertRaises(ValueError):
            list(checked_cpu_pages(batch(1)+altered, limits))
