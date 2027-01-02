"""The event traces in this file are synthetic. No device operations."""
import unittest

from tools.practical_lifecycle import validate_lifecycle


def sample():
    steps = []
    events = []
    def add(name, **metadata):
        events.append(dict(sequence=len(events), host_ns=len(events)+10, tick=tick, name=name, **metadata))

    for tick in range(2):
        owner = 7 + tick
        s = dict(owners=[owner], q_lengths=[2], start_positions=[0], tick=tick, phase="prefill", stream=0,
                 tensors=[{"name":"logits"}])
        steps.append(s)
        p = dict(pool="A", logical_block=0, owner_id=owner, page_id=2, generation=1+tick)
        add("kv_allocate", **p)
        w = dict(transfer_id=f"runtime:{tick}:block", nbytes=16, slot=0, operation="layer",
                 phase=s["phase"], layer=0)
        add("weight_h2d_begin", **w, stream=10, reuse_event_id=5 if tick else None)
        add("weight_h2d_end", **w, stream=10, event_id=2)
        add("weight_wait", **w, stream=11, event_id=2)
        kw = dict(stream=11, pages=[p], layer=0)
        wr = dict(**kw, operation_id=f"write-{tick}", event_id=3)
        rd = dict(**kw, operation_id=f"read-{tick}", event_id=4)
        add("kv_write", **wr)
        if not tick:
            add("kv_stream_wait", **wr, target_stream=11)
        else:
            add("kv_wait", **wr)  # commit waited before the final layer's read
        add("kv_last_read", **rd)
        add("weight_retire", **w, stream=11, event_id=5)
        if not tick:
            add("kv_wait", **wr)
        add("kv_wait", **rd)
        add("kv_release", **p)
        add("vocab_head_input", stream=0, event_id=6, vocab_size=8)
        add("vocab_head_wait", stream=11, event_id=6)
        for tile in range(2):
            if tile:
                add("vocab_reuse", stream=10, event_id=9, slot=0)
            for part in range(2):
                start = 4*tile + part*2
                add("vocab_copy", stream=10, event_id=7+3*tile+part, tile=tile,
                    start=start, end=start+2, nbytes=128, slot=0)
            add("vocab_copy_wait", stream=11, event_id=8+3*tile, tile=tile, slot=0)
            add("vocab_retire", stream=11, event_id=9+3*tile, tile=tile, slot=0)
        add("vocab_drained", stream=0, event_id=12)
    return events, dict(steps=steps, layers=1, block_size=16, page_count=3,
                        vocab_size=8, head_storage="streamed")


class Lifecycle(unittest.TestCase):
    def test_commit_and_late_read_are_separate_dependencies(self):
        events, kw = sample()
        result = validate_lifecycle(events, **kw)
        self.assertTrue(result["passed"])
        self.assertFalse(result["qualification"])
        self.assertEqual(result["reuses"], 1)
        self.assertEqual(result["vocab_payload_bytes"], [512, 512])

    def test_any_missing_edge_fails(self):
        events, kw = sample()
        for i, event in enumerate(events):
            with self.subTest(i=i, name=event["name"]):
                with self.assertRaises(ValueError):
                    validate_lifecycle(events[:i]+events[i+1:], **kw)

    def test_misaligned_operations_and_page_generations(self):
        for name, changes in (
            ("weight_wait", {"stream":12}), ("weight_retire", {"slot":2}),
            ("kv_allocate", {"generation":8}), ("kv_last_read", {"event_id":3}),
            ("kv_stream_wait", {"target_stream":10}), ("vocab_reuse", {"event_id":8}),
            ("vocab_copy_wait", {"event_id":7}), ("vocab_copy", {"start":1}),
            ("weight_h2d_begin", {"phase":"decode"}), ("kv_release", {"owner_id":555}),
        ):
            events, kw = sample()
            next(e for e in events if e["name"] == name).update(changes)
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_lifecycle(events, **kw)

    def test_read_before_consume_or_after_retirement_fails(self):
        for target in ("weight_wait", "weight_retire"):
            events, kw = sample()
            i = next(i for i, e in enumerate(events) if e["name"] == target)
            events.insert(6 if target == "weight_wait" else 4, events.pop(i))
            for i, e in enumerate(events):
                e.update(sequence=i, host_ns=i+1)
            with self.subTest(target=target), self.assertRaises(ValueError):
                validate_lifecycle(events, **kw)

    def test_missing_vocabulary_and_kv(self):
        events, kw = sample()
        for prefix in ("kv_", "weight_", "vocab_"):
            partial = [e for e in events if not e["name"].startswith(prefix)]
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                validate_lifecycle(partial, **kw)


if __name__ == "__main__":
    unittest.main()
