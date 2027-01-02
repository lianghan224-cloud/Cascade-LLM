"""Offline validation fixtures, independent of torch, CUDA or qualification."""
from copy import deepcopy
from unittest import TestCase

from tools.practical_device_evidence import validate_gemm_shapes
from tools.t06_gemm_proof import synthetic_plan


def fixture_plan(outputs=(1, 0, 1), *, fusions=(), device="cpu"):
    return synthetic_plan(layers=1, geometry=(4, 2, 4), hidden=24, intermediate=32, vocab=11,
                          storage="streamed", mode="packed_live_rows", chunk_rows=4, slot_bytes=384,
                          steps=[("prefill", (31, 7, 5), (3, 2, 1), outputs)], device=device,
                          fusions=fusions)


def fixture():
    step = dict(phase="prefill", tick=0, thread=2, started_ns=3, ended_ns=7,
                owners=[31, 7, 5], q_lengths=[3, 2, 1], tensors=[
                    dict(name="logits", owner=rid, shape=[1, 11]) for rid in (31, 5)])
    events = []
    for op, n, k in (("q_proj", 16, 24), ("k_proj", 8, 24), ("v_proj", 8, 24),
                     ("o_proj", 24, 16), ("gate_proj", 32, 24), ("up_proj", 32, 24),
                     ("down_proj", 24, 32), ("lm_head", 8, 24), ("lm_head", 3, 24)):
        head = op == "lm_head"
        shape = [2] if head else [1, 6]
        events.append(dict(name="dense_gemm", phase="prefill", tick=0, thread=2, host_ns=4,
                           layer=None if head else 0, operation=op, mode="packed_live_rows",
                           logical_width=3, owner_ids=[31, 5] if head else step["owners"].copy(),
                           rows_per_owner=[1, 1] if head else step["q_lengths"].copy(),
                           b=None if head else 1, t=None if head else 6, m=shape[-1], n=n, k=k,
                           input_shape=[*shape, k], weight_shape=[n, k], output_shape=[*shape, n],
                           dtype="torch.bfloat16", device="cpu", storage="streamed" if head else None,
                           vocab_start=(0 if n == 8 else 8) if head else None))
    return dict(device="cpu", gemm_schema="cascade.dense.linear.v1", geometry=[4, 2, 4],
                hidden_size=24, vocab_size=11, layers=1, steps=[step], events=events)


class ReplayDenseGemm(TestCase):
    def test_coverage_of_live_rows_and_incomplete_tail(self):
        base = fixture()
        self.assertEqual(validate_gemm_shapes(base, "streamed", plan=fixture_plan()), dict(
            transformer_calls=7, head_calls=2, max_owners_per_call=3, mode="packed_live_rows"))
        for index, key, value in ((0, "b", 3), (3, "k", 24), (2, "m", 8), (1, "logical_width", 1),
                                  (0, "rows_per_owner", [2, 3, 1]), (0, "owner_ids", [7, 31, 5]),
                                  (4, "input_shape", [3, 2, 24]), (6, "weight_shape", [24, 31]),
                                  (7, "vocab_start", 4), (8, "m", 3), (7, "owner_ids", [7, 5]),
                                  (8, "mode", "requestwise"), (8, "thread", 3), (0, "host_ns", 8)):
            doc = deepcopy(base)
            doc["events"][index][key] = value
            with self.subTest(index=index, field=key), self.assertRaises(ValueError):
                validate_gemm_shapes(doc, plan=fixture_plan())
        for events in ([], base["events"][:-1], base["events"][1:], base["events"]*2):
            with self.assertRaises(ValueError):
                validate_gemm_shapes(dict(base, events=events), plan=fixture_plan())

    def test_no_output_chunk_must_not_project(self):
        doc = fixture()
        doc["steps"][0]["tensors"] = []
        with self.assertRaises(ValueError):
            validate_gemm_shapes(doc, plan=fixture_plan((0, 0, 0)))
        del doc["events"][-2:]
        self.assertEqual(validate_gemm_shapes(doc, plan=fixture_plan((0, 0, 0)))["head_calls"], 0)
