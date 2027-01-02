"""Comparison rules only. Synthetic timings cannot qualify real hardware."""
from copy import deepcopy
import unittest

from tests.test_r1_rank_lease import topology
from tools.t08_client import _groups, _stages
from tools.t07_selection import POLICY, digest as pin
from tools.t08_large_review import compare
from tools.t08_profiles import long_case
from tools.t08_protocol import PERFORMANCE


def records():
    table = {}
    topo = dict(topology(2), layer_counts=[40, 40])
    for name in [*PERFORMANCE["order"], "latency"]:
        single = name in ("single-natural", "latency")
        width = 1 if name == "latency" else 4
        split = name in ("pp-split", "pp-pipeline")
        pipe = name == "pp-pipeline"
        ordered = dict(topo, ranks=topo["ranks"][:1], layer_counts=[80]) if single else deepcopy(topo)
        prompts = [list(range(i, i + 128)) for i in range(width)]
        case = long_case(prompts)
        if split:
            case["limits"].update(max_batch_requests=2, max_batch_tokens=256)
        profile = dict(model="large", device="cuda", large=True, scope="diagnostic", arm="D", fusions=[],
                       roles=["free-ordinary"], performance=True, joint=pipe, max_inflight=1 + int(pipe),
                       depth=2, topology=ordered, layer_counts=ordered["layer_counts"], cases=[case],
                       resident_prefix_layers=12)
        if pipe:
            profile.update(resident_prefix_layers=0, resident_layer_ids=list(range(12)))
        widths = [2, 2] if split else [width]
        tokens = [[i] * 64 for i in range(width)]
        sample = dict(requests=[dict(delivered_ids=seq, ttft_ns=4, tpot_ns=2.0) for seq in tokens],
                      prefill_widths=widths, decode_widths=widths*63, peak_inflight=1 + int(pipe))
        timing = dict(samples=[deepcopy(dict(sample, warmup=False, tokens_per_second=width)) for _ in range(3)],
                      warmups=[dict(sample, warmup=True)],
                      workload=pin([dict(prompt=t, max_new_tokens=64) for t in prompts]), output=pin(tokens))
        ident = dict(checkpoint="fixture", version="v", environment="test", wheel="package", precision=POLICY)
        groups = [[0, 1], [2, 3]] if split else [list(range(width))]
        grouping = [[list(g) for _ in range(64) for g in groups] for _ in range(4)]
        table[name] = dict(profile=profile, identity=ident, node="test", tip=pin(name), layers=80, session=name,
                           timing=timing, grouping=grouping)
    return table


class CompareLong(unittest.TestCase):
    def test_generation_and_token_join_precedes_comparison(self):
        n, length = PERFORMANCE["output_tokens"], PERFORMANCE["prompt_tokens"]
        clients = [dict(id=rid, epoch=index + 1, delivered_ids=list(range(n)))
                   for index, rid in enumerate((84, 7, 90, 34))]
        events = [dict(event="admitted", request_id=c["id"], epoch=c["epoch"]) for c in clients]
        commits = {}
        for turn in range(n):
            for pair in (clients[:2], clients[2:]):
                microbatch = len(commits)
                start, q = (length+turn-1, 1) if turn else (0, length)
                work = dict(step=turn, microbatch=microbatch, phase="decode" if turn else "prefill",
                            ids=[c["id"] for c in pair], epochs=[c["epoch"] for c in pair],
                            starts=[start]*2, lengths=[q]*2)
                commits[microbatch] = dict(work, tokens=[turn]*2)
                events.extend([dict(work, event="stage_start"), dict(work, event="stage_done")])
                events.extend(dict(event="token", id=c["id"], epoch=c["epoch"], token=turn,
                                   position=start+q-1, microbatch=microbatch) for c in pair)
        _stages(events, commits)
        self.assertEqual(_groups(events, commits, clients, range(len(commits))), [[0, 1], [2, 3]]*n)
        for key, invalid in (("epochs", [2, 1]), ("starts", [0, 1]), ("lengths", [length-1, length]),
                             ("ids", [84, 84]), ("tokens", [0, 3]), ("phase", "decode")):
            bad = commits.copy()
            bad[0] = dict(commits[0], **{key: invalid})
            with self.assertRaises(ValueError):
                _groups(events, bad, clients, range(len(bad)))
        for field, bad in (("microbatch", 1), ("epoch", 2), ("position", length), ("token", 1)):
            tampered = deepcopy(events)
            token = next(e for e in tampered if e["event"] == "token")
            token[field] = bad
            with self.assertRaises(ValueError):
                _groups(tampered, commits, clients, range(len(commits)))
        events[0]["epoch"] = 2
        with self.assertRaises(ValueError):
            _stages(events, commits)

    def test_split_members_and_order_must_match_by_round(self):
        for sample, offset in ((0, 0), (1, 8), (3, 126)):
            for groups in ([[0, 2], [1, 3]], [[1, 0], [2, 3]], [[2, 3], [0, 1]]):
                rows = records()
                rows["pp-pipeline"]["grouping"][sample][offset:offset+2] = groups
                with self.assertRaisesRegex(ValueError, "actual split membership"):
                    compare(rows)
                # No fixed owner split is mandated, only a paired comparison.
                rows["pp-split"]["grouping"][sample][offset:offset+2] = groups
                compare(rows)
        rows = records()
        for kind in ("pp-split", "pp-pipeline"):
            rows[kind]["grouping"][0][0][0] = 2
        with self.assertRaisesRegex(ValueError, "repeated owner"):
            compare(rows)
        del rows["pp-split"]["grouping"]
        with self.assertRaisesRegex(ValueError, "raw timing groups"):
            compare(rows)

    def test_latency_is_separate_and_aliases_match(self):
        rows = records()
        answer = compare(rows)
        self.assertEqual(len(answer["latency"]), 3)
        self.assertEqual(list(answer["throughput"]), PERFORMANCE["order"])
        self.assertFalse(answer["qualification"])
        rows.pop("latency")
        self.assertNotIn("latency", compare(rows))
        rows.pop("pp-split")
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            compare(rows)

    def test_changed_controls(self):
        for change in (dict(depth=0), dict(resident_layer_ids=list(range(1, 13))),
                       dict(fusions=["qkv"]), dict(max_inflight=3), dict(joint=False),
                       dict(rank_options=[{}, {"communication_bytes": 4096}])):
            rows = records()
            rows["pp-pipeline"]["profile"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(rows)
        for key in ("precision", "checkpoint", "version", "wheel", "environment"):
            rows = records()
            rows["single-natural"]["identity"][key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(rows)
        rows = records()
        one = rows["pp-natural"]["profile"]
        one["layer_counts"] = one["topology"]["layer_counts"] = [41,39]
        with self.assertRaisesRegex(ValueError, "PP cuts"):
            compare(rows)
        rows = records()
        t = rows["pp-natural"]["profile"]["topology"]
        t["ranks"].reverse()
        with self.assertRaisesRegex(ValueError, "allocation"):
            compare(rows)

    def test_arrival_and_outputs(self):
        rows = records()
        rows["pp-split"]["profile"]["cases"][0]["requests"][0]["admit_tick"] = 1
        with self.assertRaisesRegex(ValueError, "arrivals"):
            compare(rows)
        # A coherent alternative workload passes its own group test, yet fails
        # the signed four-way relation even after recalculating the digest.
        rows = records()
        one = rows["pp-natural"]
        prompts = [list(range(i, i+128)) for i in range(4,8)]
        one["profile"]["cases"] = [long_case(prompts)]
        one["timing"]["workload"] = pin([dict(prompt=t, max_new_tokens=64) for t in prompts])
        with self.assertRaisesRegex(ValueError, "paired prompts"):
            compare(rows)
        rows = records()
        tm = rows["pp-natural"]["timing"]
        for sample in tm["warmups"] + tm["samples"]:
            sample["requests"][0]["delivered_ids"][0] += 1
        tm["output"] = pin([r["delivered_ids"] for r in tm["samples"][0]["requests"]])
        with self.assertRaisesRegex(ValueError, "delivered tokens"):
            compare(rows)

    def test_missing_or_falsely_labeled_samples(self):
        rows = records()
        rows["pp-pipeline"]["timing"]["samples"].pop()
        with self.assertRaisesRegex(ValueError, "repetitions"):
            compare(rows)
        for key, value in (("prefill_widths", [4]), ("decode_widths", [2, 2]), ("peak_inflight", 1)):
            rows = records()
            rows["pp-pipeline"]["timing"]["warmups"][0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "shape"):
                compare(rows)
        rows = records()
        rows["pp-natural"]["session"] = rows["pp-split"]["session"]
        with self.assertRaisesRegex(ValueError, "reused"):
            compare(rows)
