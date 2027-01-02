"""Observed fusion ABI checks. Synthetic Native descriptors never execute a CUDA kernel."""
from collections import defaultdict
from copy import deepcopy
import json
from math import prod
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

from layer_streaming.dense_fusion import NAMES
from layer_streaming.entry_manifest import CPU_CAP_ENV
from layer_streaming.fused_head_kernel import identity
from layer_streaming.pipeline_rank import build_pipeline_rank, plan_pipeline_rank
from tests.test_t08_rank_local import weights
from tools.t08_archive_physical import check_rank
from tools.t08_model import prepare
from tools.t08_physical import _Transfers, _head, _vocab_work, verify
from tools.t08_plan import placement
from tools.t08_worker import _layout, _limits, run_rank


def _view(*shape):
    return dict(shape=list(shape), stride=[prod(shape[i+1:]) for i in range(len(shape))])


class FusionReceipts(TestCase):
    def test_vocabulary_wait_and_last_consumer_across_tail_slots(self):
        plan = NS(geometry=NS(hidden_size=32,vocab_size=11),
                  vocab=NS(chunk_rows=2,stream_embedding=True,stream_lm_head=True))
        stage = NS(plan=plan, rank=0, topology=[0], device=NS(type="cuda"), options=dict(slots=2))
        tiles = ((0,4),(4,4),(8,3))
        rows = [dict(event="inputs")]
        def tap(point, stream, event, **kwargs):
            rows.append(dict(event="tap", point="vocab_"+point, stream=stream,event_id=event,time_ns=1,**kwargs))
        def check(records, projected=tiles):
            taps = defaultdict(list)
            for row in records:
                if row["event"] == "tap":
                    taps[row["point"]].append(row)
            return _vocab_work(stage,dict(lengths=[2,3]),taps,projected,order=records,transfers=_Transfers())
        tap("embedding_ready",10,1,nbytes=320)
        tap("embedding_wait",11,1)
        rows.extend([dict(event="gemm",operation="qkv"), dict(event="tap",point="rank_transfer")])
        self.assertEqual(check(rows,()),320)
        tap("head_input",0,2,vocab_size=11)
        tap("head_wait",11,2)
        for tile,(start,width) in enumerate(tiles):
            slot = tile%2
            if tile == 2:
                tap("reuse",10,20,slot=slot)
            for part in range(start,start+width,2):
                end = min(start+width,part+2)
                tap("copy",10,3+part,slot=slot,tile=tile,start=part,end=end,nbytes=(end-part)*64)
            tap("copy_wait",11,3+part,slot=slot,tile=tile)
            rows.append(dict(event="fusion",name="final_head",detail=dict(vocab_start=start)))
            rows.append(dict(event="gemm",operation="lm_head",vocab_start=start))
            tap("retire",11,20+tile,slot=slot,tile=tile)
        tap("drained",0,22)
        rows.append(dict(event="candidate_ready"))
        self.assertEqual(check(rows),16*64)
        for point,shift in (("embedding_wait",1),("head_input",-1),("copy_wait",1),("retire",-1),("drained",1)):
            for index,row in enumerate(rows):
                if row.get("point") == "vocab_"+point:
                    bad = deepcopy(rows)
                    bad.insert(index+shift,bad.pop(index))
                    with self.subTest(point=point,index=index), self.assertRaises(ValueError):
                        check(bad)

    def test_transfer_slots_span_tickets_and_enclose_every_projection(self):
        units = [NS(layer_id=1, operation=op, unit_id="layer1."+op) for op in ("qkv","o_proj","gate_up")]
        def tap(point, slot, event=None, reuse=None):
            copy = point.startswith("h2d")
            return dict(event="tap", point="weight_"+point, slot=slot, event_id=event,
                        reuse_event_id=reuse, stream=41 if copy else 42, thread=3 if copy else 2)
        def gemm(op):
            return dict(event="gemm", layer=1, operation=op)
        def ticket(prev):
            # The next slot may be prefetched before the active slot is consumed.
            return [
                tap("h2d_begin",0,reuse=16 if prev else None), tap("h2d_end",0,11), tap("wait",0,11),
                tap("h2d_begin",1,reuse=14 if prev else None), tap("h2d_end",1,13),
                gemm("q_proj"), gemm("k_proj"), gemm("v_proj"), tap("retire",0,12),
                tap("h2d_begin",0,reuse=12), tap("wait",1,13), gemm("o_proj"),
                tap("retire",1,14), tap("h2d_end",0,15), tap("wait",0,15), gemm("gate_up"),
                tap("retire",0,16), dict(event="tap", point="rank_transfer")]
        def check(history, rows):
            taps = defaultdict(list)
            for row in rows:
                if row["event"] == "tap":
                    taps[row["point"]].append(row)
                row["time_ns"] = 100
            history.check(rows, taps, units)
        prior = _Transfers()
        check(prior, ticket(False))
        check(deepcopy(prior), ticket(True))
        for left, right in ((1,2), (7,8), (8,9), (11,12), (16,17)):
            rows = ticket(True)
            rows[left], rows[right] = rows[right], rows[left]
            with self.subTest(order=(left,right)), self.assertRaisesRegex(ValueError,"out of order"):
                check(deepcopy(prior), rows)
        for i, change in ((0,dict(reuse_event_id=None)), (3,dict(reuse_event_id=16)),
                          (9,dict(reuse_event_id=12.0)), (0,dict(event_id=1)), (1,dict(thread=2)),
                          (2,dict(event_id=11.0)), (4,dict(stream=41.0)), (8,dict(reuse_event_id=11)),
                          (10,dict(stream=41)), (12,dict(event_id=19))):
            rows = ticket(True)
            rows[i].update(change)
            with self.subTest(index=i,fields=change), self.assertRaises(ValueError):
                check(deepcopy(prior), rows)
        rows = ticket(False)
        rows[1]["event_id"] = rows[2]["event_id"] = 12
        with self.assertRaisesRegex(ValueError, "aliased"):
            check(_Transfers(), rows)

    def test_cooperative_first_and_partial_tail(self):
        # Independent work dimensions, including a short final tile.
        h, m = 48, 11
        eps = 2e-5
        tiles = ((0, 17), (17, 17), (34, 3))
        stage = NS(device=NS(type="cuda"), config=NS(rms_norm_eps=eps),
                   plan=NS(geometry=NS(hidden_size=h), vocab=NS(stream_lm_head=True)))
        for n in (m, 2, 1):
            rows = []
            for start, width in tiles:
                detail = dict(vocab_start=start, vocab_end=start+width, storage="streamed")
                inputs, outputs = [_view(width,h)], [_view(n,width)]
                if not start:
                    detail.update(epsilon=eps, workspace_bytes=2*n*h, identity=identity())
                    inputs[:0] = [_view(1,m,h), _view(h), _view(n)]
                    outputs.insert(0, _view(1,n,h))
                else:
                    inputs.insert(0, _view(n,h))
                rows.append(dict(operation="linear" if start else "norm_projection", detail=detail,
                                 precision="bf16" if start else "fp32_bf16_round", inputs=inputs, outputs=outputs))
            _head(stage, rows, tiles, m, n)
            for index, edit, expected in (
                (0, lambda r: r["outputs"].pop(0), "operand count"),
                (0, lambda r: r["detail"].update(workspace_bytes=1), "workspace_bytes"),
                (0, lambda r: r["detail"].update(epsilon=2*eps), "epsilon"),
                (0, lambda r: r["inputs"].pop(2), "operand count"),
                (0, lambda r: r["detail"].update(workspace_bytes=float(2*n*h)), "workspace_bytes"),
                (1, lambda r: r["inputs"][0]["shape"].pop(), "linear rows"),
                (-1, lambda r: r["inputs"][0]["stride"].__setitem__(0, 0), "stride"),
                (-1, lambda r: r["detail"].update(vocab_end=40), "vocab_end"),
                (-1, lambda r: r["outputs"].append(_view(n,h)), "operand count"),
            ):
                with self.subTest(selected=n, index=index, expected=expected):
                    altered = deepcopy(rows)
                    edit(altered[index])
                    with self.assertRaisesRegex(ValueError, expected):
                        _head(stage, altered, tiles, m, n)

    def test_rank_local_arena_split_inputs_and_rms(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            for family, tied in (("llama", False), ("qwen3", True)):
                checkpoint = weights(base, family, tied=tied)
                run = base / (family + "-run")
                requests = [dict(id=i, prompt=[i]*(8+i), max_new_tokens=i+1) for i in (1,2)]
                spec = dict(checkpoint=str(checkpoint), output=str(run), local=True, observe=True, device="cpu",
                            layer_counts=[1,4,2], max_active=2, max_batch_size=2, max_context_tokens=32,
                            prefill_chunk_tokens=8, top_k=5, session=family, requests=requests,
                            options=dict(requestwise_linear=False, dense_compute_mode="packed_live_rows",
                                         attention_mode="bucketed_sdpa", fusions=NAMES))
                run_rank(spec, 0, device="cpu")
                result = verify(run, spec)
                self.assertEqual(result["decode_widths"], [2,1])
                self.assertEqual([len(x["head_rows"]) for x in result["work"]], [0,2,2,1])

                limits = _limits(spec)
                planned = placement(checkpoint, dict(spec, **limits))
                manifest = prepare(checkpoint)
                original_manifest = deepcopy(manifest)
                archived = dict(spec, checkpoint=str(base / "checkpoint-not-exported"))
                def inspect(rank):
                    check_rank(run, archived, manifest, planned[rank], result["ranks"][rank])

                for rank in range(3):
                    inspect(rank)
                    budget = planned[rank]["budget"]
                    for value in (budget["host_weight_bytes"]+1,float(budget["host_weight_bytes"])):
                        with patch.dict(budget,host_weight_bytes=value), self.assertRaisesRegex(ValueError,"budget"):
                            inspect(rank)
                self.assertEqual(manifest, original_manifest)
                for planner in (build_pipeline_rank, plan_pipeline_rank):
                    with self.assertRaisesRegex(ValueError, "offline planning"):
                        planner(manifest["config"], _layout(spec), 0, device="cpu", **limits)
                with self.assertRaisesRegex(ValueError, "offline planning"):
                    build_pipeline_rank(manifest["config"], _layout(spec), 0, device="cpu",
                                        validate_headers=False, **limits)
                # A read-only archive is independent of this host's live CPU
                # admission cap. Its explicit static budget remains binding.
                with patch.dict(os.environ, {CPU_CAP_ENV: "1"}):
                    opts = dict(limits, page_count=1024, device="cpu", validate_headers=False)
                    plan_pipeline_rank(manifest["config"], _layout(spec), 0, **opts)
                    with self.assertRaisesRegex(ValueError, "explicit host capacity"):
                        plan_pipeline_rank(manifest["config"], _layout(spec), 0, host_budget_bytes=1, **opts)
                    with self.assertRaisesRegex(ValueError, "exceeds 1 MiB"):
                        plan_pipeline_rank(checkpoint, _layout(spec), 0, **opts)

                def shift(row):
                    offsets = row["detail"]["storage_offsets"]
                    row["detail"]["storage_offsets"] = [o+1 for o in offsets]

                for rank, op, change, error in (
                    (0, "qkv", shift, "weight placement"),
                    (1, "gate_up", shift, "weight placement"),
                    (2, "qkv", shift, "weight placement"),
                    (1, "silu_mul", lambda r: r["inputs"].pop(), "operand count"),
                    (1, "silu_mul", lambda r: r["inputs"][0]["stride"].__setitem__(1,80), "stride"),
                    (1, "residual_rms", lambda r: r["inputs"][-1]["shape"].__setitem__(0,31), "norm scale"),
                    (1, "residual_rms", lambda r: r["detail"].update(epsilon=2e-5), "epsilon"),
                    (1, "rope_kv", lambda r: r["outputs"].pop(), "operand count"),
                    (1, "rope_kv", lambda r: r["detail"].update(local_layer=True), "local_layer"),
                    (2, "final_head", lambda r: r["detail"].update(epsilon=False), "epsilon"),
                    (2, "final_head", lambda r: r["inputs"].pop(), "operand count"),
                ):
                    with self.subTest(family=family, rank=rank, operator=op, error=error):
                        path = run / f"rank-{rank}.jsonl"
                        original = path.read_bytes()
                        lines = original.splitlines(keepends=True)
                        index, row = next((j, r) for j, r in enumerate(map(json.loads, lines))
                                          if r["event"] == "fusion" and r["name"] == op)
                        change(row)
                        lines[index] = json.dumps(row).encode()+b"\n"
                        try:
                            path.write_bytes(b"".join(lines))
                            with self.assertRaisesRegex(ValueError, error):
                                verify(run, spec)
                            with self.assertRaisesRegex(ValueError, error):
                                inspect(rank)
                        finally:
                            path.write_bytes(original)
