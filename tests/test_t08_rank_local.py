"""Shared Dense stage on CPU. No driver queries or fallback operators."""
from contextlib import ExitStack
from itertools import accumulate
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from layer_streaming import dense_fusion
from layer_streaming.attention.paged.bucketed_sdpa import capture_bucketed_sdpa
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.batch_schedule_compat import prepare_batch_schedule
from layer_streaming.dense_compute import capture_gemm_shapes
from layer_streaming.kv.ragged_api import RaggedBatchKVCache
from layer_streaming.model_registry import resolve_model
from layer_streaming.parallel_topology import (LocalLayerKVCache, pack_pipeline_handoff,
    pipeline_head_selection, run_rank_cpu_stage, unpack_pipeline_handoff)
from layer_streaming.pipeline_rank import build_pipeline_rank


def weights(tmp, model, *, tied=False):
    cfg = dict(model_type=model, num_hidden_layers=7, hidden_size=32 if model == "llama" else 48,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=80,
               max_position_embeddings=512, vocab_size=131, torch_dtype="bfloat16",
               rms_norm_eps=1e-5, tie_word_embeddings=tied, rope_theta=10000.0, hidden_act="silu")
    path = tmp / model
    path.mkdir()
    (path / "config.json").write_text(json.dumps(cfg))
    plan = resolve_model(cfg).adapter().build_execution_plan(cfg)
    rng = torch.Generator(device="cpu").manual_seed(13579)
    tensors = {k: (torch.randn(s.storage_shape, generator=rng) * .06 + int(s.role == "norm")).bfloat16()
               for k,s in plan.weights.items() if not s.alias_of}
    save_file(tensors, str(path / "model.safetensors"))
    return path


def build(root, cuts, stack, *, packed=True, bucketed=True, names=(), logits=True):
    layout = tuple((f"cpu:{i}", n) for i,n in enumerate(cuts))
    return tuple(stack.enter_context(build_pipeline_rank(root, layout, i, device="cpu", page_size=16,
        page_count=96, max_active=9, max_batch_size=7, max_work_item_tokens=192, prefill_chunk_tokens=64,
        max_context_tokens=160, top_k=10, requestwise_linear=not packed,
        dense_compute_mode="packed_live_rows" if packed else None,
        attention_mode="bucketed_sdpa" if bucketed else "requestwise",
        fusions=names, return_logits=logits)) for i in range(len(layout)))


def run(stages, owners, ids, tokens, phase, rows, *, before_stage=None):
    lengths = tuple(map(len, tokens))
    state = None
    for stage in stages:
        index = stage.rank.rank
        states = [owners[index][rid] for rid in ids]
        cache = RaggedBatchKVCache(stage.kv_runtime, states)
        cache.work_item_meta = WorkItemMeta.capture(phase, states, lengths)
        cache.batch_execution = stage.capability.execution
        cache.set_work_item(lengths)
        positions = cache.create_work_positions(stage.device)
        original = stage.executor.kv_cache
        stage.executor.kv_cache = LocalLayerKVCache(cache, stage.rank)
        try:
            if state is None:
                args = dict(input_ids=torch.tensor([[v for chunk in tokens for v in chunk]]),
                            position_ids=positions, output_positions=torch.tensor([n-1 for n in accumulate(lengths)]))
            else:
                state = unpack_pipeline_handoff(pack_pipeline_handoff(state, ids), ids)
                state.position_ids = positions
                args = dict(state=state)
            if before_stage:
                before_stage(stage, cache, args)
            state = run_rank_cpu_stage(stage.rank, stage.plan, stage.executor, stage.weights,
                                       runtime=stage.streaming_runtime, head_rows=rows, **args)
        finally:
            stage.executor.kv_cache = original
    return state


class LocalStage(unittest.TestCase):
    def setUp(self):
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        self.tmp = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(torch.inference_mode())
        for name in ("is_available", "get_device_capability", "current_device", "device_count", "_lazy_init"):
            stack.enter_context(patch.object(torch.cuda, name, side_effect=AssertionError("driver discovery")))

    @staticmethod
    def owners(stages, ids):
        return [{rid: engine.kv_runtime.create_request(160, rid) for rid in ids} for engine in stages]

    def test_middle_stage_joint_width_and_live_shrink(self):
        for model in ("llama", "qwen3"):
            root = weights(self.tmp, model, tied=model == "qwen3")
            with ExitStack() as stack:
                engines = build(root, (1, 4, 2), stack, names=dense_fusion.NAMES)
                ids = (5, 3, 13, 8, 12, 0, 2)
                owners = self.owners(engines, ids)
                fusion, shapes, buckets = [], [], []
                stack.enter_context(dense_fusion.fusion_scope(dense_fusion.NAMES, fusion.append))
                stack.enter_context(capture_gemm_shapes(shapes.append))
                stack.enter_context(capture_bucketed_sdpa(lambda row, *_: buckets.append(row)))
                schedule = prepare_batch_schedule(engines[0].kv_runtime, engines[0].executor,
                    engines[0].streaming_runtime, max_queued=13, max_active=9, prefill_chunk_tokens=64,
                    max_batch_size=7, max_context_tokens=160, binding=engines[0].schedule_binding)
                self.assertTrue(schedule.capability.compact_output)
                self.assertEqual([len(e.rank.kv_layer_ids) for e in engines], [1,4,2])
                for engine in engines:
                    self.assertEqual(set(engine.weights), set(engine.rank.weight_names))
                    self.assertEqual(engine.plan.aliases, engine.spec.plan.aliases)
                if model == "qwen3":
                    self.assertIs(engines[-1].weights["lm_head.weight"],
                                  engines[-1].weights["model.embed_tokens.weight"])
                for step, order in enumerate((ids, ids[::-1], ids[1:6], ids[1:4])):
                    tokens = tuple(((rid+1,)*17 if step == 0 else (rid+step,)) for rid in order)
                    n = len(order)
                    m = sum(map(len, tokens))
                    shapes.clear()
                    fusion.clear()
                    buckets.clear()
                    state = run(engines, owners, order, tokens, "prefill" if not step else "decode", None)
                    self.assertEqual(state.logits.shape, (1,n,131))
                    self.assertTrue(torch.isfinite(state.logits).all())
                    self.assertEqual([x["batch_size"] for x in buckets], [n]*7)
                    self.assertTrue(all(x["owner_ids"] == order for x in buckets))
                    self.assertEqual([s["m"] for s in shapes if s["operation"] != "lm_head"], [m]*28)
                    self.assertEqual([s["layer"] for s in shapes if s["operation"] == "qkv"], list(range(7)))
                    self.assertEqual([f["layer"] for f in fusion if f["detail"].get("site") == "next_input"],
                                     [1,2,3,5])
                    self.assertEqual([f["layer"] for f in fusion if f["name"] == "rope_kv"], list(range(7)))
                    self.assertEqual({f["name"] for f in fusion}, set(dense_fusion.NAMES))
                    for group in owners:
                        for rid in order:
                            self.assertEqual(group[rid].sequence_length, 17 + step)

    def test_p128_endpoints_zero_and_diagnostic_rows(self):
        for model in ("llama", "qwen3"):
            root = weights(self.tmp, model)
            with ExitStack() as stack:
                ids = (1, 2, 3)
                stages = build(root, (3,4), stack, names=dense_fusion.NAMES)
                independent = build(root, (3,4), stack, names=dense_fusion.NAMES)
                owners, other = self.owners(stages, ids), self.owners(independent, ids)
                stack.enter_context(dense_fusion.fusion_scope(dense_fusion.NAMES))
                for lengths, rows in (((64,64,64), ()), ((63,64,64), (62,126)), ((1,), (0,))):
                    tokens = tuple(tuple((q + k) % 131 for q in range(n)) for k,n in enumerate(lengths))
                    order = ids[-len(lengths):]
                    ordinary = run(stages, owners, order, tokens, "prefill", rows)
                    diag = run(independent, other, order, tokens, "prefill", tuple(range(sum(lengths))))
                    self.assertEqual(ordinary.topk_values.shape, (1,len(rows),10))
                    self.assertEqual(ordinary.logits.shape, (1,len(rows),131))
                    self.assertEqual(diag.logits.shape, (1,sum(lengths),131))
                    if rows:
                        self.assertTrue(torch.equal(ordinary.logits, diag.logits[:,list(rows)]))
                for group in owners + other:
                    self.assertEqual([state.sequence_length for state in group.values()], [127,128,129])

    def test_rank_plan_and_kv_rejections(self):
        root = weights(self.tmp, "llama")
        first, middle, last = build(root, (1,4,2), self.stack)
        owners = self.owners((first,middle,last), (1,2))
        cache = RaggedBatchKVCache(middle.kv_runtime, list(owners[1].values()))
        meta = WorkItemMeta.capture("prefill", cache.states, (3,2))
        for invalid in ((0,3), (2,2), (4,2), (-1,), (True,)):
            with self.assertRaises(ValueError):
                pipeline_head_selection(meta, invalid)
        local = LocalLayerKVCache(cache, middle.rank)
        self.assertEqual([local._local(i) for i in (1,4)], [0,3])
        for wrong in (0, 5, True):
            with self.assertRaises(ValueError):
                local._local(wrong)
        with self.assertRaises(ValueError):
            LocalLayerKVCache(local, middle.rank)
        with self.assertRaises(ValueError):
            middle.verify_stage(first.rank, middle.plan, middle.executor, middle.weights, middle.streaming_runtime)
        with self.assertRaises(ValueError):
            last.backend_plan.linear_for(first.plan, device="cpu")
        key = next(iter(first.weights))
        first.weights[key] = first.weights[key].clone()
        with self.assertRaisesRegex(ValueError, "CPU weight binding"):
            run((first,), owners, (1,2), ((2,), (3,)), "prefill", ())
        self.assertFalse(any(o.sequence_length for o in owners[0].values()))
