"""CPU metadata tests for exact Dense prefix placement and budget admission."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from layer_streaming import ExecutionPolicy, LlamaModelAdapter, PlacementMode, WeightFormat
from layer_streaming.engine import plan_dense_rank_budget
from layer_streaming.parallel_topology import plan_pipeline_ranks
from layer_streaming.placement import build_rank_transformer_placement, check_transformer_placement
from layer_streaming.qwen3 import Qwen3ModelAdapter
from tests.test_phased_qwen import CONFIG
from tests.test_plan import tiny_config


def planned(cfg, adapter, *, head=PlacementMode.STREAMED, granularity="matrix_group",
            weight_format=WeightFormat.BF16):
    p = adapter.build_execution_plan(cfg, ExecutionPolicy(
        granularity=granularity, lm_head_mode=head, weight_format=weight_format,
        vocab_chunk_bytes=4 << 20, slot_count=2))
    return p, plan_pipeline_ranks(p, ("cuda:0",))[0], cfg


def budget(args, prefix=0, depth=2, **kw):
    opts = dict(slots=2, page_count=9, page_size=16, max_batch_tokens=128,
                gpu_weight_budget_bytes=1<<40, pinned_budget_bytes=1<<40, safety_margin_bytes=4<<30,
                attention_workspace_bytes=64<<20, practical_sdpa=True, requestwise_linear=True,
                resident_prefix_layers=prefix, prefetch_depth=depth)
    return plan_dense_rank_budget(*args, **(opts | kw))


class PrefixBudget(unittest.TestCase):
    def test_exact_residency_wave_including_alignment_and_no_slot_shrink(self):
        for adapter, cfg in ((LlamaModelAdapter(), SimpleNamespace(**tiny_config())),
                             (Qwen3ModelAdapter(), SimpleNamespace(**(CONFIG | dict(
                                 hidden_size=48, intermediate_size=64, num_hidden_layers=3,
                                 num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=257))))):
            for granularity in ("matrix", "matrix_group", "layer"):
                args = planned(cfg, adapter, granularity=granularity)
                p, _, _ = args
                before = p.as_dict()
                local, zero = budget(args)
                self.assertEqual(build_rank_transformer_placement(local).strategy, "rank_streamed")
                for n in (0, 1, 3):
                    with self.subTest(model=cfg.model_type, n=n, units=granularity):
                        local, estimate = budget(args, n)
                        self.assertEqual(estimate, budget(args, n, 0)[1])
                        placement = build_rank_transformer_placement(local, n)
                        check_transformer_placement(local, placement)
                        self.assertEqual(placement.resident_layer_ids, tuple(range(n)))
                        self.assertEqual(len(placement.resident_tensors), 7*n)
                        self.assertEqual(placement.streamed_unit_ids,
                                         tuple(u.unit_id for u in p.units if u.layer_id >= n))
                        cursor = local.resident_bytes
                        for item in placement.resident_tensors:
                            cursor = (cursor + 255)//256*256
                            self.assertEqual(item.device_offset, cursor)
                            cursor += item.storage_bytes
                        delta = cursor - local.resident_bytes
                        self.assertEqual(estimate.gpu_resident_bytes, cursor)
                        self.assertEqual(estimate, replace(zero,
                            gpu_resident_bytes=cursor, gpu_weight_bytes=zero.gpu_weight_bytes+delta,
                            gpu_total_bytes=zero.gpu_total_bytes+delta))
                        self.assertEqual(local.slot_bytes, p.slot_bytes)
                        self.assertEqual(estimate.gpu_transfer_slots_bytes, 2*p.slot_bytes)
                        self.assertEqual(estimate.host_pageable_bytes, local.host_arena_bytes)
                        self.assertEqual(local.vocab, p.vocab)
                        self.assertEqual(p.as_dict(), before)

    def test_g3_one_layer_budget_and_single_byte_rejections(self):
        cfg = SimpleNamespace(**tiny_config(num_hidden_layers=80, hidden_size=8192, intermediate_size=28672,
            num_attention_heads=64, num_key_value_heads=8, head_dim=128, vocab_size=128256,
            max_position_embeddings=131072))
        args = planned(cfg, LlamaModelAdapter(), head=PlacementMode.RESIDENT)
        local, one = budget(args, 1, gpu_weight_budget_bytes=8192<<20)
        placement = build_rank_transformer_placement(local, 1)
        self.assertEqual(placement.resident_weight_bytes, 1711276032)
        self.assertEqual(placement.streamed_weight_bytes, 135190806528)
        self.assertEqual(one.gpu_resident_bytes, 2103984128 + 1711276032)
        self.assertEqual(one.gpu_transfer_slots_bytes, 1879048192)
        self.assertEqual(one.gpu_weight_bytes, 5694308352)
        self.assertEqual(one.gpu_kv_bytes, 80*9*16*8*128*4)
        self.assertEqual(placement.streamed_unit_ids[-1], "layer_0079.down_proj")
        limits = dict(gpu_weight_budget_bytes=one.gpu_weight_bytes,
                      pinned_budget_bytes=one.host_pinned_bytes, host_budget_bytes=one.host_total_bytes,
                      gpu_free_bytes=one.gpu_total_bytes)
        self.assertEqual(budget(args, 1, 0, **limits)[1], one)
        for key, value in limits.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                budget(args, 1, **(limits | {key:value-1}))
        with self.assertRaisesRegex(ValueError, "GPU weight slots"):
            budget(args, 3, gpu_weight_budget_bytes=8192<<20)
        larger, estimate = budget(args, 16, gpu_weight_budget_bytes=36<<30)
        self.assertEqual(estimate.gpu_weight_bytes, 3983032320 + 16*1711276032)
        self.assertEqual(larger.slot_bytes, local.slot_bytes)
        self.assertEqual(estimate.host_total_bytes, one.host_total_bytes)
        self.assertEqual(estimate, budget(args,16,0,gpu_weight_budget_bytes=36<<30)[1])

    def test_tied_embedding_and_head_share_one_base_allocation(self):
        cfg = SimpleNamespace(**tiny_config(tie_word_embeddings=True))
        args = planned(cfg, LlamaModelAdapter(), head=PlacementMode.RESIDENT)
        local, full = budget(args, cfg.num_hidden_layers)
        self.assertEqual(local.aliases, {"lm_head.weight":"model.embed_tokens.weight"})
        base = [r.weight_name for r in local.resident]
        self.assertEqual(base.count("model.embed_tokens.weight"), 1)
        self.assertNotIn("lm_head.weight", base)
        self.assertEqual(full.gpu_resident_bytes, build_rank_transformer_placement(local,3).resident_arena_bytes)
        with self.assertRaisesRegex(ValueError, "alias"):
            build_rank_transformer_placement(replace(local,aliases={}),3)

    def test_wrong_bindings_do_not_fall_back(self):
        args = planned(SimpleNamespace(**tiny_config()), LlamaModelAdapter())
        plan, rank, cfg = args
        for n in (True, False, -1, 4, 1., "1"):
            with self.assertRaises(ValueError):
                budget(args, n)
        for depth in (-1, True, 3):
            with self.assertRaises(ValueError):
                budget(args, 1, depth)
        for override in (dict(safety_margin_bytes=-1), dict(page_count=0),
                         dict(max_batch_tokens=False), dict(gpu_free_bytes=float("inf"))):
            with self.assertRaises(ValueError):
                budget(args, 1, **override)
        pp = plan_pipeline_ranks(plan, ("cuda:0","cuda:1"))
        with self.assertRaises(ValueError):
            budget((plan,pp[0],cfg), 1)
        with self.assertRaises(ValueError):
            budget(planned(cfg,LlamaModelAdapter(),weight_format=WeightFormat.FP16), 1)
        p = build_rank_transformer_placement(plan, 1)
        for forged in (replace(p, streamed_unit_ids=p.streamed_unit_ids[1:]),
                       replace(p, resident_unit_ids=p.resident_unit_ids[::-1]),
                       replace(p, resident_arena_bytes=p.resident_arena_bytes-1),
                       replace(p, resident_tensors=p.resident_tensors[::-1])):
            with self.assertRaises(ValueError):
                check_transformer_placement(plan, forged)
        qkv = plan.units[0]
        q,k,v = qkv.tensors
        for wrong in ((q,v,k),(q,k,k),(q,k,replace(v,device_offset=k.device_offset)),
                      (q,replace(k,backend="different"),v),(q,k,replace(v,host_offset=k.host_offset))):
            changed = replace(plan, units=(replace(qkv,tensors=wrong),*plan.units[1:]))
            with self.assertRaises(ValueError):
                build_rank_transformer_placement(changed,1)
        with self.assertRaises(ValueError):
            build_rank_transformer_placement(replace(plan,units=plan.units[::-1]),1)
        with self.assertRaises(ValueError):
            budget((replace(plan, slot_bytes=2*plan.slot_bytes),rank,cfg),1)
