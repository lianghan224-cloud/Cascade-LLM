"""Small rank-local Dense streaming engine for workstation service callers."""

from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

import torch

from .llama31 import Llama31DecodeExecutor
from .mixed_runtime import MixedDtypeRuntime, MixedResidentDeviceArena
from .mixed_vocab import MixedVocabStreamingRuntime
from .multi_dtype_store import MultiDtypeWeightStore
from .parallel_topology import slice_pipeline_execution_plan
from .placement import StaticTransformerPlacement
from .specs import DTYPE_BYTES


@dataclass(frozen=True)
class DenseRankBudget:
    host_pageable_bytes: int
    host_pinned_bytes: int
    gpu_weight_bytes: int
    gpu_kv_bytes: int
    gpu_activation_bytes: int
    gpu_total_bytes: int

    def as_dict(self):
        return vars(self).copy()


def plan_dense_rank_budget(plan, rank, config, *, slots, page_count, page_size,
                           max_batch_tokens, gpu_weight_budget_bytes,
                           pinned_budget_bytes, gpu_free_bytes=None,
                           safety_margin_bytes=0):
    """Reject impossible minimum slots before any host or GPU allocation."""
    local = slice_pipeline_execution_plan(plan, rank)
    slots = int(slots)
    if slots < 1 or max_batch_tokens < 1:
        raise ValueError("streaming slots and batch tokens must be positive")
    if local.slot_bytes < 1:
        raise ValueError("rank has no transferable Transformer unit")
    embedding = local.weights.get(plan.vocab.embedding_name)
    head = local.weights.get(plan.vocab.lm_head_name)
    if head is not None and head.alias_of is not None:
        head = local.weights[head.alias_of]
    pinned = slots * local.slot_bytes
    if embedding is not None and plan.vocab.stream_embedding:
        pinned += max_batch_tokens * plan.geometry.hidden_size * DTYPE_BYTES[embedding.storage_dtype]
    if head is not None and plan.vocab.stream_lm_head:
        pinned += slots * plan.vocab.chunk_bytes
    gpu_weight = local.resident_bytes + slots * (local.slot_bytes + local.workspace_bytes)
    kv = ((rank.layer_stop - rank.layer_start) * page_count * page_size
          * config.num_key_value_heads
          * (config.hidden_size // config.num_attention_heads) * 2 * 2)
    activation = max_batch_tokens * config.hidden_size * 4 * 2
    total = gpu_weight + kv + activation + int(safety_margin_bytes)
    budget = DenseRankBudget(local.host_arena_bytes, pinned, gpu_weight,
                             kv, activation, total)
    if gpu_weight > gpu_weight_budget_bytes:
        raise ValueError("rank GPU weight slots exceed configured weight budget")
    if pinned > pinned_budget_bytes:
        raise ValueError("rank pinned staging exceeds configured pinned budget")
    if gpu_free_bytes is not None and total > gpu_free_bytes:
        raise ValueError("rank GPU planned total exceeds free memory")
    return local, budget


class DenseRankStreamingEngine:
    """Own rank-local host weights, bounded CUDA slots, vocabulary and executor."""

    def __init__(self, config, checkpoint, plan, rank, device, kv_runtime, *,
                 slots, prefetch_depth, top_k, max_batch_tokens,
                 page_count, page_size, gpu_weight_budget_bytes,
                 pinned_budget_bytes, gpu_free_bytes=None,
                 safety_margin_bytes=0):
        self.local_plan, self.budget = plan_dense_rank_budget(
            plan, rank, config, slots=slots, page_count=page_count,
            page_size=page_size, max_batch_tokens=max_batch_tokens,
            gpu_weight_budget_bytes=gpu_weight_budget_bytes,
            pinned_budget_bytes=pinned_budget_bytes, gpu_free_bytes=gpu_free_bytes,
            safety_margin_bytes=safety_margin_bytes,
        )
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("DenseRankStreamingEngine requires CUDA")
        self.stack = ExitStack()
        self.closed = False
        self.timings_seconds = {}
        try:
            started = perf_counter()
            self.store = self.stack.enter_context(MultiDtypeWeightStore(
                self.local_plan, "pinned_staging", staging_slot_count=slots,
            ))
            self.timings_seconds["arena_allocation"] = perf_counter() - started
            started = perf_counter()
            self.store.load_checkpoint(checkpoint, allow_extra=True)
            self.timings_seconds["checkpoint_fill"] = perf_counter() - started
            placement = StaticTransformerPlacement(
                "rank_streamed", 0, (), (),
                tuple(unit.unit_id for unit in self.local_plan.units), (), 0,
                sum(unit.transfer_bytes for unit in self.local_plan.units),
                self.local_plan.resident_bytes,
            )
            started = perf_counter()
            self.resident = self.stack.enter_context(MixedResidentDeviceArena(
                self.local_plan, self.store, self.device,
                transformer_placement=placement,
            ))
            self.timings_seconds["resident_load"] = perf_counter() - started
            started = perf_counter()
            self.runtime = self.stack.enter_context(MixedDtypeRuntime(
                self.local_plan, self.store, self.resident, self.device,
                slot_count=slots, prefetch_depth=prefetch_depth,
            ))
            self.vocab_runtime = None
            if ((self.local_plan.vocab.embedding_name in self.local_plan.weights
                 and self.local_plan.vocab.stream_embedding)
                    or (self.local_plan.vocab.lm_head_name in self.local_plan.weights
                        and self.local_plan.vocab.stream_lm_head)):
                self.vocab_runtime = self.stack.enter_context(MixedVocabStreamingRuntime(
                    self.local_plan, self.store, self.runtime,
                    embedding_staging_rows=max_batch_tokens,
                ))
            self.executor = self.stack.enter_context(Llama31DecodeExecutor(
                config, self.resident, vocab_runtime=self.vocab_runtime,
                kv_cache=kv_runtime, top_k=top_k,
            ))
            self.timings_seconds["runtime_ready"] = perf_counter() - started
        except BaseException:
            self.stack.close()
            self.closed = True
            raise

    def close(self):
        if not self.closed:
            self.closed = True
            self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
