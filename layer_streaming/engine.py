"""Small rank-local Dense streaming engine for workstation service callers."""

from contextlib import ExitStack
from dataclasses import dataclass
from time import perf_counter

import torch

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
    host_load_temp_bytes: int
    host_total_bytes: int
    gpu_resident_bytes: int
    gpu_transfer_slots_bytes: int
    gpu_workspace_bytes: int
    gpu_weight_bytes: int
    gpu_kv_bytes: int
    gpu_activation_bytes: int
    gpu_total_bytes: int

    def as_dict(self):
        return vars(self).copy()


@dataclass(frozen=True)
class DenseStreamingResources:
    store: object
    resident: object
    runtime: object
    vocab_runtime: object
    timings_seconds: dict


def open_dense_streaming_resources(resources, plan, checkpoint, device, *,
                                   weight_store="pinned_staging", slots=2,
                                   prefetch_depth=None, embedding_staging_rows=256,
                                   transformer_placement=None, profile=False,
                                   backend_phase_plan=None, allow_extra=False):
    """Open the same planned weight/slot path for run, chat, bench and service."""
    timings = {}
    started = perf_counter()
    store = resources.enter_context(MultiDtypeWeightStore(
        plan, weight_store, staging_slot_count=slots,
    ))
    timings["arena_allocation"] = perf_counter() - started
    started = perf_counter()
    store.load_checkpoint(checkpoint, allow_extra=allow_extra)
    timings["checkpoint_fill"] = perf_counter() - started
    started = perf_counter()
    resident = resources.enter_context(MixedResidentDeviceArena(
        plan, store, device, transformer_placement=transformer_placement,
    ))
    timings["resident_load"] = perf_counter() - started
    started = perf_counter()
    runtime = resources.enter_context(MixedDtypeRuntime(
        plan, store, resident, device, slot_count=slots,
        prefetch_depth=prefetch_depth, profile=profile,
    ))
    if backend_phase_plan is not None:
        runtime.configure_backend_phase_plan(backend_phase_plan)
    vocab_runtime = None
    if ((plan.vocab.stream_embedding and plan.vocab.embedding_name in plan.weights)
            or (plan.vocab.stream_lm_head and plan.vocab.lm_head_name in plan.weights)):
        vocab_runtime = resources.enter_context(MixedVocabStreamingRuntime(
            plan, store, runtime, embedding_staging_rows=embedding_staging_rows,
            profile=profile,
        ))
    timings["runtime_components_ready"] = perf_counter() - started
    return DenseStreamingResources(store, resident, runtime, vocab_runtime, timings)


def plan_dense_rank_budget(plan, rank, config, *, slots, page_count, page_size,
                           max_batch_tokens, gpu_weight_budget_bytes,
                           pinned_budget_bytes, host_budget_bytes=None,
                           gpu_free_bytes=None,
                           safety_margin_bytes=0, requestwise_linear=False,
                           numerics="native", attention_workspace_bytes=0):
    """Reject impossible minimum slots before any host or GPU allocation."""
    local = slice_pipeline_execution_plan(plan, rank)
    if numerics not in {"native", "aligned_bf16"}:
        raise ValueError("unknown numerical execution profile")
    if numerics == "aligned_bf16":
        from .aligned_bf16 import check_plan
        check_plan(plan, rank, config, page_size=page_size, requestwise_linear=requestwise_linear,
                   max_batch_tokens=max_batch_tokens)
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
    resident = local.resident_bytes
    transfer = slots * local.slot_bytes
    workspace = slots * local.workspace_bytes
    gpu_weight = resident + transfer + workspace
    kv = ((rank.layer_stop - rank.layer_start) * page_count * page_size
          * config.num_key_value_heads
          * plan.geometry.head_dim * 2 * 2)
    activation = max_batch_tokens * config.hidden_size * 4 * 2
    if requestwise_linear:
        # Per-request linear results coexist with their packed concatenation.
        wide = max(config.hidden_size, config.intermediate_size)
        activation += max_batch_tokens * wide * DTYPE_BYTES["bfloat16"] * 2
    if numerics == "aligned_bf16":
        from .attention.paged.flash2_bf16 import Flash2PagedBF16
        # Merged gate/up has twice the normal projection width. Include both
        # individual and packed outputs, FA2 scratch and the BF16 RoPE table.
        activation += max_batch_tokens * config.intermediate_size * 4
        activation += Flash2PagedBF16.scratch_limit
        activation += config.max_position_embeddings * 128 * 2
    if type(attention_workspace_bytes) is not int or attention_workspace_bytes < 0:
        raise ValueError("attention workspace reservation must be a nonnegative integer byte count")
    total = gpu_weight + kv + activation + int(safety_margin_bytes) + attention_workspace_bytes
    loading_temp = max((spec.storage_nbytes for spec in local.weights.values()
                        if spec.alias_of is None), default=0)
    host_total = local.host_arena_bytes + pinned + loading_temp
    budget = DenseRankBudget(local.host_arena_bytes, pinned, loading_temp,
                             host_total, resident, transfer, workspace,
                             gpu_weight, kv, activation, total)
    if gpu_weight > gpu_weight_budget_bytes:
        raise ValueError("rank GPU weight slots exceed configured weight budget")
    if pinned > pinned_budget_bytes:
        raise ValueError("rank pinned staging exceeds configured pinned budget")
    if host_budget_bytes is not None and host_total > host_budget_bytes:
        raise ValueError("rank host arena, staging and checkpoint temporary exceed host budget")
    if gpu_free_bytes is not None and total > gpu_free_bytes:
        raise ValueError("rank GPU planned total exceeds free memory")
    return local, budget


class DenseRankStreamingEngine:
    """Own rank-local host weights, bounded CUDA slots, vocabulary and executor."""

    def __init__(self, config, checkpoint, plan, rank, device, kv_runtime, *,
                 slots, prefetch_depth, top_k, max_batch_tokens,
                 page_count, page_size, gpu_weight_budget_bytes,
                 pinned_budget_bytes, host_budget_bytes=None,
                 gpu_free_bytes=None,
                 safety_margin_bytes=0, requestwise_linear=False,
                 profile=False, logits_observer=None, numerics="native", phased_model=None,
                 backend_plan=None, attention_workspace_bytes=None):
        self.device = torch.device(device)
        if phased_model is not None:
            # Use the trusted adapter receipt, not a caller-supplied executor class.
            from .batch_service_plan import _QualifiedModel
            if (type(phased_model) is not _QualifiedModel or phased_model._config is not config
                    or phased_model.device != self.device or numerics != "native" or not requestwise_linear
                    or phased_model.dense_numerics.stream_lm_head != plan.vocab.stream_lm_head):
                raise ValueError("phased model does not match the Dense rank and vocabulary policy")
            executor_type = phased_model.dense_numerics.executor_type
        else:
            # The legacy rank also resolves a real model declaration. It must never
            # silently construct the Llama executor for a different family.
            from .backend_plan import resolve_backend_plan
            rank_entry = backend_plan or resolve_backend_plan(config, "serve", device=self.device,
                                                               aligned=numerics == "aligned_bf16")
            executor_type = rank_entry.legacy_rank_factory(config, device=self.device, numerics=numerics)
        if self.device.type != "cuda":
            raise ValueError("DenseRankStreamingEngine requires CUDA")
        # This is a distinct provider requirement, not an implicit part of caller
        # safety margin. Direct bindings and service/plan-only compute it once.
        if phased_model is not None:
            phase = phased_model._service
            required = phase.prefill_workspace_bytes + phase.decode_workspace_bytes
            if attention_workspace_bytes is not None and attention_workspace_bytes != required:
                raise ValueError("attention workspace does not match the qualified service")
            attention_workspace_bytes = required
        elif attention_workspace_bytes is None:
            attention_workspace_bytes = 0
        self.local_plan, self.budget = plan_dense_rank_budget(
            plan, rank, config, slots=slots, page_count=page_count,
            page_size=page_size, max_batch_tokens=max_batch_tokens,
            gpu_weight_budget_bytes=gpu_weight_budget_bytes,
            pinned_budget_bytes=pinned_budget_bytes,
            host_budget_bytes=host_budget_bytes, gpu_free_bytes=gpu_free_bytes,
            safety_margin_bytes=safety_margin_bytes, attention_workspace_bytes=attention_workspace_bytes,
            requestwise_linear=requestwise_linear, numerics=numerics,
        )
        # Only the explicitly selected phased service installs this sidecar.
        # The qualified model receipt and actual rank-local storage are unchanged.
        self.backend_plan = backend_plan
        linear_phase_plan = None
        if backend_plan is not None and phased_model is not None:
            from .backend_capability import BackendSelection
            if backend_plan.service is not phased_model._service:
                raise ValueError("rank received a different backend service plan")
            names = {tensor.backend for unit in self.local_plan.units for tensor in unit.tensors if tensor.backend}
            if len(names) != 1:
                raise ValueError("phased service requires one explicit Linear provider")
            name = next(iter(names))
            cap = backend_plan.service.capability
            self.backend_plan = backend_plan.with_linear(
                self.local_plan, BackendSelection(name, name), device=self.device,
                prefill_m_values=tuple(sorted({1, cap.full_prefill_tokens})),
                prefill_m_limit=cap.full_prefill_tokens,
                decode_widths=cap.decode_widths, requestwise_linear=requestwise_linear,
            )
            linear_phase_plan = self.backend_plan.linear_for(self.local_plan, device=self.device)
        # Validate both phase reservations in the frozen budget before any rank weight allocation.
        envelope = None
        if phased_model is not None:
            from .resource_accounting import RankEnvelope
            phase = phased_model._service
            envelope = RankEnvelope(self.budget, page_size, max_batch_tokens,
                                    phase.prefill_workspace_bytes + phase.decode_workspace_bytes)
        self.stack = ExitStack()
        self.closed = False
        self.timings_seconds = {}
        try:
            placement = StaticTransformerPlacement(
                "rank_streamed", 0, (), (),
                tuple(unit.unit_id for unit in self.local_plan.units), (), 0,
                sum(unit.transfer_bytes for unit in self.local_plan.units),
                self.local_plan.resident_bytes,
            )
            started = perf_counter()
            opened = open_dense_streaming_resources(
                self.stack, self.local_plan, checkpoint, self.device,
                slots=slots, prefetch_depth=prefetch_depth,
                embedding_staging_rows=max_batch_tokens,
                transformer_placement=placement, allow_extra=phased_model is None, profile=profile,
                **({"backend_phase_plan": linear_phase_plan} if linear_phase_plan is not None else {}),
            )
            if envelope is not None:
                opened.runtime.resource_envelope = envelope
                opened.runtime.phase_workspace_bounds = (phase.prefill_workspace_bytes,phase.decode_workspace_bytes)
            self.store = opened.store
            self.resident = opened.resident
            self.runtime = opened.runtime
            self.vocab_runtime = opened.vocab_runtime
            self.timings_seconds.update(opened.timings_seconds)
            self.executor = self.stack.enter_context(executor_type(
                config, self.resident, vocab_runtime=self.vocab_runtime,
                kv_cache=kv_runtime, top_k=top_k,
                requestwise_linear=requestwise_linear,
                logits_observer=logits_observer,
            ))
            if numerics == "aligned_bf16" and profile:
                self.runtime.register_grouped_linear_events(
                    self.executor._matrix_key(u.layer_index, u.operation)
                    for u in self.local_plan.units if u.operation in ("qkv", "gate_up"))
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
