"""Single-card OLMoE: streamed attention units and exactly routed Experts."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import math
from types import SimpleNamespace

import torch

from ..adapter import PlacementMode, WeightFormat
from ..attention.paged.native_flash_sdpa import (
    NativeFlashSDPAMHADecodeBackend,
    PREFILL,
)
from ..attention.paged.reference import GatherSDPAPrefillBackend
from ..attention.paged.workspace import PagedWorkspaceShape
from ..engine import open_dense_streaming_resources
from ..kv.errors import KVUnsupportedError
from ..kv.policy import KVPolicy
from ..llama31 import Llama31DecodeExecutor
from ..specs import DTYPE_BYTES
from .adapters import OlmoeModelAdapter
from .cache import ExpertCache, UnifiedResidentWeightBudget
from .hf_runtime import SelectedExpertHostBridge, StreamingOlmoeSparseMoeBlock
from .residency import ExpertKey, ExpertResidencyManager
from .runtime import ExpertScheduler, ExpertTransferEngine


@dataclass(frozen=True)
class OlmoeStreamingBudget:
    host_pageable_bytes: int
    host_pinned_bytes: int
    host_load_temp_bytes: int
    host_total_bytes: int
    gpu_resident_bytes: int
    gpu_dense_slot_bytes: int
    gpu_expert_cache_bytes: int
    gpu_expert_temporary_bytes: int
    gpu_kv_bytes: int
    gpu_router_bytes: int
    gpu_dispatch_bytes: int
    gpu_expert_work_bytes: int
    gpu_activation_bytes: int
    host_bridge_bytes: int
    gpu_total_bytes: int
    gpu_attention_workspace_bytes: int = 0

    def as_dict(self):
        return vars(self).copy()


def olmoe_native_attention_plan(config, policy, max_context_tokens,
                                attention_backend=None, prefill_backend=None):
    """Resolve explicit single-request MHA and reserve workspace, without CUDA."""
    if attention_backend is None and prefill_backend is None:
        return None, 0
    backend = NativeFlashSDPAMHADecodeBackend()
    if attention_backend != backend.name or prefill_backend != PREFILL:
        raise KVUnsupportedError(
            "OLMoE requires both explicit {} and {}".format(backend.name, PREFILL)
        )
    geometry = OlmoeModelAdapter().build_geometry(config)
    got = (geometry.num_attention_heads, geometry.num_key_value_heads, geometry.head_dim)
    if got != backend.geometry:
        raise KVUnsupportedError("OLMoE Native Flash requires MHA geometry 16/16/128")
    if (policy.weight_format != WeightFormat.BF16 or policy.embedding_dtype != "bfloat16"
            or policy.norm_dtype != "bfloat16"):
        raise KVUnsupportedError("OLMoE Native Flash requires BF16 execution")
    backend.validate_request_length(max_context_tokens)
    kv_policy = KVPolicy(attention_backend=backend.name, page_size=16)
    shape = PagedWorkspaceShape(1, max_context_tokens, *got, 16, "bf16", 2)
    prefill_workspace = GatherSDPAPrefillBackend().estimate_workspace_shape(shape).bytes
    # Prefill and Decode are not concurrent on this one-request path.
    return kv_policy, max(backend.workspace_bytes, int(prefill_workspace))


def phased_olmoe_workspace(service):
    """Budget singleton full Prefill or serial Decode, whichever is larger."""
    profile, capability = service._profile, service.capability
    shape = PagedWorkspaceShape(1, capability.full_prefill_tokens, *profile.geometry, capability.page_size, "bf16", 2)
    return max(service.decode_workspace_bytes, service.prefill_workspace_bytes,
               int(service.registry.get(service.prefill).attention_backend.estimate_workspace_shape(shape).bytes))


def _plan_moe_streaming(adapter, config, policy, *, max_batch_tokens, max_context_tokens,
                         expert_cache_bytes, gpu_budget_bytes,
                         pinned_budget_bytes, host_budget_bytes=None,
                         safety_margin_bytes=0, kv_page_count=None,
                         kv_page_size=16, attention_workspace_bytes=0):
    """Reserve one temporary Expert even when persistent cache is zero."""
    if policy.embedding_mode != PlacementMode.STREAMED or policy.lm_head_mode != PlacementMode.STREAMED:
        raise ValueError("OLMoE workstation path requires streamed vocabulary")
    if policy.weight_format not in {WeightFormat.BF16, WeightFormat.FP16}:
        raise ValueError("OLMoE streaming currently requires BF16 or FP16 weights")
    if min(max_batch_tokens, max_context_tokens, gpu_budget_bytes,
           pinned_budget_bytes) < 1 or expert_cache_bytes < 0:
        raise ValueError("OLMoE streaming budgets and token limits are invalid")
    if type(attention_workspace_bytes) is not int or attention_workspace_bytes < 0:
        raise ValueError("OLMoE attention workspace estimate must be nonnegative")
    if max_context_tokens > config.max_position_embeddings:
        raise ValueError("OLMoE request exceeds model context")
    if kv_page_count is not None and (kv_page_count < 1 or kv_page_size < 1):
        raise ValueError("OLMoE KV page pool dimensions are invalid")
    sidecar = adapter.build_moe_plan(config, policy)
    plan = sidecar.execution_plan
    attention = tuple(unit for unit in plan.units if unit.operation != "expert")
    experts = tuple(unit for unit in plan.units if unit.operation == "expert")
    if not attention or not experts:
        raise ValueError("OLMoE plan is missing attention or Expert units")
    largest_expert = max(unit.transfer_bytes for unit in experts)
    # Expert transfers share the host staging queue with attention and vocabulary.
    runtime_plan = replace(plan, units=attention,
                           slot_bytes=max(plan.slot_bytes, plan.vocab.chunk_bytes,
                                          largest_expert))
    row_bytes = plan.geometry.hidden_size * DTYPE_BYTES[plan.weights[plan.vocab.embedding_name].storage_dtype]
    vocab_staging = (max_batch_tokens * row_bytes
                     + (policy.slot_count * plan.vocab.chunk_bytes
                        if policy.cpu_weight_mode == "pinned_staging" else 0))
    assignments = max_batch_tokens * sidecar.moe_config.experts_per_token
    bridge_bytes = assignments * 8
    pinned = ((policy.slot_count * runtime_plan.slot_bytes
               if policy.cpu_weight_mode == "pinned_staging" else plan.host_arena_bytes)
              + vocab_staging + bridge_bytes)
    pageable = plan.host_arena_bytes if policy.cpu_weight_mode == "pinned_staging" else 0
    load_temp = max((spec.storage_nbytes for spec in plan.weights.values()
                     if spec.alias_of is None), default=0)
    host_total = pageable + pinned + load_temp
    dense_slots = policy.slot_count * (runtime_plan.slot_bytes + plan.workspace_bytes)
    kv_tokens = (math.ceil(max_context_tokens / 16) * 16 if kv_page_count is None
                 else kv_page_count * kv_page_size)
    kv = (plan.geometry.num_hidden_layers * kv_tokens
          * plan.geometry.num_key_value_heads * plan.geometry.head_dim * 2 * 2)
    element_bytes = DTYPE_BYTES[plan.weights[plan.vocab.embedding_name].compute_dtype]
    hidden = plan.geometry.hidden_size
    intermediate = sidecar.moe_config.expert_intermediate_size
    expert_count = sidecar.moe_config.num_experts
    router = max_batch_tokens * expert_count * (element_bytes + 4)
    # Top-k, stable sort, inverse permutation, bucket indices and weights coexist.
    dispatch = assignments * (12 * 8 + 4 * element_bytes) + (3 * expert_count + 1) * 8
    # Dispatch, gathered input, outputs and weighted combine can outlive a wave.
    expert_work = (assignments * (5 * hidden + 4 * intermediate) * element_bytes
                   + max_batch_tokens * hidden * element_bytes)
    attention_live = (max_batch_tokens *
                      (plan.geometry.num_attention_heads +
                       2 * plan.geometry.num_key_value_heads) *
                      plan.geometry.head_dim * element_bytes)
    activation = (max_batch_tokens * hidden * element_bytes * 4
                  + attention_live + router + dispatch + expert_work)
    total = (plan.resident_bytes + dense_slots + expert_cache_bytes
             + largest_expert + plan.workspace_bytes + kv + activation
             + safety_margin_bytes + attention_workspace_bytes)
    budget = OlmoeStreamingBudget(
        pageable, pinned, load_temp, host_total, plan.resident_bytes, dense_slots,
        expert_cache_bytes, largest_expert, kv, router, dispatch,
        expert_work, activation, bridge_bytes, total, attention_workspace_bytes,
    )
    if pinned > pinned_budget_bytes:
        raise ValueError("OLMoE pinned staging exceeds budget")
    if host_budget_bytes is not None and host_total > host_budget_bytes:
        raise ValueError("OLMoE host weights and load temporary exceed budget")
    if total > gpu_budget_bytes:
        raise ValueError("OLMoE GPU slots, Experts, KV and activation exceed budget")
    return sidecar, runtime_plan, budget


def plan_olmoe_streaming(config, policy, **budgets):
    # Historical entry point: never silently reinterpret a different family.
    if getattr(config, "model_type", None) != "olmoe":
        raise ValueError("OLMoE streaming plan requires an OLMoE config")
    return _plan_moe_streaming(OlmoeModelAdapter(), config, policy, **budgets)


class OlmoeAttentionExecutor(Llama31DecodeExecutor):
    """Reuse the Dense attention/KV kernel with OLMoE's Q/K norms and clip."""

    _host_llama3_rope = False

    def _execute_matrix(self, layer_index, operation, weight, state):
        state = super()._execute_matrix(layer_index, operation, weight, state)
        if operation in {"q_proj", "k_proj", "v_proj"}:
            name = {"q_proj": "q", "k_proj": "k", "v_proj": "v"}[operation]
            value = state.layer_values[name]
            if operation in {"q_proj", "k_proj"}:
                norm = self.resident[
                    "model.layers.{}.self_attn.{}_norm.weight".format(
                        layer_index, name,
                    )
                ]
                value = self._requestwise_rms_norm(value, norm, self.config.rms_norm_eps)
            clip = getattr(self.config, "clip_qkv", None)
            if clip is not None:
                value = value.clamp(min=-float(clip), max=float(clip))
            state.layer_values[name] = value
        return state


@contextmanager
def _borrow_phased_manager(manager, owner):
    """The surrounding service owns the lifetime of this fresh paged manager."""
    from ..kv.runtime import PagedKVRuntime

    if type(manager) is not PagedKVRuntime:
        raise KVUnsupportedError("phased OLMoE requires a real paged KV manager")
    with manager._lock:
        manager._check_open()
        if (getattr(manager, "_phased_engine_owner", None) is not None
                or len(manager.request_table) or manager.page_pool.allocated_pages):
            raise KVUnsupportedError("phased KV manager already borrowed or has live requests/pages")
        manager._phased_engine_owner = owner
    # A failure in the body or any previously registered resource cleanup
    # leaves the owner in place; only a fully successful close returns the lease.
    yield manager
    with manager._lock:
        if getattr(manager, "_phased_engine_owner", None) is not owner:
            raise KVUnsupportedError("phased KV owner changed before release")
        if len(manager.request_table) or manager.page_pool.allocated_pages:
            raise KVUnsupportedError("phased KV lease still owns requests/pages")
        manager.quiesce()
        manager._phased_engine_owner = None


class SparseMoEStreamingEngine:
    """Shared attention and selected-expert streaming; family declares its semantics."""
    adapter_type = None
    attention_executor_type = None
    research_reference = False

    def _bounded_attention_plan(self, config, policy, context, prefill_tokens, decode, prefill):
        # Existing production providers already own their fixed shape/profile contract.
        return self._attention_plan(config, policy, context, decode, prefill)

    def __init__(self, checkpoint, config, policy, device, *,
                 max_batch_tokens, max_context_tokens, top_k,
                 expert_cache_bytes, gpu_budget_bytes, pinned_budget_bytes,
                 host_budget_bytes=None, safety_margin_bytes=0, kv_runtime=None,
                 diagnostic_callback=None, logits_observer=None,
                 kv_attention_backend=None, kv_prefill_backend=None, phased_service=None):
        adapter = self.adapter_type()
        geometry = adapter.build_geometry(config)
        kv_policy, attention_workspace = self._bounded_attention_plan(
            config, policy, max_context_tokens, max_batch_tokens, kv_attention_backend, kv_prefill_backend,
        )
        if logits_observer is not None and not callable(logits_observer):
            raise TypeError("logits_observer must be callable")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("OLMoE streaming engine requires CUDA")
        self._phased_manager = None
        if (phased_service is None and getattr(getattr(kv_runtime, "attention_backend", None),
                                               "requires_model_schedule_binding", False)):
            raise KVUnsupportedError("a registered phased service is required for this shared KV provider")
        if phased_service is not None:
            from ..batch_service_plan import _PhasedBatchService
            from ..kv.runtime import PagedKVRuntime

            if (kv_policy is not None or type(phased_service) is not _PhasedBatchService
                    or type(kv_runtime) is not PagedKVRuntime or kv_runtime.device != self.device):
                raise KVUnsupportedError("explicit phased OLMoE requires shared paged KV, not singleton KV")
            model = phased_service.qualify_model(config, device=self.device, expected_adapter_type=self.adapter_type)
            phased_service.check_registered_route(kv_runtime.dispatcher)
            cap = phased_service.capability
            if (kv_runtime._provider_admission is not kv_runtime.attention_backend
                    or kv_runtime.policy.attention_backend != phased_service.decode
                    or kv_runtime.page_size != cap.page_size or kv_runtime.page_pool.page_count
                    - kv_runtime.page_pool.reserved_free_pages < phased_service.min_pages
                    or max_context_tokens != cap.reservation_tokens or max_batch_tokens < cap.full_prefill_tokens
                    or policy.quantization is not None or policy.weight_format != WeightFormat.BF16
                    or any(x != "bfloat16" for x in (policy.embedding_dtype, policy.lm_head_dtype, policy.norm_dtype))):
                raise KVUnsupportedError("phased OLMoE KV, workspace or weight numerics contract changed")
            self._phased_manager = kv_runtime
            self.max_work_item_requests = cap.decode_widths[-1]
            attention_workspace = phased_olmoe_workspace(phased_service)
        if kv_policy is not None and not self.research_reference:
            if kv_runtime is not None:
                raise KVUnsupportedError("OLMoE Native Flash requires its own single-request KV")
            native = NativeFlashSDPAMHADecodeBackend()
            native.validate_profile(kv_policy, kv_prefill_backend, self.device, native.geometry)
        if kv_runtime is not None and (
            kv_runtime.layer_count != config.num_hidden_layers
            or kv_runtime.num_query_heads != config.num_attention_heads
            or kv_runtime.num_kv_heads != config.num_key_value_heads
            or kv_runtime.head_dim != geometry.head_dim
            or kv_runtime.dtype != torch.bfloat16
            or kv_runtime.page_size < 1
            or kv_runtime.device != torch.device(device)
        ):
            raise ValueError("OLMoE shared KV manager does not match model and device")
        self.sidecar, self.plan, self.budget = _plan_moe_streaming(
            adapter, config, policy, max_batch_tokens=max_batch_tokens,
            max_context_tokens=max_context_tokens,
            expert_cache_bytes=expert_cache_bytes,
            gpu_budget_bytes=gpu_budget_bytes,
            pinned_budget_bytes=pinned_budget_bytes,
            host_budget_bytes=host_budget_bytes,
            safety_margin_bytes=safety_margin_bytes,
            kv_page_count=(kv_runtime.page_count if kv_runtime is not None else None),
            kv_page_size=(kv_runtime.page_size if kv_runtime is not None else 16),
            attention_workspace_bytes=attention_workspace,
        )
        self.max_work_item_tokens = max_batch_tokens
        if not 1 <= top_k <= config.vocab_size:
            raise ValueError("OLMoE top_k exceeds vocabulary")
        adapter.validate_checkpoint(checkpoint, config, policy).raise_for_error()
        self.stack = ExitStack()
        self.closed = False
        self.expert_transfer = None
        try:
            if self._phased_manager is not None:
                self.stack.enter_context(_borrow_phased_manager(kv_runtime, self))
            opened = open_dense_streaming_resources(
                self.stack, self.plan, checkpoint, self.device,
                weight_store=policy.cpu_weight_mode,
                slots=policy.slot_count, prefetch_depth=policy.prefetch_depth,
                embedding_staging_rows=max_batch_tokens,
            )
            self.store = opened.store
            self.resident = opened.resident
            self.runtime = opened.runtime
            self.vocab_runtime = opened.vocab_runtime
            self.executor = self.stack.enter_context(self.attention_executor_type(
                config, self.resident, vocab_runtime=self.vocab_runtime,
                top_k=top_k, max_cache_length=max_context_tokens,
                kv_cache=(kv_runtime if self._phased_manager is not None else
                          SimpleNamespace(sequence_length=lambda: 0) if kv_runtime is not None else None),
                requestwise_linear=self._phased_manager is not None,
                kv_policy=kv_policy, logits_observer=logits_observer,
                allow_kv_reference=self.research_reference,
                **({"kv_prefill_backend": kv_prefill_backend} if kv_policy is not None else {}),
            ))
            if self._phased_manager is not None:
                self.schedule_binding = model.bind(kv_runtime, self.executor, self)
            residency = ExpertResidencyManager()
            for layer in range(config.num_hidden_layers):
                for expert in range(config.num_experts):
                    residency.register(ExpertKey(layer, expert))
            fixed = self.resident.nbytes + self.budget.gpu_dense_slot_bytes
            shared_budget = UnifiedResidentWeightBudget(
                fixed + expert_cache_bytes + self.budget.gpu_expert_temporary_bytes,
                fixed, self.budget.gpu_expert_temporary_bytes,
            )
            cache = ExpertCache(residency, shared_budget)
            self.expert_transfer = ExpertTransferEngine(self.runtime, cache)
            self.scheduler = ExpertScheduler(
                self.expert_transfer,
                lambda key: self.sidecar.expert_unit(key.layer_id, key.expert_id),
            )
            host_bridge = SelectedExpertHostBridge(
                max_batch_tokens * self.sidecar.moe_config.experts_per_token,
                self.runtime.compute_stream,
            )
            self.blocks = tuple(StreamingOlmoeSparseMoeBlock(
                SimpleNamespace(weight=self.resident[self.sidecar.router_names_by_layer[layer]]),
                self.sidecar.moe_config, layer, self.scheduler,
                max_iteration_tokens=max_batch_tokens,
                host_bridge=host_bridge,
                diagnostic_callback=diagnostic_callback,
            ) for layer in range(config.num_hidden_layers))
            self.attention_units = tuple(
                tuple(unit for unit in self.plan.units if unit.layer_id == layer)
                for layer in range(config.num_hidden_layers)
            )
        except BaseException:
            self.close()
            raise

    def run(self, executor, state):
        if self.closed or executor is not self.executor:
            raise RuntimeError("OLMoE engine is closed or executor changed")
        manager = getattr(self, "_phased_manager", None)
        requestwise_decode = False
        if manager is not None:
            from ..kv.ragged_api import RaggedBatchKVCache

            cache = executor.kv_cache
            with manager._lock:
                manager._check_open()
                if (getattr(manager, "_phased_engine_owner", None) is not self
                        or type(cache) is not RaggedBatchKVCache or cache.runtime is not manager):
                    raise KVUnsupportedError("phased OLMoE work item lacks its live manager lease")
                manager.request_table.owned_batch(cache.states)
                if len(cache.states) > 1:
                    if cache.query_lengths != (1,) * len(cache.states):
                        raise KVUnsupportedError("multi-request MoE execution only accepts terminal Decode rows")
                    requestwise_decode = True
        return execute_sparse_layers(executor, state, self.attention_units, self.runtime.run_units,
                                     self.resident, self.blocks, requestwise_decode)


    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.expert_transfer is not None:
                for ticket in tuple(self.expert_transfer._tickets.values()):
                    ticket.ready_event.synchronize()
                    self.expert_transfer.activate(ticket)
                self.expert_transfer.compute_stream.synchronize()
                self.expert_transfer.close()
        except BaseException as error:
            if getattr(self, "_phased_manager", None) is None:
                self.stack.close()  # preserve the legacy single-request close protocol
            else:
                self.stack.__exit__(type(error), error, error.__traceback__)
            raise
        else:
            self.stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class OlmoeStreamingEngine(SparseMoEStreamingEngine):
    """Compatibility entry point bound to the original OLMoE numerical path."""
    adapter_type = OlmoeModelAdapter
    attention_executor_type = OlmoeAttentionExecutor
    @staticmethod
    def _attention_plan(config, *args):
        if getattr(config, "model_type", None) != "olmoe":
            raise ValueError("OLMoE streaming plan requires an OLMoE config")
        return olmoe_native_attention_plan(config, *args)


def execute_sparse_layers(executor, state, attention_units, run_units, resident, blocks,
                          requestwise_decode=False):
    """Shared ordered attention, residual and sparse FFN loop for streamed or CPU work."""
    for layer, units in enumerate(attention_units):
        state = run_units(executor, state, units=units)
        residual = state.hidden_states
        normalized = executor._requestwise_rms_norm(
            residual,
            resident["model.layers.{}.post_attention_layernorm.weight".format(layer)],
            executor.config.rms_norm_eps,
        )
        output, _router_logits = (blocks[layer](normalized, requestwise_decode=True)
                                  if requestwise_decode else blocks[layer](normalized))
        state.hidden_states = residual.to(output.dtype) + output
        state.layer_values = {}
    return state
