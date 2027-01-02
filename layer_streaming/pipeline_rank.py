"""Explicit Dense PP bootstrap shared by CPU reference and protected Native execution.

A topology lists logical devices in rank order. The process-local torch device
is passed independently after the launcher has applied its device mask.
"""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from . import dense_fusion, diagnostic_taps as taps
from .adapter import ExecutionPolicy, PlacementMode
from .attention.paged import default_paged_registry
from .attention.paged.reference import GatherSDPAPrefillBackend, LegacyGatherSDPAReferenceBackend
from .backend_capability import BackendSelection
from .backend_plan import resolve_backend_plan
from .batch_schedule import BatchExecution, BatchScheduleCapability, RAGGED_CHUNKS
from .dense_compute import packed_mode
from .engine import DenseRankStreamingEngine, plan_dense_rank_budget
from .kv import PagedKVRuntime
from .kv_policy import KVPolicy
from .model_config import check_entry_discovery, load_local_model_config
from .model_registry import check_dense_execution, resolve_model
from .parallel_topology import (load_rank_host_arena, plan_pipeline_ranks, slice_pipeline_execution_plan,
                                validate_pipeline_checkpoint)
from .placement import _check_dense_layout, resident_selection

_CPU_GATHER = LegacyGatherSDPAReferenceBackend.name


@dataclass(frozen=True)
class RankPlan:
    config: object
    global_plan: object
    plan: object
    topology: tuple
    rank: object
    capability: BatchScheduleCapability
    backend_plan: object
    budget: object
    fusions: tuple
    attention_mode: str
    numerics: object
    phased_model: object
    device: torch.device
    limits: tuple
    options: dict
    return_logits: bool
    logits_observer: object
    headers_validated: bool
    gate_row_tiles: bool = False
    decode_output_bmm: bool = False
    decode_input_bmm: bool = False
    decode_head_bmm: bool = False
    decode_o_lt: bool = False
    decode_down_warp: bool = False
    math_policy: str | None = None
    preparation: object = None

    @property
    def phase_workspace_bounds(self):
        execution = self.capability.execution
        return execution.prefill_required_bytes, execution.decode_reserved_bytes

    def fusion_sites(self, head_rows=None):
        """Static eligibility. No submitted operator is inferred from a selection."""
        last = self.rank.layer_stop == self.plan.geometry.num_hidden_layers
        sites = []
        def site(name, layer, operation, exclusion=None):
            selected = name in self.fusions
            sites.append(dict(rank=self.rank.rank, layer=layer, name=name, site=operation,
                              planned=selected, applicable=exclusion is None,
                              exclusion=exclusion or (None if selected else "not_selected")))
        for layer in self.rank.kv_layer_ids:
            site("qkv", layer, "qkv")
            site("gate_up", layer, "gate_up")
            site("residual_rms", layer, "post_attention")
            end = layer + 1 == self.rank.layer_stop
            site("residual_rms", layer, "next_input",
                 ("model_end" if last else "pipeline_boundary") if end else None)
            site("silu_mul", layer, "silu_mul")
            site("rope_kv", layer, "rope_kv")
        site("final_head", None, "final_head", "non_terminal_rank" if not last else
             "empty_head_selection" if head_rows == () else None)
        return tuple(sites)


def _cpu_capability(g, page, width, context, chunk, tokens, mode):
    geometry = (g.num_attention_heads, g.num_key_value_heads, g.head_dim)
    if mode == "bucketed_sdpa":
        from .attention.paged.bucketed_kv import bucketed_workspace
        def bound(q, total):
            return bucketed_workspace(width, context, q, total, *geometry, 2, page)
    else:
        def bound(q, total):
            return GatherSDPAPrefillBackend().estimate_ragged_prefill_bound(
                width, context, q, total, *geometry, 2)
    decode = bound(1, width)
    execution = BatchExecution(True, mode == "requestwise", width, width, bound(chunk, tokens),
                               decode, decode, attention_mode=mode)
    return BatchScheduleCapability(prefill_mode=RAGGED_CHUNKS, decode_widths=range(1, width + 1),
        full_prefill_tokens=chunk, visible_tokens=context, reservation_tokens=context,
        max_consecutive_prefills=2, page_size=page, aggregate_prefill_tokens=tokens, execution=execution,
        phase_routes=(("prefill", _CPU_GATHER), ("decode", _CPU_GATHER)))


def _rank_plan(checkpoint, topology, rank_index, *, device, page_size, page_count, max_active,
               max_batch_size, max_work_item_tokens, prefill_chunk_tokens, max_context_tokens, top_k,
               requestwise_linear=True, dense_compute_mode=None, attention_mode="requestwise", nested_decode=False,
               fusions=(), gate_row_tiles=False, decode_output_bmm=False, lower_right_prefill=False,
               decode_input_bmm=False, requestwise_suffix_flash=False, decode_head_bmm=False, decode_o_lt=False,
               decode_down_warp=False, return_logits=False, logits_observer=None,
               slots=2, prefetch_depth=2, resident_prefix_layers=0, resident_layer_ids=None,
               max_inflight=1, communication_bytes=0,
               gpu_weight_budget_bytes=None, pinned_budget_bytes=None, host_budget_bytes=None,
               gpu_free_bytes=None, safety_margin_bytes=0, workspace_mib=None, sm="sm89",
               vocab_chunk_bytes=4 << 20, validate_headers=True, live, recorded, prior_policy=None):
    metadata = isinstance(checkpoint, dict)
    if metadata and (live or validate_headers):
        raise ValueError("sealed configuration alone is limited to offline planning")
    device = torch.device(device)
    cpu = device.type == "cpu"
    if (not cpu and (device.type != "cuda" or device.index is None)
            or type(validate_headers) is not bool or (live and not validate_headers)):
        raise ValueError("pipeline requires CPU or a concrete local CUDA device and verified live headers")
    if live and recorded:
        raise ValueError("historical plans are read-only")
    if cpu:
        device = torch.device("cpu")
    topology = tuple(topology)
    if (type(rank_index) is not int or not 0 <= rank_index < len(topology)
            or any(type(x) not in (tuple, list) or len(x) != 2 for x in topology)):
        raise ValueError("expected an ordered device/layer-count topology and one rank index")
    positive = (page_size, page_count, max_active, max_batch_size, max_work_item_tokens,
                prefill_chunk_tokens, max_context_tokens, top_k, slots, max_inflight, vocab_chunk_bytes)
    if (any(type(n) is not int or n < 1 for n in positive)
            or any(type(n) is not int or n < 0 for n in
                   (prefetch_depth, resident_prefix_layers, communication_bytes, safety_margin_bytes))
            or max_batch_size > max_active or prefetch_depth > slots
            or not max(max_batch_size, prefill_chunk_tokens) <= max_work_item_tokens
            <= max_batch_size * prefill_chunk_tokens
            or type(return_logits) is not bool or type(requestwise_linear) is not bool
            or (logits_observer is not None and not callable(logits_observer))):
        raise ValueError("invalid rank width, token, result or resource limits")
    names = dense_fusion.normalize(fusions)
    packed = packed_mode(dense_compute_mode, requestwise_linear)
    from tools.t08_controls import (ComputePolicy, DECODE_GRAPH_POLICIES, FRAGMENT_POLICY, HEAD_POLICIES,
                                    ENDPOINT_POLICIES, HISTORICAL_POLICIES, INPUT_POLICIES, MATH_POLICY, VARLEN_POLICIES)
    # The original diagnostic names remain the input surface. Resolve them
    # through the same dependency graph as the worker before creating a plan.
    compute = ComputePolicy(nested_decode=nested_decode, gate_row_tiles=gate_row_tiles,
                            decode_output_bmm=decode_output_bmm, lower_right_prefill=lower_right_prefill,
                            decode_input_bmm=decode_input_bmm, requestwise_suffix_flash=requestwise_suffix_flash,
                            decode_head_bmm=decode_head_bmm, decode_o_lt=decode_o_lt, decode_down_warp=decode_down_warp)
    compute.validate(device=device.type, timing=False, packed=packed, attention=attention_mode,
                     fusions=names, sm=sm)
    if prior_policy is not None and (not recorded or not compute.active or prior_policy not in HISTORICAL_POLICIES):
        raise ValueError("invalid historical math policy")
    math_policy = prior_policy if recorded else (MATH_POLICY if compute.active else None)
    if (not packed and not requestwise_linear or attention_mode not in ("requestwise", "bucketed_sdpa")
            or names and (not packed or attention_mode != "bucketed_sdpa")):
        raise ValueError("fusion requires explicit joint packed Linear and bucketed SDPA")
    spec = resolve_model(checkpoint)
    config = (load_local_model_config(checkpoint, metadata_only=True) if metadata
              else load_local_model_config(checkpoint))
    check_entry_discovery(checkpoint, spec, config)
    adapter = spec.adapter()
    g = adapter.build_geometry(config)
    if resident_layer_ids is not None:
        resident_layer_ids = resident_selection(g.num_hidden_layers, resident_prefix_layers, resident_layer_ids)
    if (max_context_tokens > g.max_position_embeddings or top_k > g.vocab_size
            or not 0 <= resident_prefix_layers <= g.num_hidden_layers):
        raise ValueError("rank exceeds model positions, vocabulary or layer count")
    if "rope_kv" in names:
        from .kv.rope_kv_source import rope_kv_workspace
        rope_kv_workspace(max_work_item_tokens, g.num_attention_heads, g.num_key_value_heads, g.head_dim)
    phased = None
    if cpu:
        backend = resolve_backend_plan(config, "serve", device="cpu", plan_only=not live,
                                       phased="cpu_dense_reference", width=max_batch_size).require()
        numerics = adapter.declare_research_batch_model(config, cpu_pipeline=True).dense_numerics
        capability = _cpu_capability(g, page_size, max_batch_size, max_context_tokens,
                                     prefill_chunk_tokens, max_work_item_tokens, attention_mode)
        if page_size not in LegacyGatherSDPAReferenceBackend().capability().page_sizes:
            raise ValueError("CPU Gather reference does not support this page size")
    else:
        from .attention_target import AttentionTarget
        from .attention.paged.native_varlen_research import NativeVarlenResearchPlan, PREFILL, SDPA
        if (any(type(n) is not int or n <= 0 for n in
                (gpu_weight_budget_bytes, pinned_budget_bytes, host_budget_bytes, workspace_mib))
                or (names and sm != "sm89")):
            raise ValueError("Native PP needs explicit memory limits and supported fused kernels")
        if math_policy in VARLEN_POLICIES and lower_right_prefill and min(max_batch_size, page_count) > 1:
            # Bound live K, not the potentially much larger padded rectangle.
            # A visible token needs a cache entry and every owner a page.
            from .attention.paged.bucketed_sdpa import check_varlen_span
            live_tokens = min(page_count*page_size, min(page_count, max_batch_size)*max_context_tokens)
            check_varlen_span(live_tokens, g.num_attention_heads, g.head_dim)
        research = NativeVarlenResearchPlan(target=AttentionTarget(sm), device_index=device.index,
            provider=SDPA, geometry=(g.num_attention_heads, g.num_key_value_heads, g.head_dim),
            page_size=page_size, max_batch_requests=max_batch_size, max_visible_length=max_context_tokens,
            max_prefill_tokens=prefill_chunk_tokens, max_prefill_batch_tokens=max_work_item_tokens,
            workspace_bytes=workspace_mib << 20, attention_mode=attention_mode, nested_decode=nested_decode,
            lower_right_prefill=lower_right_prefill, requestwise_suffix_flash=requestwise_suffix_flash)
        backend = resolve_backend_plan(config, "serve", device=str(device), plan_only=not live,
            phased=SDPA, prefill=PREFILL, decode=SDPA, width=max_batch_size).with_phased_service(
                research.registry(), prefill=PREFILL, decode=SDPA, research_plan=research)
        phased = backend.qualify_service_model(config, device=device, expected_adapter_type=type(adapter))
        capability, numerics = backend.service.capability, phased.dense_numerics
    check_dense_execution(resolve_model(config), g, numerics.executor_type)
    policy = ExecutionPolicy(embedding_mode=PlacementMode.RESIDENT if cpu else PlacementMode.STREAMED,
        lm_head_mode=PlacementMode.STREAMED if not cpu and numerics.stream_lm_head else PlacementMode.RESIDENT,
        slot_count=slots, prefetch_depth=prefetch_depth, vocab_chunk_bytes=vocab_chunk_bytes,
        linear_backend=numerics.linear_backend)
    full = adapter.build_execution_plan(config, policy)
    _check_dense_layout(full)
    ranks = plan_pipeline_ranks(full, (d for d, _ in topology), (n for _, n in topology))
    rank = ranks[rank_index]
    if validate_headers:
        validate_pipeline_checkpoint(checkpoint, full)
    options = dict(slots=slots, prefetch_depth=prefetch_depth, resident_prefix_layers=resident_prefix_layers,
                   resident_layer_ids=resident_layer_ids,
                   max_inflight=max_inflight, communication_bytes=communication_bytes,
                   page_size=page_size, page_count=page_count, max_batch_tokens=max_work_item_tokens,
                   gpu_weight_budget_bytes=gpu_weight_budget_bytes, pinned_budget_bytes=pinned_budget_bytes,
                   host_budget_bytes=host_budget_bytes, gpu_free_bytes=gpu_free_bytes,
                   safety_margin_bytes=safety_margin_bytes, requestwise_linear=requestwise_linear,
                   attention_workspace_bytes=capability.execution.total_reserved_bytes, pipeline=True)
    preparation = None
    if compute.descriptors:
        from .projection_budget import prepare
        local_plan = slice_pipeline_execution_plan(full, rank)
        logical_head = vector_head = False
        fragments = math_policy == FRAGMENT_POLICY
        logical_qkv = False
        if math_policy in INPUT_POLICIES and decode_input_bmm and packed and not names:
            # Chunk and token limits are ceilings. A legal ticket may split
            # earlier, even if the ordinary scheduler would consume the prompt.
            # One owner needs two prompt positions and an output reservation.
            prompt = min(max_context_tokens, page_size*page_count) - 1
            if prompt >= 2:
                rows = min(max_work_item_tokens, min(max_batch_size, page_count)
                           * min(prompt, prefill_chunk_tokens), page_size*page_count - 1)
                if max(prompt, rows) >= 2**31:
                    raise ValueError("out-of-range partial projection geometry")
                logical_qkv = True
        if math_policy in HEAD_POLICIES and decode_down_warp and rank == ranks[-1]:
            from .input_bmm import head_layout
            # v8 also admits work where the ordinary and diagnostic
            # selections cover exactly the same complete input. Historical
            # fragmented or complete-prompt plans keep their original costs.
            live_pair = max_batch_size > 1 and max_work_item_tokens >= 2
            whole_pair = prefill_chunk_tokens >= 2 and max_work_item_tokens >= 4
            if decode_head_bmm and "final_head" not in names and live_pair and (fragments or whole_pair or math_policy in ENDPOINT_POLICIES):
                logical_head = head_layout(local_plan, phase="prefill")[0] == local_plan.geometry.vocab_size
            if math_policy in DECODE_GRAPH_POLICIES and "final_head" in names:
                vector_head = head_layout(local_plan, phase="decode")[0] == local_plan.geometry.vocab_size
        capacity = prepare(local_plan, final=rank == ranks[-1], fusions=names,
                           max_batch_size=max_batch_size, page_count=page_count, page_size=page_size,
                           max_context_tokens=max_context_tokens, decode_input_bmm=decode_input_bmm,
                           decode_head_bmm=decode_head_bmm, decode_o_lt=decode_o_lt,
                           decode_down_warp=decode_down_warp,
                           logical_graph=decode_down_warp and math_policy is not None,
                           logical_head=logical_head, fragment_head=fragments and logical_head,
                           vector_head=vector_head, logical_qkv=logical_qkv, math_policy=math_policy,
                           prefill_chunk_tokens=prefill_chunk_tokens,
                           max_work_item_tokens=max_work_item_tokens)
        if math_policy is not None:
            preparation = capacity
            options.update(projection_host_bytes=capacity.host_reserve_bytes,
                           projection_workspace_bytes=capacity.workspace_bytes + capacity.selection_bytes)
    if cpu:
        from .entry_manifest import check_cpu_capacity, cpu_resident_limit
        local = slice_pipeline_execution_plan(full, rank)
        kv = len(rank.kv_layer_ids) * page_count * page_size * g.num_key_value_heads * g.head_dim * 4
        if metadata:
            # The archive reader owns no resident payload. Its current
            # machine cannot attest the original worker's free memory.
            if any(type(n) is not int or n <= 0 for n in (rank.host_weight_bytes, kv)):
                raise ValueError("invalid recorded CPU reference capacity")
        else:
            check_cpu_capacity(rank.host_weight_bytes, kv, cpu_resident_limit())
        if host_budget_bytes is not None and (type(host_budget_bytes) is not int
                or host_budget_bytes < rank.host_weight_bytes + kv + capability.execution.total_reserved_bytes):
            raise ValueError("CPU rank exceeds explicit host capacity")
        budget = None
    else:
        local, budget = plan_dense_rank_budget(full, rank, config, practical_sdpa=True, **options)
    options.update(top_k=top_k, dense_compute_mode=dense_compute_mode)
    limits = (max_active, max_batch_size, max_work_item_tokens, prefill_chunk_tokens, max_context_tokens)
    return RankPlan(config, full, local, ranks, rank, capability, backend, budget, names, attention_mode,
                    numerics, phased, device, limits, options, return_logits, logits_observer, validate_headers,
                    gate_row_tiles=gate_row_tiles, decode_output_bmm=decode_output_bmm,
                    decode_input_bmm=decode_input_bmm, decode_head_bmm=decode_head_bmm, decode_o_lt=decode_o_lt,
                    decode_down_warp=decode_down_warp, math_policy=math_policy, preparation=preparation)


def plan_pipeline_rank(checkpoint, topology, rank_index, **options):
    """Metadata only. The returned BackendPlan cannot be used to open any live device."""
    return _rank_plan(checkpoint, topology, rank_index, live=False, recorded=False, **options)


def plan_recorded_rank(checkpoint, topology, rank_index, *, math_policy=None, **options):
    """Rebuild historical receipts only, preserving their producer's budget."""
    return _rank_plan(checkpoint, topology, rank_index, live=False, recorded=True,
                      prior_policy=math_policy, **options)


class _CPUWeights(dict):
    device = torch.device("cpu")


class _CPUStage:
    """CPU equivalent of MixedDtypeRuntime.run over a checked local arena."""
    device = torch.device("cpu")

    def __init__(self, spec, weights, linear):
        self.plan = spec.plan
        self.weights = weights
        self.backend_phase_plan = linear
        self.phase_execution = spec.capability.execution
        self.phase_workspace_bounds = spec.phase_workspace_bounds
        self.max_work_item_requests = spec.limits[1]
        self.max_work_item_tokens = spec.limits[2]
        self._physical = {name: (tensor, tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)
                          for name, tensor in weights.items()}

    def check_weights(self):
        if set(self.weights) != set(self._physical):
            raise ValueError("local CPU weight set changed")
        for name, (bound, address, shape, dtype) in self._physical.items():
            actual = self.weights[name]
            if (actual is not bound or actual.data_ptr() != address or actual.shape != shape
                    or actual.dtype != dtype or actual.device != self.device or not actual.is_contiguous()):
                raise ValueError("local CPU weight binding changed: " + name)

    def run(self, executor, state):
        from .mixed_runtime import MixedDtypeRuntime, _physical_linear_guard
        self.check_weights()
        meta = MixedDtypeRuntime._work_for_state(executor, state)
        rows = self.backend_phase_plan.check_item(meta, executor.requestwise_linear)
        mapping = self.backend_phase_plan.backends_for_phase(meta.phase)
        self.physical_shapes = {}
        executor.set_linear_contract(_physical_linear_guard(self.plan, mapping, meta.phase, rows,
                                                            self.physical_shapes))
        observing = taps.enabled()
        try:
            for unit in self.plan.units:
                consumers = {}
                if observing:
                    def consume(name, owners, m):
                        consumers.setdefault(name, []).append((owners, m))
                    executor.set_weight_consumer_observer(consume)
                try:
                    state = executor(unit, self.weights, state)
                finally:
                    if observing:
                        executor.set_weight_consumer_observer(None)
                if observing:
                    taps.emit("rank_cpu_unit", layer=unit.layer_id, operation=unit.operation, unit=unit.unit_id,
                              consumers=consumers, resident=True, h2d_bytes=0)
            return state
        finally:
            executor.set_linear_contract(None)


class PipelineRankEngine:
    """One admitted rank. Resource and scheduling receipts stay bound to these exact objects."""

    def __init__(self, checkpoint, spec):
        self._stack = ExitStack()
        self.closed = False
        self.spec = spec
        self.rank, self.topology, self.plan = spec.rank, spec.topology, spec.plan
        self.device, self.capability, self.budget = spec.device, spec.capability, spec.budget
        self.precision_policy = None
        self._local_binding = None
        try:
            self._open(checkpoint)
        except BaseException:
            self.close()
            raise

    def _open(self, checkpoint):
        spec, stack = self.spec, self._stack
        g, opts = self.plan.geometry, spec.options
        cpu = self.device.type == "cpu"
        if not spec.headers_validated or spec.backend_plan.plan_only:
            raise ValueError("an offline rank cannot be used as a live binding")
        from tools.t08_controls import MATH_POLICY
        if (spec.math_policy not in (None, MATH_POLICY) or
                (spec.preparation is not None and spec.preparation.fragment_head)):
            raise ValueError("historical projection plans cannot run live")
        self._checkpoint = checkpoint
        self.input_bmm = None
        self.head_bmm = None
        self.output_lt = None
        self.down_warp = None
        self.grouped_projection = None
        if cpu:
            provider = prefill = _CPU_GATHER
            registry = default_paged_registry(load_cuda=False)
        else:
            service = spec.backend_plan.service
            provider, prefill, registry = service.decode, service.prefill, service.registry
            service.check_registered_route()
            if opts["gpu_free_bytes"] is None:
                raise ValueError("live CUDA pipeline needs verified free memory before allocating KV")
            prep = spec.preparation
            if prep is not None and prep.streams:
                from .grouped_projection import GroupedProjection
                self.grouped_projection = GroupedProjection(self.device, prep.streams)
                stack.callback(self.grouped_projection.close)
            if prep is not None and prep.multi:
                if spec.decode_input_bmm:
                    from .input_bmm import InputBMM
                    self.input_bmm = InputBMM(self.device, g, spec.fusions, prep.decode_widths)
                    stack.callback(self.input_bmm.close)
                if spec.decode_head_bmm and self.rank == self.topology[-1]:
                    from .input_bmm import HeadBMM
                    self.head_bmm = HeadBMM(self.device, self.plan, prep.decode_widths)
                    stack.callback(self.head_bmm.close)
                if spec.decode_o_lt:
                    from .input_bmm import OutputBMM
                    self.output_lt = OutputBMM(self.device, g, prep.decode_widths)
                    stack.callback(self.output_lt.close)
                # The existing explicit Down control now uses the same
                # parallel owner graph for both phases. No redundant kernel.
                if spec.decode_down_warp and self.grouped_projection is None:
                    raise ValueError("missing Decode owner graph")
        kv = self.kv_runtime = stack.enter_context(PagedKVRuntime(
            layer_count=len(self.rank.kv_layer_ids), num_query_heads=g.num_attention_heads,
            num_kv_heads=g.num_key_value_heads, head_dim=g.head_dim, page_count=opts["page_count"],
            page_size=opts["page_size"], dtype=torch.bfloat16, device=self.device, allow_reference=cpu,
            policy=KVPolicy(attention_backend=provider, page_size=opts["page_size"]),
            provider_registry=registry, prefill_backend=prefill))
        if cpu:
            backend = spec.backend_plan
            name, = {t.backend for u in self.plan.units for t in u.tensors}
            if name != "bf16_linear":
                raise ValueError("CPU reference requires the BF16 Linear contract")
            limit = spec.limits[3] if opts["requestwise_linear"] else spec.limits[2]
            self.backend_plan = backend.with_linear(
                self.plan, BackendSelection(name, name), device=self.device,
                prefill_m_values=(1, limit), prefill_m_limit=limit,
                decode_widths=self.capability.decode_widths, requestwise_linear=opts["requestwise_linear"])
            linear = self.backend_plan.linear_for(self.plan, device=self.device)
            arena, views, allocation, fill = load_rank_host_arena(checkpoint, spec.global_plan, self.rank)
            self.weights = _CPUWeights(views)
            stack.callback(self.weights.clear)
            self.timings_seconds = dict(arena_allocation=allocation, checkpoint_fill=fill)
            if arena.numel() != self.rank.host_weight_bytes or set(views) != set(self.rank.weight_names):
                raise ValueError("CPU rank weights differ from physical ownership")
            self.executor = stack.enter_context(spec.numerics.executor_type(
                spec.config, self.weights, kv_cache=kv, top_k=opts["top_k"],
                requestwise_linear=opts["requestwise_linear"], dense_compute_mode=opts["dense_compute_mode"],
                logits_observer=spec.logits_observer))
            self.executor._pipeline_return_logits = spec.return_logits
            self.streaming_runtime = _CPUStage(spec, self.weights, linear)
            if spec.attention_mode == "bucketed_sdpa":
                kv._pipeline_cpu_buckets = self
                kv.attention_backend._pipeline_cpu_buckets = self
        else:
            from .execution_precision import WorkerPolicy
            self.precision_policy = WorkerPolicy()
            engine = stack.enter_context(DenseRankStreamingEngine(
                spec.config, checkpoint, spec.global_plan, self.rank, self.device, kv,
                backend_plan=spec.backend_plan, phased_model=spec.phased_model,
                return_logits=spec.return_logits, logits_observer=spec.logits_observer, **opts))
            if engine.local_plan != self.plan or engine.budget != self.budget:
                raise ValueError("live rank changed the validated storage plan or budget")
            self.plan = engine.local_plan
            self.backend_plan = engine.backend_plan
            self.weights, self.executor = engine.resident, engine.executor
            self.streaming_runtime = engine.runtime
            self._storage = (engine.store, engine.vocab_runtime, engine.runtime.resource_envelope,
                             engine.transformer_placement, engine.store.load_generation)
            self.timings_seconds = engine.timings_seconds
        self.backend_phase_plan = self.streaming_runtime.backend_phase_plan
        self.streaming_runtime._pipeline_binding = self
        self.executor._pipeline_binding = self
        self._route = (kv.dispatcher, kv.attention_backend, kv.kv_kernel_backend,
                       kv.dispatcher.registry.get(kv.dispatcher.prefill_provider_name).attention_backend)
        self._objects = (self.executor, self.weights, kv, self.streaming_runtime, self.backend_plan,
                         self.backend_phase_plan, self.plan, self.spec, self.capability, self.precision_policy,
                         self.input_bmm, self.head_bmm, self.output_lt, self.down_warp, self.grouped_projection,
                         self.spec.preparation)
        self.verify(self.streaming_runtime)
        if not cpu:
            self._local_binding = spec.phased_model.bind(kv, self.executor, self.streaming_runtime)
        self.schedule_binding = self.bind(self.streaming_runtime)

    def _live_storage(self):
        """Reconcile allocated buffers with the local envelope before a Native submission."""
        from .resource_accounting import nbytes
        store, vocab, envelope, placement, generation = self._storage
        runtime, kv = self.streaming_runtime, self.kv_runtime
        if (runtime.store is not store or runtime.resident is not self.weights
                or runtime.resource_envelope is not envelope or store.load_generation != generation
                or runtime.transformer_placement is not placement or store.plan is not self.plan
                or runtime.prefetch_depth != self.budget.prefetch_depth
                or runtime.slot_count != self.spec.options["slots"]
                or len(runtime.transfer_slots) != runtime.slot_count
                or len(runtime.workspace_slots) != runtime.slot_count
                or self.executor.vocab_runtime is not vocab
                or (vocab is not None and (vocab.runtime is not runtime or vocab.store is not store))):
            raise ValueError("rank storage, vocabulary, prefetch or placement changed")
        stats = store.resource_stats()
        live = dict(resident=runtime.resident.nbytes, transfers=sum(map(nbytes,runtime.transfer_slots)),
                    workspace=sum(map(nbytes,runtime.workspace_slots)), kv=nbytes(kv.store.keys)+nbytes(kv.store.values),
                    pinned=stats["pinned_bytes"] + (vocab.extra_pinned_cpu_bytes if vocab is not None else 0),
                    pageable=stats["pageable_bytes"])
        envelope.check_live(**live)
        return live

    def weight_receipt(self):
        """Compare every loaded local view with its bound checkpoint header."""
        manifest = validate_pipeline_checkpoint(self._checkpoint, self.spec.global_plan)
        cpu = self.device.type == "cpu"
        if cpu:
            self.streaming_runtime.check_weights()
        observed = []
        for name in self.rank.weight_names:
            if name in self.plan.aliases:
                continue
            source = self.plan.source_name(name)
            header = manifest.tensors[source]
            tensor = self.weights[name] if cpu else self.streaming_runtime.store.view(name)
            offset = tensor.storage_offset() * tensor.element_size()
            size = tensor.numel() * tensor.element_size()
            if (tensor.shape != header.shape or tensor.dtype != torch.bfloat16 or tensor.device.type != "cpu"
                    or not tensor.is_contiguous() or size != header.nbytes
                    or (not cpu and offset != self.plan.host_offsets[name])):
                raise ValueError("loaded rank view differs from checkpoint header")
            observed.append(dict(name=name, source=source, shard=Path(header.file).name,
                                 data_offsets=header.data_offsets, arena_offset=offset,
                                 shape=tuple(tensor.shape), nbytes=size, dtype=str(tensor.dtype)))
        if sum(r["nbytes"] for r in observed) != self.rank.host_weight_bytes:
            raise ValueError("rank loaded bytes do not match physical ownership")
        return dict(weights=observed, aliases=dict(self.plan.aliases),
                    live_allocations=None if cpu else self._live_storage(),
                    mode="cpu_resident" if cpu else self.streaming_runtime.store.mode.value,
                    resident_load=None if cpu else self.weights.load_receipt,
                    placement=None if cpu else self.streaming_runtime.transformer_placement.as_dict())

    def attention_budget(self, phase):
        if phase not in ("prefill", "decode"):
            raise ValueError("unknown local attention phase")
        return self.spec.phase_workspace_bounds[0 if phase == "prefill" else 1]

    def verify_cpu_attention(self, kv):
        bucketed = self.spec.attention_mode == "bucketed_sdpa"
        if (kv is not self.kv_runtime or kv.device.type != "cpu" or kv.dispatcher.allow_reference is not True
                or type(kv.attention_backend) is not LegacyGatherSDPAReferenceBackend
                or kv.attention_backend is not self._route[1] or kv.kv_kernel_backend is not self._route[2]
                or kv.dispatcher.prefill_provider_name != _CPU_GATHER or kv.dispatcher.provider_name != _CPU_GATHER
                or getattr(kv, "_pipeline_cpu_buckets", None) is not (self if bucketed else None)
                or getattr(kv.attention_backend, "_pipeline_cpu_buckets", None) is not (self if bucketed else None)):
            raise ValueError("CPU Gather attention binding differs from the planned provider")

    def verify(self, runtime, executor=None):
        """Validate stage and optional distributed facade without starting a transaction."""
        kv, local, plan = self.kv_runtime, self.streaming_runtime, self.plan
        opts = self.spec.options
        g = plan.geometry
        actual = (self.executor, self.weights, kv, local, self.backend_plan, self.backend_phase_plan,
                  plan, self.spec, self.capability, self.precision_policy,
                  self.input_bmm, self.head_bmm, self.output_lt, self.down_warp, self.grouped_projection,
                  self.spec.preparation)
        prep = self.spec.preparation
        multi = prep is not None and prep.multi
        if (self.closed or self.budget is not self.spec.budget
                or (prep is not None and bool(prep.streams)) is not (self.grouped_projection is not None)
                or (multi and self.spec.decode_input_bmm) is not (self.input_bmm is not None)
                or (multi and self.spec.decode_o_lt) is not (self.output_lt is not None)
                or self.down_warp is not None
                or (multi and self.spec.decode_down_warp and self.grouped_projection is None)
                or (multi and self.spec.decode_head_bmm and self.rank == self.topology[-1]) is not (self.head_bmm is not None)
                or any(a is not b for a, b in zip(actual, self._objects, strict=True))
                or (executor is not None and self.executor is not executor)
                or self.rank != self.spec.rank or self.topology != self.spec.topology
                or self.capability is not self.spec.capability or self.device != self.spec.device
                or local.plan is not plan or local.device != self.device or local._pipeline_binding is not self
                or self.executor._pipeline_binding is not self or self.executor.resident is not self.weights
                or type(self.executor) is not self.spec.numerics.executor_type
                or self.executor.config is not self.spec.config or self.executor.top_k != opts["top_k"]
                or self.executor.dense_compute_mode != opts["dense_compute_mode"]
                or self.executor.requestwise_linear is not opts["requestwise_linear"]
                or self.executor._pipeline_return_logits is not self.spec.return_logits
                or local.backend_phase_plan is not self.backend_phase_plan
                or local.phase_execution is not self.capability.execution
                or local.phase_workspace_bounds != self.spec.phase_workspace_bounds):
            raise ValueError("rank execution, precision or placement binding changed")
        if runtime is not local:
            from .pipeline_window import WindowPipelineRuntime
            if (type(runtime) is not WindowPipelineRuntime or self.rank != self.topology[0]
                    or runtime.executor is not self.executor or runtime.kv_runtime is not kv
                    or runtime.streaming_runtime is not local or runtime.rank != self.rank
                    or runtime.plan is not plan or tuple(runtime.topology) != self.topology
                    or runtime.backend_phase_plan is not self.backend_phase_plan):
                raise ValueError("distributed Linear plan belongs to another pipeline runtime")
        route = (kv.dispatcher, kv.attention_backend, kv.kv_kernel_backend,
                 kv.dispatcher.registry.get(kv.dispatcher.prefill_provider_name).attention_backend)
        if (any(a is not b for a, b in zip(self._route, route, strict=True))
                or kv.device != self.device or kv.dtype != torch.bfloat16 or kv.policy.dtype.value != "bf16"
                or kv.layer_count != len(self.rank.kv_layer_ids)
                or kv.page_size != opts["page_size"] or kv.page_pool.page_count != opts["page_count"]
                or kv.active_tier_enabled or kv.selection.name != "dense"
                or (kv.num_query_heads, kv.num_kv_heads, kv.head_dim)
                != (g.num_attention_heads, g.num_key_value_heads, g.head_dim)):
            raise ValueError("local KV store, writer or Attention route changed")
        if self.device.type == "cpu":
            self.verify_cpu_attention(kv)
        else:
            self._live_storage()
            self.backend_plan.service.check_registered_route(kv.dispatcher)
            kv.attention_backend.verify_runtime_writer(kv)
        linear = self.backend_plan.linear_for(plan, device=self.device)
        if linear is not self.backend_phase_plan:
            raise ValueError("foreign rank-local Linear sidecar")
        linear.check_runtime(plan, self.device)
        return self

    def verify_stage(self, rank, plan, executor, weights, runtime):
        if (rank != self.rank or plan is not self.plan or weights is not self.weights
                or runtime is not self.streaming_runtime or dense_fusion.selected() != self.spec.fusions):
            raise ValueError("stage is not the authorized rank, local plan or fusion combination")
        self.verify(runtime, executor=executor)

    def check_item(self, meta, cache):
        active, width, tokens, chunk, context = self.spec.limits
        execution = self.capability.execution
        if (cache.runtime is not self.kv_runtime or cache.query_lengths != meta.query_lengths
                or getattr(cache.cache, "batch_execution", execution) is not execution
                or meta.width > min(active, width) or sum(meta.query_lengths) > tokens
                or max(meta.query_lengths) > chunk or max(meta.sequence_lengths) > context):
            raise ValueError("rank work differs from KV ownership, token limits or execution plan")
        execution.operator_shape(meta.phase, meta.width)
        self.backend_phase_plan.check_item(meta, self.executor.requestwise_linear)
        if self.device.type == "cuda":
            envelope = self.streaming_runtime.resource_envelope
            if envelope.phase_workspace != execution.total_reserved_bytes:
                raise ValueError("rank workspace reservation changed")
            envelope.check_step(sum(meta.query_lengths), self.attention_budget(meta.phase))
            self.streaming_runtime.enable_transfer_capture(taps.enabled(), sink=(
                (lambda ledger: taps.emit("rank_transfer", ledger=ledger)) if taps.enabled() else None))
            self.precision_policy(meta)
        else:
            cache.cache._pipeline_cpu_rotary = "rope_kv" in self.spec.fusions
            if torch.is_autocast_enabled("cpu") or torch.get_default_dtype() != torch.float32:
                raise ValueError("CPU reference precision or autocast changed")

    def bind(self, runtime):
        from .batch_schedule_compat import _bind_pipeline_stage
        return _bind_pipeline_stage(self, runtime, self._local_binding)

    def close(self):
        if not self.closed:
            self.closed = True
            self._stack.close()

    def __enter__(self):
        if self.closed:
            raise RuntimeError("pipeline stage is closed")
        return self

    def __exit__(self, *_):
        self.close()


def build_pipeline_rank(checkpoint, topology, rank_index, **options):
    """Open a local stage only after validating global headers and rank admission."""
    return PipelineRankEngine(checkpoint, _rank_plan(checkpoint, topology, rank_index, live=True, recorded=False, **options))
