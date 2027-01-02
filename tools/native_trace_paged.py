"""Single-request CPU probes around real Cascade execution and paged Attention."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from layer_streaming.attention.paged import native_varlen_pack as pack
from layer_streaming.attention.paged.abi import PagedAttentionInput
from layer_streaming.attention.paged.reference import (
    LegacyGatherSDPAReferenceBackend, ReferencePagedExactBackend,
)
from layer_streaming.batch_schedule import WorkItemMeta
from layer_streaming.kv import PagedKVRuntime, RaggedBatchKVCache
from layer_streaming.kv_policy import KVPolicy
from layer_streaming import ExecutionPolicy, PlacementMode
from layer_streaming.checkpoint import CheckpointManifest
from layer_streaming.model_config import load_local_model_config
from layer_streaming.model_registry import resolve_model
from layer_streaming.parallel_topology import load_rank_host_arena, plan_pipeline_ranks
from tools.serve_gloo_pp_cpu import LocalBatchRuntime, Resident
from tools.native_trace_io import observe_sdpa, require, schedule, snapshot, tokens

EXACT = ReferencePagedExactBackend.name
GATHER = LegacyGatherSDPAReferenceBackend.name


def resident_plan(checkpoint):
    """Validate checkpoint metadata only. No model allocation or execution."""
    config = load_local_model_config(checkpoint)
    adapter = resolve_model(config).adapter()
    facts = adapter.declare_research_batch_model(config)
    plan = adapter.build_execution_plan(config, ExecutionPolicy(
        # A full BF16 row must fit even when the head is resident.
        vocab_chunk_bytes=max(4096, config.hidden_size * 2),
        embedding_mode=PlacementMode.RESIDENT,
        lm_head_mode=PlacementMode.RESIDENT,
    ))
    plan.verify_checkpoint_binding(checkpoint)
    CheckpointManifest.from_path(checkpoint).validate(
        plan.checkpoint_specs(), allow_extra=False, reject_extra_projection_bias=True,
    ).raise_for_error()
    rank, = plan_pipeline_ranks(plan, ["cpu"])
    return config, facts, plan, rank


def resident_model(checkpoint):
    """Use the service loader, execution plan and registered Dense executor."""
    config, facts, plan, rank = resident_plan(checkpoint)
    _, host, _, _ = load_rank_host_arena(checkpoint, plan, rank)
    local = LocalBatchRuntime(plan, Resident(host, torch.device("cpu")))
    return SimpleNamespace(config=config, executor=facts.dense_numerics.executor_type, local=local)


def runtime(case, geometry, provider, layers):
    h, hk, d = geometry
    p = case["page_size"]
    capacity = len(case["prompt_ids"]) + len(case["forced_ids"]) + 1
    return PagedKVRuntime(
        layer_count=layers, num_query_heads=h, num_kv_heads=hk, head_dim=d,
        page_count=(capacity + p - 1) // p, page_size=p, dtype=torch.bfloat16,
        device="cpu", allow_reference=True, prefill_backend=provider,
        policy=KVPolicy(attention_backend=provider, page_size=p),
    )


def bind(kv, state, phase, n):
    cache = RaggedBatchKVCache(kv, [state])
    cache.work_item_meta = WorkItemMeta.capture(phase, [state], (n,))
    cache.set_work_item((n,))
    return cache


def equal(actual, expected, name):
    require(actual.dtype == expected.dtype and actual.shape == expected.shape,
            f"{name} shape/dtype")
    if not torch.equal(actual, expected):
        where = (actual != expected).nonzero()[0].tolist()
        raise ValueError(f"{name} mismatch at {where}")


def readback(cache, layer, history, record):
    # Read via ownership's logical table. Expected data never uses a page ID,
    # append map or selected-page index. Check all old tokens on every append.
    table = cache.states[0].block_table
    ids = table.physical_page_ids()
    record.current["physical_pages"] = list(ids)
    for name, pool in zip("kv", cache.runtime.store.layer_view(layer)):
        read = torch.cat([pool[i].transpose(0, 1) for i in ids])[:record.end]
        record.save_extra("read_" + name, read)
        equal(read, history[name], "read_" + name)


def check_pack(request, record, geometry):
    # Shadow capture inside the real provider call while its pins are live.
    # Only the operand pack runs. No Flash ABI invocation or substitution.
    p = request.page_size
    budget = pack.workspace_requirement((record.end,), geometry, p)
    lookup = pack.prepare_lookup_torch(
        request, expected_device="cpu", host_abi_type=PagedAttentionInput,
        rows=1, max_visible=record.end, geometry=geometry, page_size=p, workspace_bytes=budget,
    )
    args, _ = pack.pack_torch_operands(request, lookup)
    for name, operand in zip(("q", "k", "v", "cu_q", "cu_k"), args):
        record.save_extra("pack_" + name, operand)
    equal(args[3], torch.tensor([0, 1], dtype=torch.int32), "pack_cu_q")
    equal(args[4], torch.tensor([0, record.end], dtype=torch.int32), "pack_cu_k")
    record.current["shadow_pack"] = dict(max_q=args[5], max_k=args[6])


@contextmanager
def observe_cache(cache, record, history, provider, *, swap=False):
    append = cache.append_only
    target = record.layer
    active = [False]
    backend = {EXACT: ReferencePagedExactBackend, GATHER: LegacyGatherSDPAReferenceBackend}[provider]
    execute = backend._execute

    def capture(layer, k, v):
        active[0] = layer == target
        if not active[0]:
            return append(layer, k, v)
        for name, x in zip("kv", (k, v)):
            saved = snapshot(tokens(x))
            record.row("write_" + name, saved, target)
            history[name] = torch.cat([history[name], saved]) if name in history else saved
            require(len(history[name]) == record.end, "logical history discontinuity")
        result = append(layer, k, v)
        if swap and record.start == 0:
            page = cache.states[0].block_table.physical_page_ids()[0]
            pool = cache.runtime.store.layer_view(layer)[1]
            require(record.end >= 2, "V swap requires two tokens")
            pool[page, :, :2].copy_(pool[page, :, :2].flip(1))
        readback(cache, layer, history, record)
        return result

    def inspect(backend_self, request, phase, **kw):
        if active[0]:
            require(phase == record.current["phase"], "provider phase differs from scheduled phase")
            require(backend_self.name == provider, "unexpected provider")
            record.current.update(engine=backend_self.name, scale=request.softmax_scale)
            p = request.page_size
            pages = record.current["physical_pages"]
            valid = [min(record.end - pos, p) for pos in range(0, record.end, p)]
            require(request.causal and request.flat_block_table.tolist() == pages
                    and request.logical_block_ids.tolist() == list(range(len(valid)))
                    and request.page_valid_tokens.tolist() == valid
                    and request.sequence_lengths.tolist() == [record.end],
                    "provider selected a noncanonical KV prefix")
            record.current["selected_valid"] = valid
            for name, pool in zip("kv", (request.key_pool_view, request.value_pool_view)):
                selected = torch.cat([pool[i, :, :n].transpose(0, 1)
                                      for i, n in zip(pages, valid)])
                equal(selected, history[name], "selected_" + name)
            positions = request.query_positions
            equal(positions.long(), torch.arange(record.start, record.end), "provider positions")
            record.save_extra("query", request.query)
            record.save_extra("visible", torch.arange(record.end)[None, :] <= positions[:, None])
            if phase == "decode":
                check_pack(request, record,
                           (request.num_query_heads, request.num_kv_heads, request.head_dim))
        output = execute(backend_self, request, phase, **kw)
        if active[0]:
            record.row("provider_out", output.output, target)
            prefix = f"step{record.start}."
            for source in ("sdpa", "pack"):
                if source == "sdpa" and provider != GATHER:
                    continue
                if source == "pack" and phase != "decode":
                    continue
                equal(record.extra[prefix + source + "_q"], request.query, source + "_q")
                groups = request.num_query_heads // request.num_kv_heads
                for name, x in history.items():
                    equal(record.extra[prefix + source + "_" + name],
                          x.repeat_interleave(groups, dim=1), source + "_" + name)
            if provider == GATHER:
                sdpa = record.current["sdpa"]
                if sdpa["mask"]:
                    actual = record.extra[prefix + "sdpa_mask"][0, 0]
                else:
                    actual = torch.ones_like(record.extra[prefix + "visible"])
                    if sdpa["is_causal"]:
                        actual = actual.tril()
                equal(actual, record.extra[prefix + "visible"], "sdpa_mask")
                equal(record.extra[prefix + "sdpa_out"], output.output, "sdpa_out")
            if record.start == 0:
                groups = request.num_query_heads // request.num_kv_heads
                equal(output.output[0], history["v"][0].repeat_interleave(groups, dim=0),
                      "single visible key")
        return output

    with patch.object(cache, "append_only", capture), patch.object(backend, "_execute", inspect), \
            observe_sdpa(record, lambda: active[0]):
        yield
    require("engine" in record.current, "provider was not observed")


def instrument(ex, record, fault):
    detail = record.layer
    def trace(stage, layer, x):
        if stage != "logits":
            record.row(stage, x[0], layer)

    def logits(x):
        if ex.return_full_logits:
            record.row("logits", x[0])
        else:
            record.save_extra("selected", x[0])

    ex.trace_callback = trace
    ex.logits_observer = logits
    if detail is None:
        return
    start = ex._start_attention
    rotate = ex._rotate
    active = [False]

    def enter(layer, state):
        active[0] = layer == detail
        if active[0]:
            if fault == "layer_input" and record.start == 0:
                state.hidden_states = state.hidden_states.clone()
                state.hidden_states[0, 0, 0] += 1
            record.row("norm_input", state.hidden_states[0], layer)
        return start(layer, state)

    def linear(key, x, weight, out):
        if not active[0]:
            return
        op = key.split(".")[-2]
        if op in ("q_proj", "k_proj", "v_proj"):
            record.row(op, out[0], detail)
        if op in ("q_proj", "gate_proj", "o_proj"):
            name = {"q_proj": "norm", "gate_proj": "post_norm", "o_proj": "pre_o"}[op]
            record.row(name, x[0], detail)

    def rotated(state, q, k, v):
        if not active[0]:
            return rotate(state, q, k, v)
        if ex.config.model_type == "qwen3":
            record.row("q_norm", tokens(q), detail)
            record.row("k_norm", tokens(k), detail)
        original = state.position_ids
        try:
            if fault == "position":
                state.position_ids = original + 1
            record.row("positions", state.position_ids[0])
            rq, rk = rotate(state, q, k, v)
        finally:
            state.position_ids = original
        record.row("rope_q", tokens(rq), detail)
        record.row("rope_k", tokens(rk), detail)
        return rq, rk

    ex._start_attention = enter
    ex._rotate = rotated
    ex.linear_trace_callback = linear


def routes(kv, provider):
    observed = kv.profile_stats()["actual_attention_execution_summary"]["executions"]
    require(observed and all(r["engine"] == provider and r["status"] == "completed"
                             and r["fallback_reason"] is None for r in observed),
            "unverified provider")
    require(not kv.page_pool.allocated_pages, "owned pages remain")
    return observed


@torch.inference_mode()
def run(model, case, provider, record=None, *, fault=None, selected=False):
    cfg = model.config
    geom = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    weights = model.local.weights
    executor = model.executor
    history, rows = {}, []
    detail = record is not None and record.layer is not None
    with runtime(case, geom, provider, cfg.num_hidden_layers) as kv:
        request = kv.create_request(len(case["prompt_ids"]) + len(case["forced_ids"]) + 1, 1)
        for start, phase, ids in schedule(case, case["chunk"]):
            cache = bind(kv, request, phase, len(ids))
            positions = cache.create_work_positions("cpu")
            ex = executor(cfg, weights, kv_cache=cache, return_full_logits=not selected,
                          requestwise_linear=True)
            if record is not None:
                record.step(start, phase, ids)
                instrument(ex, record, fault)
            context = (observe_cache(cache, record, history, provider, swap=fault == "v_swap")
                       if detail else nullcontext())
            with context:
                state = ex.begin(torch.tensor([ids]), position_ids=positions,
                                 output_positions=[len(ids) - 1] if selected else None)
                state = model.local.run(ex, state)
                rows.append(ex.finish(state).logits[0].float())
        kv.release(request)
        observed = routes(kv, provider)
    if record is not None:
        record.meta.update(routes=observed, geometry=geom,
                           executor=executor.__module__ + "." + executor.__qualname__)
    return torch.cat(rows)
