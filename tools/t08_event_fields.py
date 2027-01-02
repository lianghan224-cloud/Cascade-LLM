"""Field contracts of PP rank JSON events, before value and timeline checks.

Specialized readers also bind these operators to their admitted shapes.
Timing may not contain observations of those operators. This check is also
used on the ordinary CPU archive path, so keep it independent of torch.
"""
from .t08_controls import DIAGNOSTIC_FLAGS


_BASE = frozenset("event session pid rank thread time_ns".split())
_TICKET = "step microbatch phase ids epochs starts lengths input_end_rows valid_rows head_rows"
_ACTIVATION = "microbatch step dtype file shape nbytes"
_OPEN = frozenset(("attention_mode fusions host_weight_bytes layer_start layer_stop limits local_device "
                   "local_weights logical_device precision requestwise_linear timings").split())
_LOAD = frozenset("aliases live_allocations mode placement resident_load weights".split())
_CPU_TIMES = {"arena_allocation", "checkpoint_fill"}
_GPU_TIMES = _CPU_TIMES | {"resident_load", "runtime_components_ready", "runtime_ready"}
_FLAGS = set(DIAGNOSTIC_FLAGS)
_TIMED = {"timing_work", "prefetch_depth"}


def _fields(**scopes):
    return {k: frozenset(v.split()) for k, v in scopes.items()}


# pipeline_window, pipeline_trace and the scheduler.
_COMMON = _fields(
    connected="control activation ordered_ranks frame_bytes contract version",
    admitted="request_id epoch prompt_length capacity",
    released="id epoch free_pages",
    terminal="id epoch status generated free_pages",
    stage_start=_TICKET,
    stage_done=_TICKET+" layer_start layer_stop kv_lengths kv_pages logits_file",
    candidate_ready="step microbatch ids valid_rows outcome nbytes",
    activation_send=_ACTIVATION, activation_recv=_ACTIVATION,
    precision="microbatch precision",
    forward_posted="step microbatch reserved_replies reserved_reply_bytes reserved_return_bytes",
    middle_forward_posted="microbatch count capacity",
    return_posted="microbatch",
    inflight="step microbatch count capacity",
    ack="microbatch source_rank reply",
    transfer_complete="microbatch direction",
    result="microbatch ids outcome",
    commit=_TICKET+" cancelled delivered_rows tokens",
    token="microbatch id epoch position next_input token",
    last_consume="microbatch source",
    drained="free_pages owners page_count",
)
# t08_worker service events.
_SERVICE = _fields(
    listening="host port",
    client_input="id index prompt_sha256",
    service_write="client_receipt epoch id position sse value",
)
_CLI = _fields(
    submitted="at id prompt_length requested", request_done="epoch id status tokens",
    cancel="id at", cancel_inflight="id epoch occupied capacity free_pages",
    reorder="at ids", inputs="microbatch tokens",
    hold_enter="microbatch", hold_exit="microbatch",
    duplex_pending="microbatch", hold_release="microbatch",
    local_transfer="profile receipt step",
)
# Optional local observers. Preserve old whole schemas; do not mix their fields.
_DISPATCH = tuple(frozenset(v.split()) for v in (
    "leaves step", "leaves step bmm", "leaves step bmm clock_order submitted",
    "leaves step bmm clock_order sequence",
    # The independent observer adds a matrix summary, followed by Lt and Down traces.
    "leaves step bmm matrix", "leaves step bmm matrix lt_actual",
    "leaves step bmm matrix lt_actual down_actual",
))
_TRACE = "dtype layer layout owner_ids phase q_lengths shape start_positions"
_KV = "event_id layer operation_id pages stream"
_COPY = "event_id layer nbytes operation phase reuse_event_id slot stream transfer_id"
_TAPS = _fields(
    **dict.fromkeys(("attention_out", "hidden", "k_pre_rope", "k_post_rope", "q_pre_rope",
                     "q_post_rope", "v", "kv_read_k", "kv_read_v", "kv_write_k", "kv_write_v", "logits"), _TRACE),
    kv_visible_k=_TRACE+" kv_lengths", kv_visible_v=_TRACE+" kv_lengths",
    kv_allocate="generation logical_block owner_id page_id pool",
    kv_release="generation logical_block owner_id page_id pool",
    kv_last_read=_KV, kv_wait=_KV, kv_write=_KV, kv_stream_wait=_KV+" target_stream",
    rank_transfer="ledger", rank_cpu_unit="consumers h2d_bytes layer operation resident unit",
    weight_h2d_begin=_COPY, weight_h2d_end=_COPY, weight_retire=_COPY, weight_wait=_COPY,
    vocab_reuse="event_id slot stream",
    vocab_copy="end event_id nbytes slot start stream tile",
    vocab_copy_wait="event_id slot stream tile", vocab_retire="event_id slot stream tile",
    vocab_drained="event_id stream", vocab_embedding_ready="event_id nbytes stream",
    vocab_embedding_wait="event_id stream", vocab_head_wait="event_id stream",
    vocab_head_input="event_id stream vocab_size",
)


def _require(ok, event):
    if not ok:
        raise ValueError(f"unexpected PP event fields for {event}")


_LAYOUTS = {"row_bmm", "column_bmm", "output_bmm", "input_bmm", "head_bmm", "output_lt", "down_warp",
            "logical_graph", "logical_lt"}


# PipelineTrace binds the envelope. These payloads belong to different
# producers. A completion or observer claim cannot be attached to a tap.
_ROUTE_FIELDS = {
    "engine", "workload", "execution_path", "status", "route_result", "fallback", "fallback_reason",
    "residency_path", "cold_page_migration", "error", "completion_fence_id", "fence_pending",
    "unresolved_error", "configured_provider", "dispatcher_selected", "dispatcher_backend",
    "engine_invoked", "request_id", "request_ids", "session_id", "layer", "kv_length", "token_step",
    "attention_call_id", "host_execute_ms",
}
_GROUP_FIELDS = {
    "layer", "phase", "indices", "owner_ids", "positions", "batch_size", "q_lengths", "kv_lengths",
    "q_shape", "k_shape", "v_shape", "output_shape", "mask_shape", "groups", "mask_kind", "is_causal",
    "scale", "backend", "q_padding_tokens", "kv_padding_tokens", "logical_score_elements",
    "physical_score_elements", "valid_score_elements", "extra_score_elements", "kv_gather_bytes",
    "kv_alignment_columns", "gqa_expansion_bytes", "mask_bytes", "workspace_bytes",
}
_VARLEN_FIELDS = {"operator", "cu_q", "cu_k", "max_q", "max_k", "packed_kv_bytes"}
_REQUEST_FIELDS = {
    "point", "layer", "phase", "owner_id", "q_shape", "k_shape", "v_shape", "start", "length",
    "visible", "padding", "is_causal", "masked", "provider", "shape", "dtype",
}
_SUFFIX_FIELDS = {"mask_kind", "backend", "mask_bytes"}

_GEMM_FIELDS = frozenset(("phase layer operation mode logical_width owner_ids rows_per_owner b t m n k "
                          "input_shape weight_shape output_shape dtype device storage vocab_start").split())
_MICROBATCH_ENVELOPE = {"event", "session", "rank", "pid", "thread", "time_ns", "microbatch"}
_FUSION_FIELDS = {"name", "operation", "layer", "precision", "inputs", "outputs", "detail"}


def _record_fields(row, fields, label):
    """Bare callback arguments or one complete PipelineTrace event, never a partial envelope."""
    expected = fields | _MICROBATCH_ENVELOPE if "event" in row else fields
    _require(row.keys() == expected, label + " fields")


def projection_fields(row, *, cpu=False):
    """Close each producer's payload before validating its geometry and dispatch."""
    fields = set(_GEMM_FIELDS)
    _require(not cpu or "implementation" not in row, "CUDA projection on CPU")
    if "implementation" in row:
        kind = row["implementation"]
        _require(type(kind) is str and (kind in _LAYOUTS or kind in ("linear", "cooperative")),
                 "unknown GEMM implementation")
        fields.add("implementation")
        if kind in _LAYOUTS:
            fields.add(kind)
        if kind == "cooperative" and "vector_plan" in row:
            fields.add("vector_plan")
        if kind in ("linear", "logical_graph") and row.get("operation") == "lm_head":
            fields.update(("projection_stream", "head_plan"))
        if (kind in ("linear", "logical_graph") and row.get("operation") == "down_proj"
                and row.get("phase") == "prefill" and "down_plan" in row):
            fields.add("down_plan")
    _record_fields(row, fields, "GEMM")


def activation_fields(ticket, width, owner, direction, capture=False):
    """Expected stage payload from a trusted width and the admitted microbatch."""
    rows = ticket["lengths"]
    _require(type(width) is int and width > 0 and type(owner) is int and owner >= 0
             and direction in ("send", "recv") and type(capture) is bool
             and type(rows) in (tuple, list) and rows and all(type(v) is int and v > 0 for v in rows),
             "activation geometry")
    count = sum(rows)
    path = f"activation-{owner}-{ticket['microbatch']}-{direction}.pt" if capture else None
    return dict(step=ticket["step"], shape=[1, count, width], dtype="torch.bfloat16",
                nbytes=2*count*width, file=path)


def _duration(value):
    from math import isfinite
    return type(value) in (int, float) and value >= 0 and (type(value) is int or isfinite(value))


def validate_route(data, ticket, layer, configured, provider, *, cpu):
    """Bind a PP paged-dispatch record to this admission, never to its neighbors.

    KVExecution._route_context reports a scalar owner and the end of its
    pending append only for singleton dispatch. The PP engine uses neither
    active-tier migration IDs nor a KV-internal session or token step.
    A CUDA completion is matched to its route by the rank timeline.
    """
    from .t06_gemm_proof import _fields as match
    ids, starts, lengths = ticket["ids"], ticket["starts"], ticket["lengths"]
    phase = ticket["phase"]
    _require(type(data) is dict and data.keys() == _ROUTE_FIELDS
             and _duration(data["host_execute_ms"]), "Attention submission")
    _require(phase in ("prefill", "decode") and len(ids) == len(starts) == len(lengths) > 0
             and all(type(n) is int and n >= 0 for n in starts)
             and all(type(n) is int and n > 0 for n in lengths), "Attention ticket")
    single = len(ids) == 1
    # The caller supplies the explicit phase, including one-row prefill suffixes.
    workload = ("decode" if phase == "decode" else "full_prefill" if not any(starts)
                else "short_suffix" if max(lengths) <= 4 else "chunked_prefill")
    fence = data["completion_fence_id"]
    if not cpu:
        _require(type(fence) is str and fence not in ("", "unavailable"), "Attention fence")
    match(data, dict(layer=layer, request_ids=ids, request_id=ids[0] if single else "unavailable",
                     kv_length=starts[0]+lengths[0] if single else "unavailable",
                     session_id="unavailable", token_step="unavailable", attention_call_id="unavailable",
                     residency_path="unavailable", cold_page_migration="unavailable",
                     workload=workload, error="unavailable", execution_path="paged_dispatcher",
                     engine_invoked=True, configured_provider=configured, dispatcher_selected=provider,
                     dispatcher_backend=provider, engine=provider, fallback=False, unresolved_error=False,
                     route_result="engine_returned", fallback_reason="unavailable",
                     status="completed" if cpu else "submitted", fence_pending=not cpu,
                     completion_fence_id="unavailable" if cpu else fence), "PP Attention route")


def validate_group(group, session, count):
    """Bind a complete process group's successful exits in producer order."""
    _require(type(group) is dict and group.keys() == {"session", "elapsed", "workers"}
             and type(session) is str and session and group["session"] == session
             and type(count) is int and count > 0 and type(group["workers"]) is list
             and len(group["workers"]) == count, "worker group identity")
    _require(_duration(group["elapsed"]), "group elapsed time")
    pids = []
    for rank, row in enumerate(group["workers"]):
        _require(type(row) is dict and row.keys() == {"rank", "pid", "exit"}
                 and type(row["rank"]) is int and row["rank"] == rank
                 and type(row["exit"]) is int and row["exit"] == 0
                 and type(row["pid"]) is int and row["pid"] > 0, "worker group identity or exit")
        pids.append(row["pid"])
    _require(len(set(pids)) == count, "worker PID ownership")
    return pids


def validate_ready(ready):
    """The service publishes a single loopback endpoint for this session."""
    _require(type(ready) is dict and ready.keys() == {"host", "port", "session"}
             and ready["host"] == "127.0.0.1" and type(ready["port"]) is int and 0 < ready["port"] < 2**16
             and type(ready["session"]) is str and ready["session"], "service endpoint")


def validate_result(result, active, *, timing=False):
    """The timing service has no CLI output list and admits no diagnostic policy."""
    from .t08_controls import policy_receipt
    _require(type(timing) is bool and not (timing and active), "service policy")
    policy_receipt(result, active=active)
    expected = {"session", "steps", "microbatches", "drained"}
    if timing:
        _require(result.keys() == expected, "service result")
        return
    expected.add("requests")
    if "math_policy" in result:
        expected.add("math_policy")
    _require(result.keys() == expected and type(result["requests"]) is list
             and all(type(r) is dict and r.keys() == {"id", "status", "tokens", "epoch"}
                     for r in result["requests"]), "CLI result")


def validate_event(row, *, timing=False, last_rank=None, cpu=False):
    """Check one parsed row. Rank identity, version and causal order are checked by callers."""
    _require(type(timing) is bool and type(cpu) is bool and type(row) is dict and _BASE <= row.keys()
             and type(row["event"]) is str, "rank envelope")
    name = row["event"]
    payload = row.keys() - _BASE
    if name == "rank_open":
        expected = _OPEN | (payload & _FLAGS)
        if timing:
            # The bound legacy CPU Gloo work file can predate this pair.
            if payload & _TIMED:
                expected |= _TIMED
        elif row.get("local_device") != "cpu":
            expected |= payload & {"math_policy", "preparation"}
        times = _CPU_TIMES if row.get("local_device") == "cpu" else _GPU_TIMES
        _require(payload == expected and type(row["timings"]) is dict and row["timings"].keys() == times
                 and all(_duration(t) for t in row["timings"].values()), name)
        return
    _require(not cpu or name != "precision", "GPU precision on CPU rank")
    if name in _COMMON:
        expected = _COMMON[name]
    elif timing:
        expected = _SERVICE.get(name)
    elif name == "rank_load":
        expected = _LOAD if cpu else _LOAD | (payload & {"math_policy"})
        if cpu:
            _require(row.get("live_allocations") is None and row.get("placement") is None
                     and row.get("resident_load") is None, name)
        _require(type(row.get("weights")) is list and all(
            type(w) is dict and w.keys() == {"arena_offset", "data_offsets", "dtype", "name",
                                             "nbytes", "shape", "shard", "source"}
            for w in row["weights"]), name)
    elif name == "tap":
        point = row.get("point")
        _require(type(point) is str, name)
        if point == "rank_sdpa":
            suffix = not cpu and bool(payload & _SUFFIX_FIELDS)
            _record_fields(row, _REQUEST_FIELDS | _SUFFIX_FIELDS if suffix else _REQUEST_FIELDS, name)
            return
        _require(point in _TAPS, point)
        # diagnostic_taps.fence_point and stream_wait require a CUDA event.
        _require(not cpu or point not in ("kv_last_read", "kv_wait", "kv_write", "kv_stream_wait"),
                 "CUDA KV fence on CPU rank")
        expected = _TAPS[point] | {"microbatch", "point"}
    elif name == "local_dispatch":
        _require(payload in _DISPATCH and type(row["step"]) is int and row["step"] >= 0
                 and type(row["leaves"]) is dict and type(row.get("matrix", {})) is dict
                 and all(type(row.get(key, [])) is list for key in
                         ("bmm", "lt_actual", "down_actual", "clock_order")), name)
        return
    elif name == "local_transfer":
        _require(payload == _CLI[name] and type(row["step"]) is int and row["step"] >= 0
                 and type(row["profile"]) is dict and type(row["receipt"]) is dict, name)
        return
    elif name == "gemm":
        projection_fields(row, cpu=cpu)
        return
    elif name == "fusion":
        _record_fields(row, _FUSION_FIELDS, name)
        return
    elif name == "attention_route":
        _record_fields(row, {"route_id", "layer_global", "route"}, name)
        _require(type(row["route"]) is dict and row["route"].keys() == _ROUTE_FIELDS, name)
        return
    elif name == "attention_group":
        variable = not cpu and bool(payload & _VARLEN_FIELDS)
        _record_fields(row, _GROUP_FIELDS | _VARLEN_FIELDS if variable else _GROUP_FIELDS, name)
        return
    elif name == "attention_completion":
        expected = {"route_id", "status", "unresolved_error", "error"}
    else:
        expected = _CLI.get(name)
    _require(payload == expected, name)
    if name == "ack":
        # A middle rank only confirms consumption. The last rank also describes candidates.
        # _packet / _archive_ack bind which peer is allowed to send each shape.
        common = {"consumed", "kv_lengths", "microbatch", "step", "work"}
        final = common | {"dtypes", "ids", "outcome", "shape"}
        peer = row["source_rank"]
        _require(type(peer) is int and peer > 0 and type(row["reply"]) is dict, name)
        choices = (common, final)
        if last_rank is not None:
            _require(type(last_rank) is int and peer <= last_rank, name)
            choices = (final if peer == last_rank else common,)
        _require(row["reply"].keys() in choices, name)
    if name == "tap" and "pages" in row:
        _require(type(row["pages"]) is list and all(
            type(p) is dict and p.keys() == {"generation", "logical_block", "owner_id", "page_id", "pool"}
            for p in row["pages"]), name)