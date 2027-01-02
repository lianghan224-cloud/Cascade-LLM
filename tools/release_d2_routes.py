"""Validate every (work item, layer). Counts alone cannot qualify physical operands."""
from collections import Counter
from .release_d2_evidence import demand, checked_active

# Independent acceptance policy. Do not infer a new route from a matching shape.
NAME = "native_flash_sdpa_decode_varlen_research"
PREFILL = "gather_sdpa_prefill"
TICK = "native_packed_varlen"
VARLEN_OP = "aten::_flash_attention_forward"
SDPA = "native_practical_sdpa"
SDPA_OP = "aten::scaled_dot_product_attention"
LEAVES = {"aten::_scaled_dot_product_flash_attention", "aten::_scaled_dot_product_efficient_attention",
          "aten::_scaled_dot_product_attention_math", "aten::_scaled_dot_product_cudnn_attention"}


def validate_routes(calls, events, layers, *, provider=NAME, attention_mode="requestwise"):
    demand(provider in (NAME, SDPA), "undeclared attention route")
    bucketed = attention_mode == "bucketed_sdpa"
    demand(attention_mode == "requestwise" or (bucketed and provider == SDPA),
           "undeclared physical attention mode")
    demand(type(layers) is int and layers > 0 and calls, "no layers/calls")
    for c in calls:
        checked_active(c)
        demand(type(c["tick"]) is int and c["tick"] >= 0 and c["phase"] in ("prefill", "decode"),
               "unknown phase or tick")
    demand(len(set(c["tick"] for c in calls)) == len(calls), "duplicate work tick")
    pairs = {(c["tick"], i): c for c in calls for i in range(layers)}
    fences = set()
    for e in events:
        k = e.get("tick"), e.get("layer")
        demand(all(type(i) is int for i in k) and k in pairs, "duplicate/unbound layer")
        c = pairs.pop(k)
        w = len(c["owners"])
        dec = c["phase"] == "decode"
        p = provider if dec else PREFILL
        b, ops = e.get("binding"), e.get("ops")
        f = e.get("completion_fence_id")
        demand(e.get("cuda_event_observed") is True and e.get("event_class") == "torch.cuda.streams.Event"
               and type(f) is str and f and f != "unavailable" and f not in fences
               and e.get("status") == "completed" and e.get("fallback") is False
               and e.get("unresolved_error") is False and e.get("engine_invoked") is True
               and e.get("route_result") == "engine_returned" and e.get("execution_path") == "paged_dispatcher"
               and type(e.get("request_ids")) is list and all(type(i) is int for i in e["request_ids"])
               and e.get("request_ids") == c["request_ids"]
               and e.get("engine") == e.get("dispatcher_backend") == e.get("dispatcher_selected") == p,
               "wrong route, owner, missing/uncertain fence or fallback")
        fences.add(f)
        demand(type(b) is list and len(b) == 13 + int(bucketed) and b[3] is False
               and b[:5] == [provider, p, "native_decode" if dec else "configured_prefill", False, "cuda_event"]
               and b[5:9] == [p, p, c["phase"], w] and type(b[8]) is int, "phase binding")
        demand(type(ops) is dict and all(type(v) is int and v > 0 for v in ops.values()), "per-layer ATen witness")
        want = "decode"
        if not dec:
            starts = [v[0] for v in c["positions"]]
            qs = [len(v) for v in c["ids"]]
            want = "full_prefill" if not any(starts) else ("short_suffix" if max(qs) <= 4 else "chunked_prefill")
        demand(e.get("workload") == want, "wrong attention workload")
        if provider == SDPA or dec:
            demand(type(b[11]) is int and type(b[12]) is int, "non-integer physical width or call count")
        if dec and provider == NAME:
            demand(b[9:] == [TICK, VARLEN_OP, w, 1] and ops == {VARLEN_OP: 1}, "non-varlen Decode")
        elif bucketed:
            from .t05_attention_proof import _buckets
            sizes = [len(x) for x in _buckets([len(v) for v in c["ids"]],
                                             [p[-1]+1 for p in c["positions"]])]
            demand(b[9:13] == ["bucketed_gather_sdpa", SDPA_OP, max(sizes), len(sizes)]
                   and type(b[13]) in (list, tuple) and all(type(n) is int for n in b[13])
                   and list(b[13]) == sizes and sum(sizes) == w
                   and set(ops) <= LEAVES | {VARLEN_OP}
                   and sum(v for key, v in ops.items() if key in LEAVES) == len(sizes)
                   and ops.get(VARLEN_OP, 0) <= ops.get("aten::_scaled_dot_product_flash_attention", 0),
                   "bucket dispatch widths, calls or physical backend differ")
        else:
            tail = ["requestwise_gather_sdpa", SDPA_OP, 1, w] if provider == SDPA else [None]*4
            demand(b[9:] == tail and set(ops) <= LEAVES | {VARLEN_OP}
                   and sum(v for key, v in ops.items() if key in LEAVES) == w
                   and ops.get(VARLEN_OP, 0) <= ops.get("aten::_scaled_dot_product_flash_attention", 0),
                   "missing/mixed actual per-request Gather SDPA")
    demand(not pairs, "missing physical layer")


def validate_sdpa_operands(calls, events, layers, geometry, *, attention_mode="requestwise", page_size=None):
    """Require the frozen geometry, actual owner views and CPU-side ATen dispatch shapes together."""
    validate_routes(calls, events, layers, provider=SDPA, attention_mode=attention_mode)
    work = {c["tick"]: c for c in calls}
    summaries = {}
    for event in sorted(events, key=lambda e:(e["tick"], e["layer"])):
        c = work[event["tick"]]
        layer = event["layer"]
        ids = c["request_ids"]
        phase = c["phase"]
        operands = event.get("operands")
        leaves = event.get("leaf_events")
        demand(type(operands) is list and type(leaves) is list and operands and leaves
               and all(type(x.get("layer")) is int and x["layer"] == layer for x in (*operands, *leaves))
               and dict(Counter(x["op"] for x in leaves)) == event["ops"],
               "unbound per-layer SDPA dispatch")
        row = dict(phase=phase, request_ids=ids, selected_width=len(ids),
                   input_lengths=[len(t) for t in c["ids"]],
                   sequence_lengths=[p[-1]+1 for p in c["positions"]],
                   operands=operands, leaf_events=leaves)
        if attention_mode == "bucketed_sdpa":
            row.update(owners=ids, q_lengths=row["input_lengths"], positions=c["positions"],
                       attention_mode=attention_mode, page_size=page_size)
            for key in ("sdpa_events", "operand_checks", "inverse_checks"):
                values = event.get(key)
                demand(type(values) is list and all(x["layer"] == layer for x in values),
                       "missing or unbound physical bucket evidence")
                row[key] = values
            from .t05_attention_proof import verify_tick
            widths = verify_tick(row, layer, geometry)
        else:
            from .d3_operand_proof import verify_attention
            widths = verify_attention(row, layer, geometry, attention_mode)
        summary = summaries.setdefault(phase, dict(physical_width=1, operator_calls=0, max_scheduled_requests=0))
        if attention_mode == "bucketed_sdpa":
            demand(widths == list(event["binding"][13]), "bucket leaf and provider widths disagree")
            summary["physical_width"] = max(summary["physical_width"], max(widths))
            summary.setdefault("physical_widths", []).extend(widths)
        summary["operator_calls"] += len(widths)
        summary["max_scheduled_requests"] = max(summary["max_scheduled_requests"], len(ids))
    return summaries

def validate_comparison(doc):
    """Join actual bucket operands, owner restoration and the observed CUDA dispatches."""
    steps,layers,geometry=doc["steps"],doc["layers"],doc["geometry"]
    mode=doc["attention_mode"]
    demand(steps and layers>0 and mode in ("requestwise","bucketed_sdpa"),"unknown comparison contract")
    if mode=="bucketed_sdpa":
        from .t05_attention_proof import verify_steps
        expected=verify_steps(steps,layers,geometry)
    else:
        from .d3_operand_proof import verify_attention
        expected=[[verify_attention(step,i,geometry,mode) for i in range(layers)] for step in steps]
    for s,widths in zip(steps,expected,strict=True):
        ops=s["device_activity"]["operations"]
        demand(s["attention_mode"]==mode and all(e["kernels"] and 0<=e["layer"]<layers for e in ops),
               "missing or unbound SDPA kernels")
        for i,ww in enumerate(widths):
            actual=[op for op in ops if op["layer"]==i]
            demand([op["physical_width"] for op in actual]==ww and sum(ww)==len(s["owners"]),
                   "different CUDA dispatch width or operator count")
            groups=[op["owner"] if mode=="bucketed_sdpa" else [op["owner"]] for op in actual]
            demand(groups==[r["owners"] for r in s["operands"] if r["layer"]==i],
                   "kernel belongs to a different request group")
    return expected
