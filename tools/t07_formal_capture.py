"""Additional six-role dispatch evidence for explicit SM89 execution profiles.

No device access. Scheduled tokens come from the frozen case and physical
dispatches come from the original unmodified Chrome events.
"""
from collections import Counter, defaultdict

from .practical_kineto import layer_proofs, replay_dense, require
from .t06_gemm_proof import _fields, _same, _tiles


def capture_selection(profile, native, limits):
    """Only the unchanged requestwise control may omit its execution selection."""
    from .t07_selection import KEYS, selection
    if KEYS.intersection(native):
        return selection(dict(profile=profile,native=native,limits=limits))
    if profile == "native_practical_sdpa" and native.get("sm") == "sm89":
        require("attention_mode" not in native and _same(limits.get("prefetch_depth",2),2),
                "a changed capture requires its complete execution selection")
    return None


def enabled(plan):
    return plan.precision_sha256 is not None or plan.attention == "bucketed_sdpa"


def record_attention(step, row, probes):
    """Join per-layer route records to correlated SDPA parents and leaf events."""
    operations = row["operations"]
    step["sdpa_events"] = [dict(layer=o["layer"], qkv=o["events"][0]["sdpa_input"], mask=o["mask"])
                           for o in operations]
    step["leaf_events"] = [e for op in operations for e in op["events"]]
    for layer in layer_proofs(row):
        target = probes[step["tick"],layer]
        for key in ("operands", "sdpa_events", "operand_checks", "inverse_checks"):
            target[key] = [rec for rec in step[key] if rec["layer"] == layer]


def _head_copies(plan, tick, events):
    """Chunk DMA and vocabulary GEMMs differ in size. Check both boundaries."""
    observed = [e for e in events if e["name"] == "vocab_copy"]
    expected = []
    if plan.storage == "streamed" and any(tick.outputs):
        for tile, (start, length) in enumerate(_tiles(plan, tick.phase)):
            for pos in range(start, start+length, plan.chunk_rows):
                end = min(pos + plan.chunk_rows, plan.vocab)
                expected.append(dict(tile=tile, slot=tile % plan.slots, start=pos, end=end,
                                     nbytes=2*plan.hidden*(end-pos)))
    require(len(observed) == len(expected), "missing or additional vocabulary transfers")
    for event, want in zip(observed, expected, strict=True):
        _fields(event, want, "vocabulary copy")
    embeddings = [e for e in events if e["name"] == "vocab_embedding_ready"]
    require(len(embeddings) == 1, "missing or duplicate input embedding transfer")
    _fields(embeddings[0], dict(nbytes=2*plan.hidden*sum(tick.lengths)), "input embedding")


def _check_fusions(step, plan, activity):
    from .r6_proof import verify_step
    if plan.fusions:
        _fields(step, dict(rms_norm_eps=plan.rms_norm_eps), "normalization")
    checks = ([dict(layer=i, matches=[True, True]) for i in range(plan.layers)]
              if "rope_kv" in plan.fusions else [])
    _fields(step, dict(rotary_checks=checks), "independent rotary")
    project_all = not plan.role.endswith("-ordinary")
    counts = verify_step(step, plan.fusions, layers=plan.layers, geometry=plan.geometry,
                         hidden=plan.hidden, intermediate=plan.intermediate, vocab=plan.vocab,
                         storage=plan.storage, project_all=project_all)
    require(len(step["fusions"]) == len(activity["fusion_kernels"]), "fusion kernel count mismatch")
    for rec, event in zip(step["fusions"], activity["fusion_kernels"], strict=True):
        _fields(event, {k:rec[k] for k in ("name", "operation", "layer")}, "physical fusion")
        require(event["kernels"] and event["kernel_us"] > 0, "missing fused device activity")
        if rec["name"] == "rope_kv":
            require(rec["detail"]["mirror"] is True, "diagnostic requires post-RoPE key mirror")
        if rec["operation"] == "norm_projection":
            require(len(rec["inputs"]) == (3 if project_all else 4), "wrong fused head selection")
    return counts


def verify(doc, trace, rows, plan):
    """Validate the same observations at collection and on independent replay."""
    if not enabled(plan):
        return None
    _fields(doc, dict(mode=plan.mode, attention_mode=plan.attention, fusion_names=plan.fusions,
                      prefetch_depth=plan.prefetch_depth, precision_sha256=plan.precision_sha256,
                      storage=plan.storage), "formal execution")
    require(len(rows) == len(trace["segments"]) == len(plan.steps) == len(doc["steps"]),
            "wrong formal dispatch denominator")
    by_tick = defaultdict(list)
    for event in doc["events"]:
        by_tick[event["tick"]].append(event)
    counts = Counter()
    calls = kernels = 0
    for segment, step, row, tick in zip(trace["segments"], doc["steps"], rows, plan.steps, strict=True):
        _fields(step, dict(selected_rows=tick.selected, page_size=plan.page_size, mode=plan.mode,
                           attention_mode=plan.attention, vocab_chunk_mib=plan.vocab_chunk_mib),
                "formal scheduled projection")
        if plan.storage == "streamed":
            _fields(step, dict(vocab_slot_bytes=plan.slot_bytes, vocab_chunk_rows=plan.chunk_rows),
                    "physical vocabulary slot")
        if plan.attention == "bucketed_sdpa":
            _fields(step, dict(leaf_events=[e for op in row["operations"] for e in op["events"]],
                               sdpa_events=[dict(layer=o["layer"], qkv=o["events"][0]["sdpa_input"],
                                                 mask=o["mask"]) for o in row["operations"]]),
                    "physical SDPA parent or child")
        events = by_tick[step["tick"]]
        _head_copies(plan, tick, events)
        gemms = [e for e in events if e["name"] == "dense_gemm"]
        activity = replay_dense(segment, step, doc["pid"], gemms)
        calls += activity["linear_calls"]
        kernels += activity["linear_kernel_count"]
        counts.update(_check_fusions(step, plan, activity))
    if plan.attention == "bucketed_sdpa":
        from .release_d2_routes import validate_comparison
        validate_comparison(dict(doc, steps=[dict(s,device_activity=r)
                                             for s,r in zip(doc["steps"], rows, strict=True)]))
    require(set(counts) == set(plan.fusions) and all(n > 0 for n in counts.values()),
            "unexecuted fusion selection")
    return dict(mode=plan.mode, attention=plan.attention, fusions=dict(counts),
                linear_calls=calls, linear_kernels=kernels, prefetch_depth=plan.prefetch_depth)


def bind_capture(cap, doc):
    """Relate raw rows, append/transfer ledgers and SDPA observations to this capture."""
    from .practical_device_evidence import binding_tag
    from .practical_cuda_capture import _hash_rows
    require(cap["device_binding"] == binding_tag(doc), "different raw and device observations")
    events = {(e["tick"],e["layer"]):e for e in cap["events"]}
    require(len(events) == len(cap["events"]) == len(doc["steps"]) * doc["layers"],
            "duplicate or missing per-layer attention event")
    hashes = defaultdict(list)
    for call, work, step in zip(cap["calls"],cap["physical_work"],doc["steps"],strict=True):
        _fields(step, dict(tick=call["tick"], phase=call["phase"], labels=call["owners"],
                           owners=call["request_ids"], inputs=call["ids"], selected=call["selected"],
                           start_positions=[pp[0] for pp in call["positions"]], transfers=work["transfers"]),
                "raw/device join")
        for item in step["tensors"]:
            if item["name"] == "logits":
                label = step["labels"][step["owners"].index(item["owner"])]
                hashes[label].extend(item["sha256"])
        if doc["attention_mode"] == "bucketed_sdpa":
            for layer in range(doc["layers"]):
                event = events[step["tick"],layer]
                for key in ("operands","sdpa_events","leaf_events","operand_checks","inverse_checks"):
                    require(_same(event[key], [x for x in step[key] if x["layer"] == layer]),
                            "different raw/device attention owner or backend")
    for key, matrix in cap["raw"].items():
        require(hashes[key] == (_hash_rows(matrix) if len(matrix) else []),
                "different full-vocabulary row bytes")
