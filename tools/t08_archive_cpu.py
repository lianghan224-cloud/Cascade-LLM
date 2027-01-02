"""Inspect CPU CLI rank storage and dense consumers using only sealed metadata."""
from math import prod
from types import SimpleNamespace

from .t06_gemm_proof import _GROUPS, _fields, _groups, _int, _need, _projections, _weight
from .t08_event_fields import validate_route
from .t08_model import _required, logical_tensors


def _storage(opened, manifest, units):
    first, stop = opened["layer_start"], opened["layer_stop"]
    g = manifest["geometry"]
    final = stop == g["layers"]
    _need(0 <= first < stop <= g["layers"], "invalid archived CPU stage")
    tied = {"lm_head.weight": "model.embed_tokens.weight"} if g["tied"] else {}
    _fields(manifest, dict(aliases=tied), "archived embedding tie")
    aliases = tied if final else {}
    backing = logical_tensors(manifest)
    keys = []
    for name, shape in _required(g):
        if name.startswith("model.layers."):
            owned = first <= int(name.split(".")[2]) < stop
        elif name == "model.embed_tokens.weight":
            owned = first == 0 or bool(aliases)
        else:
            owned = final
        if owned:
            _fields(backing[name], dict(shape=shape, dtype="BF16"), "CPU tensor")
            keys.append(name)
    keys.sort()
    _fields(opened, dict(local_weights=sorted(keys + list(aliases))), "CPU rank ownership")
    # The CPU loader packs each projection unit first, then remaining physical
    # names in lexical order. Neither shard offsets nor CUDA padding set this layout.
    order = dict.fromkeys(name for _, _, names in units for name in names)
    order.update(dict.fromkeys(keys))
    offset, items = 0, {}
    for name in order:
        header = backing[name]
        start, end = header["offsets"]
        size = 2 * prod(header["shape"])
        _need(_int(start, 0) and _int(end) and end - start == size, "invalid CPU weight extent")
        items[name] = dict(name=name, source=name, shape=header["shape"], dtype="torch.bfloat16",
                           shard=header["shard"], data_offsets=[start, end], nbytes=size, arena_offset=offset)
        offset += size
    _fields(opened, dict(host_weight_bytes=offset), "CPU physical rank budget")
    return dict(mode="cpu_resident", aliases=aliases, weights=[items[name] for name in keys],
                live_allocations=None, resident_load=None, placement=None)


def _cpu_shapes(g, layers, plan, row):
    lengths, selected = row["lengths"], row["head_rows"]
    outputs = lengths if len(selected) == sum(lengths) else [int(i in selected) for i in row["input_end_rows"]]
    ticket = SimpleNamespace(owners=row["ids"], lengths=lengths, outputs=outputs)
    projections = _projections(g["hidden"], g["intermediate"], (g["heads"], g["kv_heads"], g["head_dim"]), ())
    groups = _groups(plan, ticket, False)
    for layer in layers:
        for op, n, k in projections:
            for group in groups:
                yield layer, op, n, k, group
    if layers.stop == g["layers"]:
        for group in _groups(plan, ticket, True):
            yield None, "lm_head", g["vocab"], g["hidden"], group


def _cpu_projection(row, shape, ticket, mode):
    _need(shape is not None, "extra CPU projection")
    layer, op, n, k, group = shape
    owners, lengths = zip(*group)
    m = sum(lengths)
    head = layer is None
    dims = (m,) if head else (1, m)
    _fields(row, dict(phase=ticket["phase"], layer=layer, operation=op, mode=mode,
                      logical_width=len(ticket["ids"]), owner_ids=owners, rows_per_owner=lengths,
                      b=None if head else 1, t=None if head else m, m=m, n=n, k=k,
                      input_shape=(*dims, k), weight_shape=(n, k), output_shape=(*dims, n),
                      dtype="torch.bfloat16", device="cpu", storage="resident" if head else None,
                      vocab_start=0 if head else None), "archived CPU projection")


def _attention_rows(ticket, geometry, layers, page_size, bucketed, prompts, provider):
    from .t08_sdpa_geometry import (plan_buckets, cpu_prefill_buckets, bucketed_breakdown,
                                      _cpu_prefill_padding, owner_fields, rectangle_fields, request_fields)
    h, kv, d = geometry["heads"], geometry["kv_heads"], geometry["head_dim"]
    ids, phase = ticket["ids"], ticket["phase"]
    starts, qs = ticket["starts"], ticket["lengths"]
    ends = [p + q for p, q in zip(starts, qs, strict=True)]
    if bucketed:
        groups = plan_buckets(qs, ends, phase=phase)
        groups = cpu_prefill_buckets(groups, phase=phase, prompts=prompts)
        reservation = bucketed_breakdown(len(ids), max(b.max_kv + b.kv_pad for b in groups),
                                         max(qs), sum(qs), h, kv, d, 2, page_size)["total_bytes"]
        for layer in layers:
            for bucket in groups:
                fields = owner_fields(bucket, layer, phase, ids, h, kv)
                fields.update(rectangle_fields(bucket, h, kv, d, cpu=True, lower=False))
                yield dict(fields, workspace_bytes=reservation)
    else:
        for layer in layers:
            for i, owner in enumerate(ids):
                p, q = starts[i], qs[i]
                pad = _cpu_prefill_padding(p, ends[i], prompts[i]) if phase == "prefill" else (0, 0, 0)
                yield request_fields(layer, phase, owner, p, q, h, d, pad, provider, lower=False)


def checked_cpu_entries(entries, spec, manifest):
    """Join CPU ownership, projection and route metadata before archived_schedule."""
    options = spec["options"]
    _need(spec["device"] == "cpu" and not options["fusions"] and not spec.get("timing"),
          "unexpected archive CPU reader scope")
    plan = SimpleNamespace(mode=options["dense_compute_mode"] or "requestwise")
    bucketed = options["attention_mode"] == "bucketed_sdpa"
    # LegacyGatherSDPAReferenceBackend.name, without tensor or device dependencies.
    provider = "legacy_gather_sdpa_reference"
    opened = loaded = False
    ticket = None
    admitted = {}
    route_id = 0
    for row in entries:
        event = row["event"]
        if event in ("gemm", "attention_route", "attention_group", "stage_done") or (
                event == "tap" and row["point"] in ("rank_sdpa", "rank_cpu_unit")):
            _need(ticket is not None, "unbound CPU operation")
        if event == "rank_open":
            _need(not opened, "duplicate CPU rank opening")
            layers = range(row["layer_start"], row["layer_stop"])
            units = [(layer, unit, [_weight(layer, op) for op in members])
                     for layer in layers for unit, members in _GROUPS]
            storage = _storage(row, manifest, units)
            opened = True
        elif event == "rank_load":
            _need(opened and not loaded, "unbound CPU rank load")
            _fields(row, storage, "archived CPU rank load")
            loaded = True
        elif event == "admitted":
            admitted[row["request_id"], row["epoch"]] = row["prompt_length"]
        elif event == "stage_start":
            _need(loaded and ticket is None, "unbound CPU stage")
            ticket = row
            operand = SimpleNamespace(owners=row["ids"], lengths=row["lengths"])
            groups = _groups(plan, operand, False)
            consumers = [(tuple(owner for owner, _ in group), sum(q for _, q in group)) for group in groups]
            pending = iter(units)
            shapes = _cpu_shapes(manifest["geometry"], layers, plan, row)
            routes = iter(layers)
            prompts = [admitted[key] for key in zip(ticket["ids"], ticket["epochs"], strict=True)]
            attention = _attention_rows(ticket, manifest["geometry"], layers, spec["page_size"],
                                        bucketed, prompts, provider)
        elif event == "gemm":
            _cpu_projection(row, next(shapes, None), ticket, plan.mode)
        elif event == "attention_route":
            layer = next(routes, None)
            _need(layer is not None, "extra CPU Attention call")
            route_id += 1
            _fields(row, dict(layer_global=layer, route_id=route_id), "CPU Attention sequence")
            validate_route(row["route"], ticket, layer-layers.start, provider, provider, cpu=True)
        elif event == "attention_group" or event == "tap" and row["point"] == "rank_sdpa":
            expected = next(attention, None)
            _need(expected is not None and bucketed == (event == "attention_group"), "unexpected CPU SDPA")
            _fields(row, expected, "archived CPU SDPA")
        elif event == "tap":
            point = row["point"]
            _need(point != "rank_transfer" and not point.startswith(("weight_", "vocab_")), "CPU transfer claim")
            if point == "rank_cpu_unit":
                unit = next(pending, None)
                _need(unit is not None, "unexpected archived CPU matrix consumption")
                layer, operation, weights = unit
                _fields(row, dict(unit=f"layer_{layer:04d}.{operation}", operation=operation, layer=layer,
                                  resident=True, h2d_bytes=0, consumers={name: consumers for name in weights}),
                        "archived CPU matrix consumption")
        elif event == "stage_done":
            _need(next(pending, None) is None and next(shapes, None) is None and next(routes, None) is None,
                  "missing CPU computations")
            _need(next(attention, None) is None, "incomplete CPU Attention coverage")
            ticket = None
        elif event == "attention_completion":
            raise ValueError("CPU Attention cannot have an asynchronous fence")
        yield row
    _need(loaded and ticket is None, "incomplete CPU weight evidence")
