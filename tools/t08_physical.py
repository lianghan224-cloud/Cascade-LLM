"""Replay T08 submissions against raw model headers and per-rank work.

The verifier consumes observed diagnostics only. Queue depth alone is never
evidence of concurrent progress. CPU operator evidence cannot qualify CUDA.
"""
from collections import Counter, defaultdict
from itertools import accumulate
from math import prod, sqrt, isfinite
from pathlib import Path
from types import SimpleNamespace

from layer_streaming.attention.paged.bucketed_sdpa import plan_buckets
from layer_streaming.attention.paged.bucketed_kv import bucketed_workspace
from layer_streaming.attention.paged.reference import _cpu_prefill_padding
from layer_streaming.checkpoint import CheckpointManifest
from layer_streaming.mixed_vocab import head_tile_rows
from layer_streaming.pipeline_rank import plan_pipeline_rank
from layer_streaming.placement import build_rank_transformer_placement
from .t06_gemm_proof import _GROUPS, _fields, _groups, _int, _need, _parse, _projections, _same
from .t08_event_fields import (_FUSION_FIELDS, _GROUP_FIELDS, _LAYOUTS, _REQUEST_FIELDS,
                               _SUFFIX_FIELDS, _VARLEN_FIELDS, _record_fields, projection_fields, validate_route)
from .t08_kv_receipts import POINTS as KV_POINTS, KVReceipts
from .t08_plan import check_policies, enrolled_flags
from .t08_controls import (DECODE_GRAPH_POLICIES, DIAGNOSTIC_FLAGS, FRAGMENT_POLICY, GRAPH_POLICIES,
                           ENDPOINT_POLICIES, HEAD_POLICIES, INPUT_POLICIES, MATH_POLICY, MIXED_POLICIES, MIXED_POLICY, SHARED_POLICY,
                           OWNER_INPUT_POLICIES, RMS_POLICIES, SHARED_POLICIES, STAGE_POLICIES, MMA_POLICIES,
                           PARTITION_POLICIES, CONSUMER_POLICIES, CUT_DOWN_POLICIES, REDUCTION_POLICIES, SINGLE_STAGE_POLICIES,
                           VARLEN_POLICIES, VECTOR_POLICIES,
                           ComputePolicy, policy_receipt)
from .t08_worker import _layout, _limits, _rank_options
from .t08_cli_trace import (_CONTROL, _DRIVER, _HOLD, _OPERATORS, _PACKET, _TICKET, _cli_owners,
                            _cli_trace, _entries, _outputs, _packets, _sequence)


def _only(rows, label):
    _need(len(rows) == 1, f"expected exactly one {label}, found {len(rows)}")
    return rows[0]


def _physical_headers(opened, receipt, *, cpu, version):
    """CLI schema from rank producers. Unversioned controls form a whole prefix."""
    transport = {"event", "session", "rank", "pid", "thread", "time_ns"}
    first = transport | {"logical_device", "local_device", "limits", "layer_start", "layer_stop",
                         "host_weight_bytes", "local_weights", "precision", "fusions", "attention_mode",
                         "requestwise_linear", "timings"}
    loaded = transport | {"weights", "aliases", "live_allocations", "mode", "resident_load", "placement"}
    if version is not None:
        first.update(DIAGNOSTIC_FLAGS)
        first.add("math_policy")
        if "preparation" in opened:
            first.add("preparation")
        loaded.add("math_policy")
    else:
        first.update(enrolled_flags(opened))
    _need(opened.keys() == first and receipt.keys() == loaded, "noncanonical CLI rank declarations")
    timing = {"arena_allocation", "checkpoint_fill"}
    if cpu:
        _need(receipt["live_allocations"] is None, "CPU cannot claim live CUDA allocations")
    else:
        timing.update(("resident_load", "runtime_components_ready", "runtime_ready"))
        _need(receipt["live_allocations"].keys() == {"resident","transfers","workspace","kv","pinned","pageable"}
              and receipt["resident_load"].keys() == {"device", "store_generation", "commands", "payload_bytes",
                    "transformer_commands","transformer_bytes","arena_bytes"}
              # The CLI engine constructs a new store and fills it exactly once.
              and _same(receipt["resident_load"]["store_generation"], 1), "invalid CUDA load fields")
    observed = opened["timings"]
    _need(type(observed) is dict and observed.keys() == timing and
          all(type(v) in (int, float) and v >= 0 and isfinite(v) for v in observed.values()),
          "invalid rank preparation observations")
    for item in receipt["weights"]:
        _need(item.keys() == {"arena_offset","data_offsets","dtype","name","nbytes","shape","shard","source"},
              "unexpected physical tensor fields")


def _result_fields(result, active):
    from .t08_event_fields import validate_result
    validate_result(result, active)


def _load(stage, opened, receipt, headers, limits, options):
    rank, plan = stage.rank, stage.plan
    cpu = stage.device.type == "cpu"
    check_policies(opened, options, legacy=True)
    _math_receipts(stage, opened, receipt)
    _physical_headers(opened, receipt, cpu=cpu, version=stage.math_policy)
    _need(ComputePolicy.parse(options) == ComputePolicy.from_rank(stage),
          "execution policies differ from the admitted rank")
    _fields(opened, dict(logical_device=rank.device, local_device=str(stage.device), limits=limits,
        layer_start=rank.layer_start, layer_stop=rank.layer_stop, host_weight_bytes=rank.host_weight_bytes,
        local_weights=rank.weight_names, precision="torch.bfloat16", fusions=stage.fusions,
        attention_mode=stage.attention_mode, requestwise_linear=stage.options["requestwise_linear"]), "rank_open")
    _fields(receipt, dict(aliases=dict(plan.aliases), mode="cpu_resident" if cpu else "pinned_staging"),
            "local physical weight storage")
    keys = [k for k in rank.weight_names if k not in plan.aliases]
    _need([item["name"] for item in receipt["weights"]] == keys, "missing, duplicate or foreign physical tensor")
    offsets = dict(plan.host_offsets)
    if cpu:
        cursor = 0
        order = dict.fromkeys(t.weight_name for u in plan.units for t in u.tensors)
        order.update(dict.fromkeys(keys))
        for k in order:
            offsets[k] = cursor
            cursor += headers[plan.source_name(k)].nbytes
        _need(cursor == rank.host_weight_bytes, "CPU replica accounting mismatch")
        _fields(receipt, dict(resident_load=None, placement=None), "CPU cannot report CUDA transfers")
    else:
        placement = build_rank_transformer_placement(plan, stage.options["resident_prefix_layers"], pipeline=True,
            resident_layer_ids=stage.options["resident_layer_ids"])
        _fields(receipt, dict(placement=placement.as_dict()), "rank prefix")
        budget = stage.budget
        _fields(receipt["live_allocations"], dict(resident=budget.gpu_resident_bytes,
            transfers=budget.gpu_transfer_slots_bytes, workspace=budget.gpu_workspace_bytes,
            kv=budget.gpu_kv_bytes, pinned=budget.host_pinned_bytes,
            pageable=budget.host_pageable_bytes), "actual rank allocations")
        _fields(receipt["resident_load"], dict(device=str(stage.device),
            commands=len(plan.resident)+len(placement.resident_tensors),
            payload_bytes=rank.resident_weight_bytes+placement.resident_weight_bytes,
            transformer_bytes=placement.resident_weight_bytes, transformer_commands=len(placement.resident_tensors),
            arena_bytes=placement.resident_arena_bytes), "resident allocation")
    for item in receipt["weights"]:
        key = item["name"]
        source = plan.source_name(key)
        header = headers[source]
        _fields(item, dict(source=source, shard=Path(header.file).name, data_offsets=header.data_offsets,
                           dtype="torch.bfloat16", shape=header.shape, arena_offset=offsets[key],
                           nbytes=header.nbytes), "physical tensor " + key)
    # CPU projections borrow the local host arena directly. Native views
    # instead start in a transfer slot or in the persistent device arena.
    if cpu:
        return offsets
    device = {t.weight_name: t.device_offset for unit in plan.units for t in unit.tensors}
    device.update((t.weight_name, t.device_offset) for t in placement.resident_tensors)
    return device


def _operands(stage, job):
    """T06 physical grouping rules, with global layer IDs and the actual selected rows."""
    ids, lengths = job["ids"], job["lengths"]
    mode = stage.options["dense_compute_mode"] or "requestwise"
    if len(job["head_rows"]) == sum(lengths):
        outputs = lengths
    else:
        outputs = [int(i in job["head_rows"]) for i in job["input_end_rows"]]
    t = SimpleNamespace(owners=ids, lengths=lengths, outputs=outputs)
    return _groups(SimpleNamespace(mode=mode), t, False), _groups(SimpleNamespace(mode=mode), t, True)


def _tiles(stage, job):
    plan = stage.plan
    if not job["head_rows"] or stage.rank != stage.topology[-1]:
        return ()
    width = plan.geometry.vocab_size
    tile = (head_tile_rows(plan.geometry.hidden_size, 2, plan.slot_bytes, plan.vocab.chunk_rows,
                           phase=job["phase"]) if plan.vocab.stream_lm_head else width)
    return tuple((start, min(width-start, tile)) for start in range(0, width, tile))


def _gate_tiles(stage, phase, op, m, n, k, row):
    """Reconstruct the row view independently of the submitted BLAS operands."""
    eligible = (stage.gate_row_tiles and phase == "prefill" and m > 128
                and op in ("gate_up", "gate_proj", "up_proj"))
    height = next((i for i in range(128, 15, -1) if m % i == 0), None) if eligible else None
    columns = (next((b for b in range(3, n//16+1, 2) if n % b == 0), None)
               if eligible and not height else None)
    kinds = ("row_bmm", "column_bmm")
    if not (height or columns):
        _need(not any(key in row for key in kinds) and row.get("implementation") not in kinds,
              "unexpected batched projection")
        return False
    _need(stage.device.type == "cuda" and sum(key in row for key in kinds) == 1,
          "missing or ambiguous Gate tile layout")
    if columns:
        width = n // columns
        _fields(row, dict(implementation="column_bmm", column_bmm=dict(
            input_shape=(columns,m,k), weight_shape=(columns,k,width), output_shape=(columns,m,width),
            input_stride=(0,k,1), weight_stride=(width*k,1,k), output_stride=(width,n,1))),
            "Gate column-batched operands")
    else:
        count = m // height
        _fields(row, dict(implementation="row_bmm", row_bmm=dict(
            input_shape=(count,height,k), weight_shape=(count,k,n), output_shape=(count,height,n),
            input_stride=(height*k,k,1), weight_stride=(0,1,k), output_stride=(height*n,n,1))),
            "Gate row-batched operands")
    return True


def _output_tiles(stage, phase, op, m, n, k, row):
    if not (stage.decode_output_bmm and phase == "decode" and m > 1 and op in ("o_proj", "down_proj")):
        _need("output_bmm" not in row and row.get("implementation") != "output_bmm",
              "unexpected Decode output BMM")
        return False
    _need(stage.device.type == "cuda" and "row_bmm" not in row and "column_bmm" not in row,
          "ambiguous Decode output BMM")
    _fields(row, dict(implementation="output_bmm", output_bmm=dict(
        input_shape=(n,m,k), weight_shape=(n,k,1), output_shape=(n,m,1),
        input_stride=(0,k,1), weight_stride=(k,1,1), output_stride=(1,n,1))),
        "Decode output operands")
    return True


def _math_receipts(stage, opened, receipt):
    """A policy identifies the arithmetic generation, never a dispatch."""
    version = stage.math_policy
    prep = stage.preparation
    policy_receipt(opened, active=version is not None, opening=True)
    policy_receipt(receipt, active=version is not None)
    for row in (opened, receipt):
        _need(("math_policy" in row) == (version is not None) and row.get("math_policy") == version,
              "mixed or missing PP math policy")
    _need(("preparation" in opened) == (prep is not None), "unexpected projection preparation")
    if prep is not None:
        _need(version is not None, "unversioned projection preparation")
        _fields(opened, dict(preparation=prep.as_dict()), "projection preparation")
        _fields(stage.options, dict(projection_host_bytes=prep.host_reserve_bytes,
                                    projection_workspace_bytes=prep.workspace_bytes + prep.selection_bytes),
                "planned projection reserve")


def _input_columns(stage, op, m, n, k, row):
    """Reconstruct the cuBLASLt operands without querying the local runtime."""
    from ctypes import c_int, sizeof
    from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION
    kind = {"lm_head":"head_bmm", "o_proj":"output_lt"}.get(op, "input_bmm")
    desc = row.get(kind)
    _need(stage.device.type == "cuda" and stage.options["dense_compute_mode"] == "packed_live_rows"
          and row.get("implementation") == kind and type(desc) is dict
          and not (_LAYOUTS - {kind}).intersection(row),
          f"missing or ambiguous Decode {kind}")
    g = stage.plan.geometry
    widths = (n,)
    if op == "qkv":
        kv = g.num_key_value_heads * g.head_dim
        widths = (g.num_attention_heads*g.head_dim, kv, kv)
    elif op == "gate_up":
        widths = (g.intermediate_size,)*2
    elif op == "o_proj":
        _need((n, k) == (g.hidden_size, g.num_attention_heads*g.head_dim), "O projection geometry")
    steps = (0, 2*k, 2, 2)
    align = desc.get("alignment_bytes")
    # The pinned runtime reads algorithm attributes and alignments as signed C ints.
    limit = 1 << (8 * sizeof(c_int) - 1)
    _need(all(_int(size) and size < limit for size in (m, n, k)), "out-of-range Decode input BMM dimensions")
    _need(isinstance(align, (tuple, list)) and len(align) == len(steps)
          and all(_int(a) and a < limit and (a & (a-1)) == 0 and step % a == 0
                  for a, step in zip(align, steps)),
          "invalid Decode input BMM batch alignment")
    _need(_int(desc.get("weight_offset"), 0) and all(_int(desc.get(key), 0) and desc[key] < limit
          for key in ("algorithm_id", "custom_option")), "invalid Decode input BMM metadata")
    operands = dict(input_shape=(n,m,k), weight_shape=(n,k,1), output_shape=(n,m,1),
            input_stride=(0,k,1), weight_stride=(k,1,1), output_stride=(1,n,1),
            library_version=LIBRARY_VERSION, capability=CAPABILITY, member_widths=widths,
            member_algorithms=[(desc["algorithm_id"],desc["custom_option"])]*len(widths),
            status=0, state=0, workspace_bytes=0, batch_stride_bytes=steps,
            address_modulo=(0,0,0,0))
    _fields(desc, operands, "Decode input operands")
    # The library-dependent fields above vary by plan. Neither projection
    # supplies any other operand or a second implementation in this ABI.
    _need(desc.keys() == operands.keys() | {"alignment_bytes","algorithm_id","custom_option","weight_offset"},
          f"unexpected {kind} descriptor field")
    return desc


def _head_offset(plan, desc):
    # The streamed device slots are reused from byte zero for every tile,
    # regardless of the source vocabulary offset. A resident view is not.
    expected = 0
    if not plan.vocab.stream_lm_head:
        key = plan.vocab.lm_head_name
        source = dict(plan.aliases).get(key, key)
        placement = _only([p for p in plan.resident if p.weight_name == source], "resident Head")
        expected = placement.device_offset
    _need(2 * desc["weight_offset"] == expected, "Decode Head BMM weight placement")


def _down_warp(stage, m, n, k, row):
    """Rebuild the BF16 Down kernel's actual launch grid from the row count and the two model widths."""
    from layer_streaming.down_warp import SOURCE_SHA256

    g = stage.plan.geometry
    desc = row.get("down_warp")
    _need(stage.device.type == "cuda" and stage.options["dense_compute_mode"] == "packed_live_rows"
          and stage.decode_output_bmm and type(desc) is dict
          and not (_LAYOUTS - {"down_warp"}).intersection(row),
          "missing or ambiguous Decode Down kernel")
    lanes, warps, rows = 32, 8, 4
    _need(_int(m, 2) and m <= rows*65535 and all(_int(v) and v < 2**31 for v in (n,k))
          and (n,k) == (g.hidden_size,g.intermediate_size) and _int(desc.get("weight_offset"),0),
          "invalid Down kernel geometry or weight offset")
    operands = dict(input_shape=(1,m,k), input_stride=(m*k,k,1), weight_shape=(n,k), weight_stride=(k,1),
                    output_shape=(1,m,n), output_stride=(m*n,n,1), weight_offset=desc["weight_offset"],
                    grid=((n+warps-1)//warps,(m+rows-1)//rows,1), block=(lanes*warps,1,1),
                    workspace_bytes=0, lanes=lanes, group_width=(k+lanes-1)//lanes, rows_per_warp=rows,
                    source_sha256=SOURCE_SHA256, kernel="decode_down_warp", accumulator="fp32", rounding="rn_bf16")
    _fields(row, dict(implementation="down_warp", down_warp=operands), "Decode Down launch")
    return desc


def _branch_chains(nodes, edges, width):
    """Each independent capture stream contributes one directed kernel chain."""
    _need(type(nodes) is list and all(type(v) is int and v in (0, 2) for v in nodes)
          and type(edges) is list, "unexpected projection graph nodes")
    successor, targets = {}, set()
    for edge in edges:
        _need(type(edge) is list and len(edge) == 2 and all(_int(i, 0) and i < len(nodes) for i in edge),
              "invalid projection graph edge")
        a, b = edge
        _need(a not in successor and b not in targets, "branched or repeated projection dependency")
        successor[a] = b
        targets.add(b)
    roots = set(range(len(nodes))) - targets
    _need(len(roots) == width, "wrong number of independent projection branches")
    seen = set()
    for node in roots:
        kernel = False
        while node is not None:
            _need(node not in seen, "overlapping projection branches")
            seen.add(node)
            kernel |= nodes[node] == 0
            node = successor.get(node)
        _need(kernel, "projection branch has no kernel")
    _need(len(seen) == len(nodes), "cyclic projection dependencies")


def _projection_alignment(elements):
    offset = 2 * elements
    return min(16, offset & -offset) if offset else 16


def _algorithm(algorithm, scratch):
    from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
    _need(type(algorithm) is list and len(algorithm) == 7
          and all(_int(v, 0) and v < 2**31 for v in algorithm)
          # cuBLASLt 12.1.3.1 reserves all other reduction and CTA swizzle values.
          and algorithm[3] in (0, 1, 2, 4) and algorithm[4] in (0, 1)
          and _int(scratch, 0) and scratch <= WORKSPACE_PER_STREAM, "invalid projection algorithm")


def _head_query(info, offset, n, k, start, count, nominal=None, *, recipe=False):
    """One descriptor receipt. A rejected cut has no valid result workspace."""
    _need(type(info) is dict and _int(info["numerical_flags"], 0) and info["numerical_flags"] < 2**64,
          "invalid Head implementation flags")
    rejected = info["check_status"] == 15
    actual = info["workspace_bytes"]
    extra = {}
    if recipe:
        witness = info["recipe_sha256"]
        _need(nominal is None and type(witness) is str and len(witness) == 64
              and all(c in "0123456789abcdef" for c in witness), "invalid Head recipe digest")
        extra["recipe_sha256"] = witness
    if nominal is not None:
        logical = info["logical_workspace_bytes"]
        _algorithm(info["algorithm"], logical)
        _need(_int(nominal, count) and nominal < 2**31 and (nominal != count or logical == actual),
              "invalid full prompt descriptor")
        extra = dict(logical=nominal, logical_workspace_bytes=logical)
    if rejected:
        _need(nominal is not None and nominal != count and actual is None,
              "unsupported status outside a mismatched logical length")
    else:
        _algorithm(info["algorithm"], actual)
    align = [_projection_alignment(i) for i in (offset, start*k, start*n, start*n)]
    _need(_same(info, dict(start=start, count=count, alignment=align, algorithm=info["algorithm"],
                numerical_flags=info["numerical_flags"], workspace_bytes=actual, heuristic_status=0,
                heuristic_count=1, heuristic_state=0, check_status=15 if rejected else 0,
                check_state=None if rejected else 0, **extra)), "invalid Head plan receipt")
    return rejected


def _checked_selection(shapes, checks):
    """Bind every compatible layout up to and including the first rejected one."""
    from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
    _need(type(checks) is list and 0 < len(checks) <= len(shapes), "invalid shared Head check count")
    for index, row in enumerate(checks):
        count = shapes[index]
        if _same(row, dict(count=count, check_status=15, check_state=None, workspace_bytes=None)):
            _need(index+1 == len(checks), "checks after unsupported Head shape")
            return "shape_unsupported"
        _need(type(row) is dict and _int(row.get("workspace_bytes"), 0)
              and row["workspace_bytes"] <= WORKSPACE_PER_STREAM
              and _same(row, dict(count=count, check_status=0, check_state=0,
                                  workspace_bytes=row["workspace_bytes"])), "invalid shared Head check")
        if row["workspace_bytes"]:
            _need(index+1 == len(checks), "checks after shared Head workspace rejection")
            return "shared_workspace"
    _need(len(checks) == len(shapes), "missing shared Head shape")
    return "compatible"


def _mixed_decision(branches, selected, check, *, version=MIXED_POLICY, k=None):
    """Reconstruct preflight from the whole-prompt and packed selection records."""
    from layer_streaming.grouped_projection import _INPUT_BF16, _ACCUMULATOR_F32, _FMA, _HMMA
    base = _INPUT_BF16 | _ACCUMULATOR_F32
    strict = [b for b in branches if b["count"] > 1]
    _need(version in MIXED_POLICIES, "unsupported selection generation")
    def compatible(owner):
        if not _same(owner["alignment"], selected["alignment"]):
            return False
        actual, target = owner["algorithm"], selected["algorithm"]
        if version == MIXED_POLICY:
            return actual == target and owner["recipe_sha256"] == selected["recipe_sha256"]
        if version == SHARED_POLICY:
            return actual == target
        # Only output tile and pipeline depth may change during selection.
        return actual[:1]+actual[2:6] == target[:1]+target[2:6]

    def stage_order():
        from layer_streaming.grouped_projection import common_stage_order, complete_stages
        if version not in STAGE_POLICIES or any(
                not _same(owner["alignment"],selected["alignment"])
                or owner["algorithm"][5] != selected["algorithm"][5] for owner in strict):
            return False
        queries = [*strict, selected]
        if version in SINGLE_STAGE_POLICIES:
            return common_stage_order(k,queries)
        return all(complete_stages(k, owner["algorithm"]) for owner in queries)

    if any(b["algorithm"][2:4] != [1,0] for b in branches):
        reason = "branch_split_k"
    elif selected["algorithm"][2:4] != [1,0]:
        reason = "selected_split_k"
    elif any(b["workspace_bytes"] for b in (*branches, selected)):
        reason = "workspace"
    elif (any(b["numerical_flags"] not in (base | _FMA, base | _HMMA) for b in branches)
          or any(b["numerical_flags"] != base | _HMMA for b in (*strict, selected))):
        reason = "different_math"
    elif not all(compatible(b) for b in strict) and not stage_order():
        reason = "different_recipe"
    elif version in SHARED_POLICIES:
        return _checked_selection([*dict.fromkeys(b["count"] for b in strict), 1], check)
    else:
        _need(type(check) is dict, "missing reduced Head shape check")
        if _same(check, dict(check_status=15, check_state=None, workspace_bytes=None)):
            return "shape_unsupported"
        amount = check["workspace_bytes"]
        from layer_streaming.grouped_projection import WORKSPACE_PER_STREAM
        _need(_int(amount, 0) and amount <= WORKSPACE_PER_STREAM
              and _same(check, dict(check_status=0, check_state=0, workspace_bytes=amount)),
              "invalid reduced Head shape check")
        return "endpoint_workspace" if amount else "compatible"
    _need(_same(check, []) if version in SHARED_POLICIES else check is None, "unplanned endpoint check")
    return reason


def _head_decision(stage, lengths, m, n, k, row, *, fragment=None, paired=()):
    """Rebuild both the full branches and the selected-row descriptor. No live queries."""
    from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION
    from layer_streaming.grouped_projection import _INPUT_BF16, _ACCUMULATOR_F32, _FMA, _HMMA
    descriptor = row.get("head_plan")
    prep, g = stage.preparation, stage.plan.geometry
    launch = row.get("projection_stream")
    _need(type(descriptor) is dict and stage.device.type == "cuda"
          and stage.options["dense_compute_mode"] == "packed_live_rows" and stage.decode_output_bmm
          and prep is not None and prep.logical_head and 1 < len(lengths) <= prep.streams
          and _int(launch, 0) and launch < 2**64 and sum(lengths) == m
          and (n,k) == (g.vocab_size, g.hidden_size) and all(_int(v) and v < 2**31 for v in (m,n,k)),
          "invalid logical Head envelope")
    offset = descriptor["weight_offset"]
    _need(_int(offset, 0) and 2*max(m*k, m*n, offset+n*k) < 2**63, "invalid logical Head extent")
    _head_offset(stage.plan, descriptor)
    selected, branches = descriptor["selected"], descriptor["branches"]
    _need(type(branches) is list and len(branches) == len(lengths), "missing Head queries")

    extra, cut, full = {}, [], []
    shared = bool(paired) and stage.math_policy in SHARED_POLICIES
    if paired:
        from layer_streaming.projection_budget import vector_pitch
        _need(stage.math_policy in MIXED_POLICIES and fragment is None and vector_pitch(n,k)
              and len(paired) == len(lengths) and min(paired) == 1 < max(paired)
              and all(_int(q) for q in paired) and sum(paired) < 2**31
              and tuple(lengths) in (tuple(paired), (1,)*len(paired))
              and len(paired) <= prep.mixed_owners and prep.head_queries > len(paired)
              and prep.head_extra_layouts >= 3, "invalid mixed Head domain")
        if shared:
            _need(len(set(paired)) <= prep.mixed_checks, "shared shape budget exceeded")
            extra["shared_checks"] = descriptor["shared_checks"]
        else:
            extra["endpoint_check"] = descriptor["endpoint_check"]
    if fragment is not None:
        prompts, count = fragment
        _need(stage.math_policy == FRAGMENT_POLICY and prep.fragment_head and len(prompts) == len(lengths)
              and tuple(prompts) != tuple(lengths) and _int(count, 0) and count <= len(lengths)
              and not (max(lengths) == 1 and count == len(lengths)), "invalid partial Head domain")
        cut, full = descriptor["cut"], descriptor["full"]
        for queries, sizes in ((cut, lengths), (full, prompts)):
            _need(type(queries) is list and len(queries) == len(lengths), "missing partial Head query")
            for q, size in zip(queries, sizes, strict=True):
                _head_query(q, offset, n, k, 0, size)
        extra.update(logical_lengths=list(prompts), selected_count=count, cut=cut, full=full)
    else:
        count, prompts = len(lengths), (None,)*len(lengths)
    # Only whole-owner paths with exactly coincident selections
    # has no distinct ordinary GEMM. Validate that fact from live lengths.
    same_selection = (stage.math_policy in ENDPOINT_POLICIES and fragment is None and not paired
                      and all(_int(v) for v in lengths) and len(lengths) == m)
    if same_selection:
        _need(selected is None and prep.head_queries >= len(lengths),
              "unexpected separate projection for identical selections")
    elif count:
        _head_query(selected, offset, n, k, 0, count, recipe=bool(paired))
    else:
        _need(selected is None, "a cut without endpoints cannot query an ordinary projection")
    cursor = scratch = 0
    unsupported = False
    for item, size, logical in zip(branches, paired or lengths, prompts, strict=True):
        rejected = _head_query(item, offset, n, k, cursor, size, logical, recipe=bool(paired))
        unsupported |= rejected
        cursor += size
        if not rejected:
            scratch += (item["workspace_bytes"] + 255) // 256 * 256
    _need(scratch <= prep.workspace_bytes, "unbudgeted logical Head")
    base = _INPUT_BF16 | _ACCUMULATOR_F32
    flags = (selected or branches[0])["numerical_flags"]
    if paired:
        checks = extra["shared_checks" if shared else "endpoint_check"]
        reason = _mixed_decision(branches, selected, checks, version=stage.math_policy, k=k)
    elif unsupported:
        reason = "shape_unsupported"
        scratch = None
    elif any(b["algorithm"][2:4] != [1,0] for b in branches):
        reason = "branch_split_k"
    elif selected is not None and selected["algorithm"][2:4] != [1,0]:
        reason = "selected_split_k"
    elif any(b["algorithm"][2:4] != [1,0] for b in cut):
        reason = "cut_split_k"
    elif any(b["algorithm"][2:4] != [1,0] for b in full):
        reason = "full_split_k"
    elif flags not in (base | _FMA, base | _HMMA):
        reason = "unsupported_math"
    elif any(b["numerical_flags"] != flags for b in (*branches,*cut,*full)):
        reason = "different_math"
    else:
        reason = "compatible"
    eligible = reason == "compatible"
    expected = dict(input_shape=(m,k), input_stride=(k,1), input_offset=0, weight_shape=(n,k),
                    weight_stride=(k,1), weight_offset=offset, output_shape=(m,n), output_stride=(n,1),
                    library_version=LIBRARY_VERSION, capability=CAPABILITY, selected=selected, branches=branches,
                    eligible=eligible, reason=reason, planned_workspace_bytes=scratch, **extra)
    _need(_same(descriptor, expected), "wrong Head decision, layout or reservation")
    if not eligible:
        _need(row.get("implementation") == "linear" and not _LAYOUTS.intersection(row),
              "ineligible Head must execute one ordinary projection")
        return
    graph = _logical_graph(stage, lengths, m, n, k, row, head=True, descriptors=branches,
                           selection=selected if shared else None)
    _fields(graph, dict(launch_stream=launch, weight_offset=offset, workspace_bytes=scratch), "Head launch")
    for item, actual in zip(branches, graph["branches"], strict=True):
        # _logical_graph already bound start/count to the real output.
        # The nominal query may describe a longer complete prompt.
        submitted = selected if shared and item["count"] > 1 else item
        _fields(actual, {v:submitted[v] for v in ("algorithm", "workspace_bytes", "alignment")},
                "Head execution differs from planned branch")


def _reduction_chain(graph, branch, size, n, seen, edges):
    """Check each two-pass cut against a disjoint physical lane."""
    from layer_streaming.projection_budget import valid_projection_grid
    record = branch["reduction_chain"]
    ends, grids = record["nodes"], record["grids"]
    _need(type(ends) is list and len(ends)==2
          and all(_int(i,0) and i < len(graph["nodes"]) and graph["nodes"][i]==0 for i in ends)
          and len(set(ends))==2 and not seen.intersection(ends)
          and type(grids) is list and len(grids)==2
          and all(valid_projection_grid(g) for g in grids), "invalid reduction witness")
    source,target = ends
    _need((source,target) in edges,
          "disconnected or shared reduction chain")
    seen.update(ends)
    split,mode = branch["algorithm"][2:4]
    units = grids[0][2]
    _need(mode in (2,4) and 1 < units <= split and grids[1][2]==1
          and units*size*n*(4 if mode==2 else 2) == branch["workspace_bytes"]
          and _same(record,dict(nodes=ends,grids=grids)), "wrong reduction planes")
    return record


def _logical_graph(stage, lengths, m, n, k, row, *, head=False, descriptors=None, logical=(),
                   selection=None, input_op=None, down=()):
    """Check one packed projection against its row partition and scratch."""
    from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION

    prep, g = stage.preparation, stage.plan.geometry
    width = len(lengths)
    direct = width == 1
    kind = "logical_lt" if direct else "logical_graph"
    graph = row.get(kind)
    _need(stage.device.type == "cuda" and stage.options["dense_compute_mode"] == "packed_live_rows"
          and stage.math_policy in GRAPH_POLICIES
          and prep is not None and 0 < width <= prep.streams and sum(lengths) == m
          and type(graph) is dict and row.get("implementation") == kind
          and not (_LAYOUTS - {kind}).intersection(row), "ineligible logical projection")
    if input_op is not None:
        from layer_streaming.input_bmm import groups
        from layer_streaming.plan import ALIGNMENT_BYTES
        _need(not direct and not logical and not head and descriptors is None and selection is None
              and stage.math_policy in OWNER_INPUT_POLICIES and not stage.fusions
              and stage.decode_input_bmm and width <= prep.input_owners and k == g.hidden_size
              and groups(g, ()).get(input_op) == (n,)
              and _int(graph.get("weight_offset"), 0) and not (2*graph["weight_offset"]) % ALIGNMENT_BYTES
              and not {"projection_stream", "head_plan", "vector_plan"}.intersection(row),
              "ineligible complete input projection")
    elif logical:
        _need(stage.math_policy in INPUT_POLICIES and not head and descriptors is None
              and stage.decode_input_bmm and not stage.fusions and prep.logical_qkv
              and len(logical) == width and k == g.hidden_size
              and all(_int(v) and a <= v < 2**31 for a, v in zip(lengths, logical, strict=True))
              and any(a < v for a, v in zip(lengths, logical, strict=True))
              and not {"projection_stream", "head_plan", "vector_plan"}.intersection(row),
              "ineligible logical QKV")
    else:
        _need(not direct and stage.decode_output_bmm and stage.decode_down_warp
              and (n, k) == ((g.vocab_size, g.hidden_size) if head else (g.hidden_size, g.intermediate_size)),
              "wrong packed projection scope")
    _need(all(_int(v) and v < 2**31 for v in (m, n, k)) and _int(graph.get("weight_offset"), 0)
          and 2 * max(m*k, m*n, graph["weight_offset"] + n*k) < 2**63, "logical projection geometry")
    # Rank inputs are freshly materialized, unlike the optional strided views
    # accepted by the standalone projection API.
    branches = graph["branches"]
    _need(type(branches) is list and len(branches) == width, "incomplete logical partition")
    launch = graph["launch_stream"]
    _need(_int(launch, 0) and launch < 2**64, "invalid projection launch stream")
    streams = {launch}
    if not direct:
        _branch_chains(graph["nodes"], graph["edges"], width)
        capture = graph["capture_stream"]
        _need(_int(capture) and capture < 2**64 and capture != launch, "invalid projection graph streams")
        streams.add(capture)
    cursor = workspace = 0
    measured, chains = set(), set()
    if down and stage.math_policy in REDUCTION_POLICIES:
        starts, ends = zip(*graph["edges"]) if graph["edges"] else ((),())
        starts, ends = set(starts), set(ends)
        chains = {(x,y) for x,y in graph["edges"] if x not in ends and y not in starts}

    for index,(branch, size) in enumerate(zip(branches, lengths, strict=True)):
        extra = {}
        if down:
            owner = descriptors[index]
            _need(_same(branch["algorithm"], owner["algorithm"])
                  and _same(branch["workspace_bytes"], owner["workspace_bytes"])
                  and _same(branch["alignment"], owner["alignment"]),
                  "partial Down graph differs from actual descriptors")
            extra = dict(recipe_sha256=owner["recipe_sha256"])
            if (stage.math_policy in REDUCTION_POLICIES and size != down[index]
                    and owner["algorithm"][3] in (2,4)):
                extra["reduction_chain"] = _reduction_chain(graph,branch,size,n,measured,chains)
        if selection is not None:
            owner = descriptors[index]
            proper = owner["count"] > 1
            extra = dict(recipe_source="selected" if proper else "owner",
                         recipe_sha256=(selection if proper else owner)["recipe_sha256"])
        if descriptors is not None and "logical" in descriptors[index]:
            extra = {k:descriptors[index][k] for k in ("logical", "logical_workspace_bytes")}
        if logical:
            cost = branch["logical_workspace_bytes"]
            _algorithm(branch["algorithm"], cost)
            _need(logical[index] != size or cost == branch["workspace_bytes"], "logical heuristic workspace")
            extra = dict(logical=logical[index], logical_workspace_bytes=cost, heuristic_status=0,
                         heuristic_count=1, heuristic_state=0, check_status=0, check_state=0)
        algorithm, stream, scratch = branch["algorithm"], branch["stream"], branch["workspace_bytes"]
        _algorithm(algorithm, scratch)
        _need(_int(size) and _int(stream, 0) and stream < 2**64
              and (stream == launch if direct else stream and stream not in streams), "invalid projection branch")
        align = [_projection_alignment(i) for i in (graph["weight_offset"], cursor*k, cursor*n, cursor*n)]
        _need(_same(branch, dict(start=cursor, count=size, stream=stream, algorithm=algorithm,
                                 workspace_bytes=scratch, alignment=align, **extra)), "wrong logical row span or alignment")
        cursor += size
        workspace += (scratch + 255) // 256 * 256
        streams.add(stream)
    _need(workspace <= prep.workspace_bytes, "logical projection exceeded its scratch reservation")
    expected = dict(input_shape=(1,m,k), input_stride=(m*k,k,1),
                    input_offset=0, weight_shape=(n,k), weight_stride=(k,1),
                    output_shape=(1,m,n), output_stride=(m*n,n,1),
                    weight_offset=graph["weight_offset"], launches=1, workspace_bytes=workspace,
                    library_version=LIBRARY_VERSION, capability=CAPABILITY, launch_stream=launch,
                    branches=branches)
    if direct:
        expected.update(matmul_status=0)
    else:
        expected.update(capture_stream=capture, nodes=graph["nodes"], edges=graph["edges"],
                        roots=width, kernels=graph["nodes"].count(0))
    if head:
        expected.update(input_shape=(m,k), input_stride=(k,1), output_shape=(m,n), output_stride=(n,1))
    _need(_same(graph, expected), "unexpected logical graph layout or accounting")
    return graph


def _down_layout(version, lengths, n, k):
    from layer_streaming.projection_budget import down_origins, vector_pitch
    if version in REDUCTION_POLICIES:
        return down_origins(n,k,lengths)
    return vector_pitch(n,k)


def _down_query(receipt, offset, n, k, start, count, *, extended, recipe=False):
    info = receipt
    if extended:
        info = dict(receipt)
        shape = info.pop("shape_ids")
        caps = info.pop("reduction_caps")
        _need(type(shape) is list and len(shape)==2 and all(_int(x,0) and x < 2**16 for x in shape)
              and type(caps) is list and len(caps)==2 and all(_int(x,0) for x in caps)
              and caps[0] < 2**31 and caps[1] < 8, "invalid Down capability fields")
    _head_query(info, offset, n, k, start, count, recipe=recipe)
    if extended:
        split,mode = info["algorithm"][2:4]
        _need((split == 1 and mode == 0) or
              (split > 1 and mode and caps[0] and caps[1] & mode and info["workspace_bytes"] > 0),
              "inconsistent Down reduction capabilities")


def _down_decision(stage, job, row, lengths, m, n, k):
    """Bind the auxiliary descriptor to its actual owner. Only q may be launched."""
    from layer_streaming.grouped_projection import cut_reason
    from layer_streaming.plan import ALIGNMENT_BYTES
    from layer_streaming.projection_budget import DOWN_CAP_BYTES

    g, prep = stage.plan.geometry, stage.preparation
    prompts = tuple(job["prompts"])
    extended = stage.math_policy in REDUCTION_POLICIES
    _need(stage.math_policy in CUT_DOWN_POLICIES and stage.device.type == "cuda"
          and stage.options["dense_compute_mode"] == "packed_live_rows"
          and stage.decode_down_warp and stage.decode_output_bmm
          and not {"projection_stream","vector_plan","head_plan"}.intersection(row)
          and job["phase"] == "prefill" and not _full_prompts(job) and prep is not None
          and len(prompts) == len(lengths) == len(job["starts"]) and 1 < len(lengths) <= prep.streams
          and len(job["ids"]) == len(prompts) and len(set(job["ids"])) == len(prompts)
          and lengths == tuple(job["lengths"]) and lengths != prompts and m == sum(lengths)
          and _int(m) and m < 2**31 and (n,k) == (g.hidden_size,g.intermediate_size)
          and _down_layout(stage.math_policy,lengths,n,k)
          and all(_int(z) and z < 2**31 for z in (k,n))
          and all(_int(q) and _int(p,q) and p < 2**31 and _int(s,0) and s + q <= p
                  for q,p,s in zip(lengths,prompts,job["starts"],strict=True)),
          "invalid partial Down scope")
    plan = row["down_plan"]
    live, nominal = plan["actual"], plan["prompt_queries"]
    offset = plan["weight_offset"]
    _need(type(live) is list and type(nominal) is list and len(live) == len(lengths)
          and len(nominal) == sum(q != p for q,p in zip(lengths,prompts,strict=True))
          and 0 < len(nominal) < len(lengths)
          and len(live) + len(nominal) <= prep.down_queries
          and _same(prep.down_cap_bytes, DOWN_CAP_BYTES*prep.down_queries if extended else 0)
          and _int(offset,0) and not (2*offset) % ALIGNMENT_BYTES
          and 2 * max(m*k,m*n,offset+n*k) < 2**63, "invalid partial Down budget or placement")
    cursor = workspace = 0
    pending = iter(nominal)
    for actual,q,p in zip(live,lengths,prompts,strict=True):
        _down_query(actual, offset, n, k, cursor, q, extended=extended, recipe=True)
        if q != p:
            _down_query(next(pending), offset, n, k, cursor, p, extended=extended)
        cursor += q
        workspace += (actual["workspace_bytes"] + 255)//256*256
    reason = cut_reason(lengths,prompts,k,live,nominal,output_width=n if extended else None)
    valid = reason == "compatible"
    _need(workspace <= prep.workspace_bytes and _same(plan, dict(actual=live, prompt_queries=nominal,
          planned_workspace_bytes=workspace, reason=reason, eligible=valid, weight_offset=offset)),
          "unbound partial Down plan")
    if not valid:
        _need(row.get("implementation") == "linear" and not _LAYOUTS.intersection(row),
              "ineligible parallel Down dispatch")
        return dict(weight_offset=offset)
    graph = _logical_graph(stage,lengths,m,n,k,row,descriptors=live,down=prompts)
    _need(graph["weight_offset"] == offset and graph["workspace_bytes"] == workspace,
          "partial Down plan and actual launch disagree")
    return graph


def _observation(seen, *, static):
    from layer_streaming.projection_budget import valid_projection_grid
    from layer_streaming.vector_layout import uses_static
    # SM89 CU_DEVICE_ATTRIBUTE_MAX_* for a single CTA. Attribute 97 is
    # the opt-in shared-memory limit, not the smaller default (attribute 8).
    # This is a necessary bound, not authentication of a particular function.
    shared_limit = 99 * 1024
    nodes, edges = seen["nodes"], seen["edges"]
    _need(_int(nodes) and _int(edges, 0) and edges < nodes, "unexpected vector capture topology")
    observed = dict(nodes=nodes,edges=edges,status=0,kind=None,grid=None,block=None,shared=None)
    if nodes == 1:
        kind = seen["kind"]
        _need(_int(kind,0) and kind in (0,2), "unexpected vector node")
        observed["kind"] = kind
        if kind == 0:
            grid, block, shared = seen["grid"], seen["block"], seen["shared"]
            _need(valid_projection_grid(grid) and type(block) is list and len(block) == 3
                  and all(_int(v) for v in block) and prod(block) <= 1024 and block[2] <= 64
                  and _int(shared,0) and shared <= shared_limit, "invalid cooperative observation shape")
            observed.update(grid=grid,block=block,shared=shared)
    if static and uses_static(observed):
        amount = seen.get("static_shared")
        _need(_int(amount,0) and amount+observed["shared"] <= shared_limit, "invalid static shared storage")
        observed["static_shared"] = amount
    return observed


def _staged_projection(stage, job, row, out, rms):
    """Verify a bounded list of unlaunched inquiries, up to and including the first veto."""
    from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION
    from layer_streaming.projection_budget import stage_pitch
    from layer_streaming.vector_layout import StageScope, stage_reason
    prep, g = stage.preparation, stage.plan.geometry
    info = row["detail"]["stage_plan"]
    off, lane, k, n = info["weight_offset"], info["query_stream"], g.hidden_size, g.vocab_size
    _need(prep.stage_lookups and prep.streams >= len(job["lengths"]) and stage_pitch(n,k)
          and _int(off, 0) and 2*off % 256 == 0 and 2*(off+n*k) < 2**63
          and not stage.decode_head_bmm and rms is not None, "invalid cooperative Prefill preparation")
    _head_offset(stage.plan, info)
    scope = StageScope(tuple(job["lengths"]), tuple(job["prompts"]), len(job["valid_rows"]),
                       prep.stage_lookups)
    if stage.math_policy in PARTITION_POLICIES:
        starts = tuple(job["starts"]) if stage.math_policy in CONSUMER_POLICIES else None
        scope = scope.for_output(out, rms, starts=starts)
        if scope.interior is not None:
            _need(prep.selection_bytes >= 8*scope.endpoints and len(job["head_rows"]) == out
                  and all(type(p) is int and i == p for i,p in enumerate(job["head_rows"])),
                  "partitioned Head requires all live rows and a bounded delivery index")
    counts = scope.shapes(out)
    reason = "capacity" if not counts else None if rms.eligible or scope.interior is not None else "rms_order"
    checked = []
    if reason is None:
        _need(_int(lane) and lane < 2**64 and lane != row["detail"]["rms_launch"]["stream"],
              "invalid cooperative Prefill observation lane")
        for i, m in enumerate(counts):
            checks = info["queries"]
            _need(type(checks) is list and i < len(checks), "missing cooperative Prefill observation")
            selected = checks[i]["selected"]
            _head_query(selected, off, n, k, 0, m)
            reason = stage_reason(k, selected)
            observed = None
            if reason is None:
                observed = _observation(checks[i]["observed"], static=True)
                if observed["nodes"] != 1 or observed["edges"] or observed["kind"] != 0:
                    reason = "topology"
                elif not observed["shared"]:
                    reason = "shared"
            checked.append(dict(selected=selected, observed=observed))
            if reason is not None:
                break
    expected = dict(library_version=LIBRARY_VERSION, capability=CAPABILITY, rows=out,
                    k=k, n=n, weight_offset=off, weight_stride=(k,1), query_stream=lane if checked else None,
                    instantiated=False, submitted=False, queries=checked, reason=reason or "compatible",
                    eligible=reason is None, **scope.partition_fields(rms.eligible))
    _need(_same(info,expected), "invalid staged Prefill receipt")
    return expected


def _vector_projection(stage, row, m, n, k, lengths):
    """Bind an unlaunched descriptor capture and the one live cooperative launch."""
    from layer_streaming.input_bmm import CAPABILITY, LIBRARY_VERSION
    from layer_streaming.grouped_projection import _INPUT_BF16, _ACCUMULATOR_F32, _FMA

    prep = stage.preparation
    g = stage.plan.geometry
    _need(stage.device.type == "cuda" and stage.options["dense_compute_mode"] == "packed_live_rows"
          and stage.decode_output_bmm and not stage.decode_head_bmm and "final_head" in stage.fusions
          and prep is not None and prep.vector_head and _int(m) and m <= min(prep.streams, prep.max_decode)
          and tuple(lengths) == (1,)*m and (n,k) == (g.vocab_size,g.hidden_size)
          and row.get("implementation") == "cooperative" and not _LAYOUTS.intersection(row),
          "ineligible vector Head")
    info = row["vector_plan"]
    off, query, call, seen = info["weight_offset"], info["selected"], info["launch"], info["observed"]
    _need(_int(off, 0) and 2*(off+n*k)<2**63, "vector Head weight extent")
    _head_offset(stage.plan, info)
    _head_query(query, off, n, k, 0, 1)
    lane, stream = info["query_stream"], call["stream"]
    sm, occupancy = call["processors"], call["occupancy"]
    _need(_int(lane) and _int(stream, 0) and max(lane,stream) < 2**64 and lane != stream
          and _int(sm) and _int(occupancy) and max(sm,occupancy)<2**31,
          "invalid vector stream or occupancy")
    from layer_streaming.fused_head_kernel import _grid
    blocks = _grid(m, n, sm, occupancy)
    launch = dict(stream=stream, processors=sm, occupancy=occupancy, blocks=blocks, status=0)
    lanes, observed = 0, None
    extra = {}
    if query["algorithm"][2:4] != [1,0]:
        reason = "split_k"
    elif query["workspace_bytes"]:
        reason = "workspace"
    elif query["numerical_flags"] != (_INPUT_BF16 | _ACCUMULATOR_F32 | _FMA):
        reason = "math"
    else:
        from layer_streaming.vector_layout import _geometry, layout, sensitive, traversal
        observed = _observation(seen, static=stage.math_policy in VECTOR_POLICIES)
        if stage.math_policy not in VECTOR_POLICIES:
            lanes = _geometry(observed,n,32)
            reason = "warp_local" if lanes else "other_layout"
        else:
            reason, lanes = layout(observed,n,k,32,query["alignment"])
            if reason == "check_alignment":
                probe = info["alignment_query"]
                minimum = probe["minimum_alignment"]
                _need(prep.vector_lookups == 2 and type(minimum) is list and len(minimum) == 4
                      and all(_int(a) and a <= 2 and not a & (a-1) for a in minimum)
                      and _same(probe["preference_alignment"],[2]*4), "scalar alignment exceeded")
                clean = {key:value for key,value in probe.items()
                         if key not in ("preference_alignment","minimum_alignment")}
                _head_query(clean,off,n,k,0,1)
                extra["alignment_query"] = probe
                if sensitive(query, probe):
                    reason = "alignment_sensitive"
                else:
                    reason, lanes = "no_alignment_evidence", 0
            extra.update(traversal(reason,lanes,observed))
    expected = dict(library_version=LIBRARY_VERSION, capability=CAPABILITY, warp=32, lanes=lanes,
                    reason=reason, selected=query, observed=observed, query_stream=lane, instantiated=False,
                    submitted=False, weight_offset=off, weight_stride=(k,1), rows=m, k=k, n=n, launch=launch, **extra)
    _need(_same(info, expected), "wrong single-vector observation or launch")


def _projection_impl(stage, phase, op, m, n, k, row, *, cooperative=False, lengths=(), full_prompts=False,
                     fragment=None, paired=()):
    """Bind both GEMM and fused projection receipts to the planned operator."""
    _need("down_plan" not in row, "misplaced Down plan")
    if (op == "lm_head" and cooperative and phase == "decode" and stage.decode_down_warp
            and getattr(stage, "math_policy", None) in DECODE_GRAPH_POLICIES and n == stage.plan.geometry.vocab_size):
        _need("projection_stream" not in row and "head_plan" not in row, "conflicting cooperative projection")
        return _vector_projection(stage, row, m, n, k, lengths)
    _need("vector_plan" not in row, "misplaced single-vector observation")
    if (op == "lm_head" and phase == "prefill" and len(lengths) > 1 and
            ((full_prompts and stage.math_policy in HEAD_POLICIES and (
                all(_int(v, 2) for v in lengths) or
                stage.math_policy in ENDPOINT_POLICIES and len(lengths) == m and all(_int(v) for v in lengths)
                 or paired and stage.math_policy in MIXED_POLICIES))
             or (fragment is not None and not full_prompts and stage.math_policy == FRAGMENT_POLICY))
            and stage.decode_down_warp and stage.decode_head_bmm and not cooperative
            and "final_head" not in stage.fusions and n == stage.plan.geometry.vocab_size):
        return _head_decision(stage, lengths, m, n, k, row, fragment=fragment, paired=paired)
    _need("projection_stream" not in row and "head_plan" not in row, "unexpected projection stream or plan")
    if op == "down_proj" and stage.decode_down_warp:
        version = getattr(stage, "math_policy", None)
        if phase == "prefill" and full_prompts and len(lengths) > 1 and version in GRAPH_POLICIES:
            return _logical_graph(stage, lengths, m, n, k, row)
        if phase == "decode" and m > 1 and version in DECODE_GRAPH_POLICIES:
            _need(tuple(lengths) == (1,) * m and m <= stage.preparation.max_decode and not full_prompts,
                  "invalid single-row Decode projection")
            return _logical_graph(stage, lengths, m, n, k, row)
    _need(not {"logical_graph", "logical_lt"}.intersection(row)
          and row.get("implementation") not in ("logical_graph", "logical_lt"), "unexpected logical projection")
    if op == "down_proj" and phase == "decode" and m > 1 and stage.decode_down_warp:
        return _down_warp(stage, m, n, k, row)
    _need("down_warp" not in row and row.get("implementation") != "down_warp",
          "unexpected Decode Down kernel")
    if op == "o_proj" and phase == "decode" and m > 1 and stage.decode_o_lt:
        _need(stage.decode_output_bmm, "O projection outside the Decode output BMM domain")
        return _input_columns(stage, op, m, n, k, row)
    _need("output_lt" not in row and row.get("implementation") != "output_lt",
          "unexpected Decode O projection")
    if op == "lm_head" and stage.decode_head_bmm and phase == "decode" and m > 1:
        _need(not cooperative and "final_head" not in stage.fusions, "conflicting Head implementations")
        desc = _input_columns(stage, op, m, n, k, row)
        _head_offset(stage.plan, desc)
        return desc
    _need("head_bmm" not in row and row.get("implementation") != "head_bmm",
          "unexpected Decode Head BMM")
    if (stage.decode_input_bmm and phase == "decode" and m > 1
            and op in ("q_proj", "k_proj", "v_proj", "qkv", "gate_proj", "up_proj", "gate_up")):
        return _input_columns(stage, op, m, n, k, row)
    _need("input_bmm" not in row and row.get("implementation") != "input_bmm",
          "unexpected Decode input BMM")
    if _output_tiles(stage, phase, op, m, n, k, row):
        return
    if _gate_tiles(stage, phase, op, m, n, k, row):
        return
    _need(row.get("implementation") == ("cooperative" if cooperative else None),
          "unexpected projection implementation")


def _full_prompts(job):
    """Derive complete owners from admissions, independent of output row selection."""
    return (job["phase"] == "prefill" and len(job["ids"]) > 1
            and not any(job["starts"]) and tuple(job["lengths"]) == tuple(job["prompts"]))


def _gemm_record(row, operands):
    """A bare producer has the same contract as a complete trace entry."""
    _fields(row, operands, "GEMM")
    projection_fields(row)


def _gemms(stage, job, rows, groups, heads, tiles):
    g = stage.plan.geometry
    mode = stage.options["dense_compute_mode"] or "requestwise"
    projections = _projections(g.hidden_size, g.intermediate_size,
        (g.num_attention_heads, g.num_key_value_heads, g.head_dim), stage.fusions)
    physical = [(layer, op, n, k, group, None, None) for layer in stage.rank.kv_layer_ids
                for op, n, k in projections for group in groups]
    storage = "streamed" if stage.plan.vocab.stream_lm_head else "resident"
    physical.extend((None, "lm_head", n, g.hidden_size, group, storage, start)
                    for start,n in tiles for group in heads)
    _need(len(rows) == len(physical), "missing, duplicate or split physical projection")
    from layer_streaming.projection_budget import vector_pitch
    input_receipts, head_receipts = {}, {}
    for row,(layer, op, n, k, group, store, start) in zip(rows, physical, strict=True):
        owners, lengths = zip(*group)
        m = sum(lengths)
        dims = (1, m) if layer is not None else (m,)
        _gemm_record(row, dict(phase=job["phase"], layer=layer, operation=op, mode=mode,
            logical_width=len(job["ids"]), owner_ids=owners, rows_per_owner=lengths,
            b=1 if layer is not None else None, t=m if layer is not None else None,
            m=m, n=n, k=k, input_shape=(*dims, k), weight_shape=(n, k), output_shape=(*dims, n),
            dtype="torch.bfloat16", device=str(stage.device), storage=store, vocab_start=start))
        cooperative = ("final_head" in stage.fusions and stage.device.type == "cuda" and start == 0)
        complete = op in ("down_proj", "lm_head") and _full_prompts(job)
        fragment, paired = None, ()
        if op == "lm_head" and job["phase"] == "prefill":
            entire_projection = (tuple(owners) == tuple(job["ids"]) and tuple(lengths) == tuple(job["lengths"])
                                 and len(job["head_rows"]) == m and len(tiles) == 1)
            if (complete and stage.math_policy in MIXED_POLICIES and tuple(owners) == tuple(job["ids"])
                    and len(tiles) == 1 and min(job["lengths"]) == 1 < max(job["lengths"])
                    and vector_pitch(n,k)):
                paired = tuple(job["lengths"])
                _need(entire_projection or (tuple(job["head_rows"]) == tuple(job["valid_rows"])
                      and tuple(lengths) == (1,)*len(owners)), "invalid mixed endpoint selection")
            complete = complete and (entire_projection or bool(paired))
            if (not complete and entire_projection and len(owners) > 1
                    and tuple(job["head_rows"]) != tuple(job["valid_rows"])):
                fragment = (tuple(job["prompts"]), len(job["valid_rows"]))
        if (op == "down_proj" and job["phase"] == "prefill" and not complete and len(owners) > 1
                and getattr(stage,"math_policy",None) in CUT_DOWN_POLICIES and stage.decode_down_warp
                and _down_layout(stage.math_policy,lengths,n,k)
                and any(q == p for q,p in zip(lengths,job["prompts"],strict=True))):
            _need(tuple(job["ids"]) == owners, "partial Down requires all live rows")
            desc = _down_decision(stage,job,row,lengths,m,n,k)
        elif (job["phase"] == "prefill" and op in ("q_proj", "k_proj", "v_proj")
                and stage.math_policy in INPUT_POLICIES and stage.decode_input_bmm and not stage.fusions
                and tuple(job["lengths"]) != tuple(job["prompts"])):
            _need(tuple(job["ids"]) == owners and tuple(job["lengths"]) == lengths,
                  "partial QKV requires the complete packed input")
            desc = _logical_graph(stage, lengths, m, n, k, row, logical=tuple(job["prompts"]))
        elif (job["phase"] == "prefill" and getattr(stage,"math_policy",None) in OWNER_INPUT_POLICIES
              and stage.decode_input_bmm and not stage.fusions
              and op in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj") and _full_prompts(job)):
            _need(tuple(job["ids"]) == owners and tuple(job["lengths"]) == lengths,
                  "complete input requires all live rows")
            if _gate_tiles(stage, job["phase"], op, m, n, k, row):
                desc = None
            else:
                desc = _logical_graph(stage, lengths, m, n, k, row, input_op=op)
        else:
            desc = _projection_impl(stage, job["phase"], op, m, n, k, row, cooperative=cooperative,
                                    lengths=lengths, full_prompts=complete, fragment=fragment, paired=paired)
        if desc is not None and layer is None:
            _need(start not in head_receipts and all(q == 1 for q in lengths),
                  "duplicate Head tile or non-Decode rows")
            head_receipts[start] = desc
        elif desc is not None:
            input_receipts[layer, op] = desc
    return input_receipts, head_receipts


def _bind_input_algorithms(by_width, receipts, *, output_by_width=None):
    """One live cuBLASLt planner caches one selection per logical output width."""
    for key, desc in receipts.items():
        choices = output_by_width if output_by_width is not None and key[1] == "o_proj" else by_width
        choice = desc["algorithm_id"], desc["custom_option"], tuple(desc["alignment_bytes"])
        for width in desc["member_widths"]:
            _need(choices.setdefault(width, choice) == choice, "changed rank-local BMM algorithm")


def _check_offsets(offsets, layer, members, elements, label):
    from layer_streaming.dense_weight_layout import PROJECTIONS, canonical
    targets = {op: target for target, _, op in PROJECTIONS}
    for member, offset in zip(members, elements, strict=True):
        key = canonical(layer, targets[member])
        _need(_int(offset, 0) and 2 * offset == offsets[key], label)


def _input_offsets(units, resident_offsets, receipts):
    """The streamed slot and resident arena are separate byte allocations."""
    slots = {t.weight_name: t.device_offset for unit in units for t in unit.tensors}
    slots.update(resident_offsets)
    fused = {"qkv": ("q_proj", "k_proj", "v_proj"), "gate_up": ("gate_proj", "up_proj")}
    for (layer, op), desc in receipts.items():
        offset = desc["weight_offset"]
        if op == "down_proj" or "branches" in desc:
            _check_offsets(slots, layer, (op,), (offset,), "logical weight placement")
            continue
        widths = desc["member_widths"]
        elements = [offset + sum(widths[:i]) * desc["input_shape"][-1] for i in range(len(widths))]
        _check_offsets(slots, layer, fused.get(op, (op,)), elements, "Decode input BMM weight placement")


_WEIGHT_POINTS = ("weight_h2d_begin", "weight_h2d_end", "weight_wait", "weight_retire")
_WEIGHT_UNIT = {op: unit for unit, members in _GROUPS for op in members}


class _Transfers:
    """One rank runtime retains its streams, ready/free events and slot leases between tickets."""
    def __init__(self):
        self.reuse, self.events = {}, {}
        self.streams = None
        self.coordinator = None

    def check(self, order, taps, streamed):
        # PipelineTrace timestamps and appends under one lock. Equal timestamps
        # therefore still have a strict local order, including async copies.
        index = {id(row): i for i, row in enumerate(order)}
        projections = defaultdict(list)
        for i, row in enumerate(order):
            if row["event"] == "gemm":
                op = row["operation"]
                projections[row["layer"], _WEIGHT_UNIT.get(op, op)].append(i)
            elif row["event"] == "fusion" and row["name"] in ("qkv", "gate_up"):
                projections[row["layer"], row["name"]].append(i)
        ledger = index[id(taps["rank_transfer"][0])]
        prior = {}
        for unit, begin, copied, waited, done in zip(streamed, *(taps[p] for p in _WEIGHT_POINTS), strict=True):
            consumers = projections[unit.layer_id, unit.operation]
            slot = begin["slot"]
            _need(consumers and prior.get(slot,-1) < index[id(begin)] < index[id(copied)]
                  < index[id(waited)] < consumers[0] <= consumers[-1] < index[id(done)] < ledger,
                  "weight copy, consumption or retirement out of order")
            streams = (begin["stream"], waited["stream"])
            self._streams(*streams)
            _need(begin["thread"] == copied["thread"], "changed transfer copy worker")
            _fields(begin, dict(event_id=None, reuse_event_id=self.reuse.get(slot)), "weight slot reuse")
            _fields(copied, dict(stream=streams[0], reuse_event_id=None), "weight copy")
            _fields(waited, dict(event_id=copied["event_id"], reuse_event_id=None), "weight wait")
            _fields(done, dict(stream=streams[1], reuse_event_id=None), "weight retirement")
            for kind, event in (("ready", copied["event_id"]), ("free", done["event_id"])):
                key = (unit.unit_id, kind)
                _need(_int(event) and self.events.setdefault(key,event) == event,
                      "changed unit transfer event")
            self.reuse[slot], prior[slot] = done["event_id"], index[id(done)]
        _need(len(set(self.events.values())) == len(self.events), "aliased transfer events")

    def vocabulary(self, order, sequence):
        """MixedVocab uses the rank's transfer streams and one event per physical chunk."""
        position = {id(row): i for i,row in enumerate(order)}
        markers, consumers = {}, defaultdict(list)
        first = len(order)
        for i,row in enumerate(order):
            event = row["event"]
            if event in ("inputs", "candidate_ready") or row.get("point") == "rank_transfer":
                markers[row.get("point", event)] = i
            elif event == "gemm" and row["operation"] == "lm_head":
                consumers[row["vocab_start"]].append(i)
            elif event == "fusion" and row["name"] == "final_head":
                consumers[row["detail"]["vocab_start"]].append(i)
            elif event in ("gemm","fusion") or row.get("point") in _WEIGHT_POINTS:
                first = min(first,i)
        previous = -1
        tile = start = copy = compute = None
        projected = []
        for row in sequence:
            point = row["point"]
            i = position[id(row)]
            _need(previous < i, "reordered vocabulary events")
            previous = i
            stream = row["stream"]
            if point == "vocab_embedding_ready":
                _need(markers["inputs"] < i, "embedding before input")
                copy = stream
            elif point == "vocab_embedding_wait":
                _need(i < first, "embedding wait after transformer start")
                self._streams(copy,stream)
            elif point == "vocab_head_input":
                _need(markers["rank_transfer"] < i, "head input before transformer completion")
            elif point == "vocab_head_wait":
                compute = stream
            elif point == "vocab_copy":
                self._streams(stream,compute)
                start = row["start"]
                if tile != row["tile"]:
                    tile = row["tile"]
                    projected = consumers[start]
            elif point == "vocab_copy_wait":
                _need(projected and i < projected[0], "head projection before weight wait")
            elif point == "vocab_retire":
                _need(projected[-1] < i, "head slot retired before final consumer")
            elif point == "vocab_drained":
                if self.coordinator is None:
                    self.coordinator = stream
                _need(stream == self.coordinator and i < markers["candidate_ready"], "late or foreign head drain")
            if point in ("vocab_embedding_ready","vocab_head_input","vocab_copy","vocab_retire"):
                key = ("vocab", point, start if point in ("vocab_copy","vocab_retire") else None)
                _need(self.events.setdefault(key,row["event_id"]) == row["event_id"], "changed vocabulary event")
        _need(len(set(self.events.values())) == len(self.events), "aliased vocabulary events")

    def _streams(self, copy, compute):
        if self.streams is None:
            self.streams = (copy,compute)
        _need(_int(copy) and _int(compute) and copy != compute and self.streams == (copy,compute),
              "changed or aliased runtime streams")


def _weight_work(stage, job, taps, groups, input_receipts, order, transfers):
    consumers = [(tuple(owner for owner,_ in group), sum(m for _,m in group)) for group in groups]
    units = stage.plan.units
    if stage.device.type == "cpu":
        _need(not taps["rank_transfer"] and not any(taps[p] for p in _WEIGHT_POINTS)
              and len(taps["rank_cpu_unit"]) == len(units),
              "CPU unit count or transfer claim differs from local plan")
        for unit, event in zip(units, taps["rank_cpu_unit"], strict=True):
            _fields(event, dict(unit=unit.unit_id, operation=unit.operation, layer=unit.layer_id,
                resident=True, h2d_bytes=0, consumers={t.weight_name: consumers for t in unit.tensors}),
                "CPU matrix consumption")
        return 0
    _need(not taps["rank_cpu_unit"], "CPU operand on Native stage")
    ledger = _only(taps["rank_transfer"], "completed transfer ledger")["ledger"]
    resident = [u for u in units if u.layer_id in stage.budget.resident_layer_ids]
    streamed = [u for u in units if u.layer_id not in stage.budget.resident_layer_ids]
    total = sum(u.transfer_bytes for u in streamed)
    _fields(ledger, dict(device=str(stage.device), phase=job["phase"], request_ids=job["ids"],
        starts=job["starts"], store_mode="pinned_staging", resident_units=[u.unit_id for u in resident],
        scope="streamed_transformer_units_only", checked_physical_pcie=False, expected_units=len(streamed),
        actual_units=len(streamed), commands=len(streamed), payload_bytes=total), "stage transfer ledger")
    _need(_int(ledger["store_generation"]) and ledger["runtime_instance"], "missing actual transfer owner")
    if resident:
        _fields(ledger["resident_completion"], dict(device=str(stage.device), event_complete=True),
                "unproven resident completion")
    placement = build_rank_transformer_placement(stage.plan, stage.options["resident_prefix_layers"], pipeline=True,
        resident_layer_ids=stage.options["resident_layer_ids"])
    offsets = {r.weight_name: r.device_offset for r in placement.resident_tensors}
    if input_receipts:
        _input_offsets(units, offsets, input_receipts)
    for members, key in ((resident, "resident_entries"), (streamed, "entries")):
        actual = ledger.get(key, [])
        _need(len(actual) == len(members), "weight unit count changed across microbatches")
        for unit, event in zip(members, actual, strict=True):
            shards = [(t.weight_name, t.storage_region, t.host_offset, t.storage_bytes,
                       offsets.get(t.weight_name, t.device_offset)) for t in unit.tensors]
            _fields(event, dict(unit=unit.unit_id, shards=shards,
                    consumers={t.weight_name: consumers for t in unit.tensors}), "wrong weight shard or owner")
            if key == "entries":
                _fields(event, dict(commands=1, payload_bytes=unit.transfer_bytes,
                    events=("copy_record", "compute_wait", "compute_record", "coordinator_drained")),
                    "incomplete weight load")
                _need(_int(event["slot"], 0) and event["slot"] < stage.options["slots"]
                      and (stage.options["prefetch_depth"] or not event["slot"]), "invalid staging slot")
    for point in _WEIGHT_POINTS:
        _need(len(taps[point]) == len(streamed), "missing transfer fence " + point)
        for row, unit, event in zip(taps[point], streamed, ledger["entries"], strict=True):
            _fields(row, dict(layer=unit.layer_id, operation=unit.operation, slot=event["slot"],
                              nbytes=unit.transfer_bytes, phase=job["phase"]), point)
    for unit, begin, copied, waited, done in zip(streamed, *(taps[k] for k in _WEIGHT_POINTS), strict=True):
        transfer_id = f"{ledger['runtime_instance']}:{job['microbatch']}:{unit.unit_id}"
        _need(all(row["transfer_id"] == transfer_id for row in (begin,copied,waited,done)),
              "transfer generation mismatch")
    transfers.check(order, taps, streamed)
    return total


def _vocab_work(stage, job, taps, tiles, *, order=None, transfers=None):
    """Account separately for gathered embedding rows and full streamed head chunks."""
    plan=stage.plan
    native=stage.device.type=="cuda"
    embedding=native and stage.rank==stage.topology[0] and plan.vocab.stream_embedding
    head=native and bool(tiles) and plan.vocab.stream_lm_head
    row_bytes=2*plan.geometry.hidden_size
    total=0
    used=Counter()
    sequence=[]

    def point(name, **expected):
        key="vocab_"+name
        index=used[key]
        _need(index<len(taps[key]),"missing "+key)
        event=taps[key][index]
        used[key]+=1
        _fields(event,expected,key)
        _need(_int(event["event_id"]) and _int(event["stream"],0),"invalid vocabulary fence")
        sequence.append(event)
        return event

    if embedding:
        total=sum(job["lengths"])*row_bytes
        ready=point("embedding_ready",nbytes=total)
        waited=point("embedding_wait",event_id=ready["event_id"])
        _need(waited["time_ns"]>=ready["time_ns"],"early embedding consumption")
    if head:
        slots=stage.options["slots"]
        first=point("head_input",vocab_size=plan.geometry.vocab_size)
        wait=point("head_wait",event_id=first["event_id"])
        _need(first["time_ns"]<=wait["time_ns"],"head input was not ready")
        previous={}
        chunk=plan.vocab.chunk_rows
        prior=wait["time_ns"]
        copy_stream=None
        for tile,(start,length) in enumerate(tiles):
            slot=tile%slots
            if slot in previous:
                reuse=point("reuse",event_id=previous[slot],slot=slot,stream=copy_stream)
                _need(reuse["time_ns"]>=prior,"early head slot reuse")
                prior=reuse["time_ns"]
            for row in range(start,start+length,chunk):
                end=min(start+length,row+chunk)
                nbytes=(end-row)*row_bytes
                event=point("copy",tile=tile,slot=slot,start=row,end=end,nbytes=nbytes)
                if copy_stream is None:
                    copy_stream=event["stream"]
                _need(event["stream"]==copy_stream and event["time_ns"]>=prior,"changed vocabulary stream")
                prior=event["time_ns"]
                total+=nbytes
            ready=point("copy_wait",event_id=event["event_id"],tile=tile,slot=slot,stream=wait["stream"])
            retire=point("retire",tile=tile,slot=slot,stream=wait["stream"])
            _need(prior<=ready["time_ns"]<=retire["time_ns"],"head tile retirement before completion")
            previous[slot]=retire["event_id"]
            prior=retire["time_ns"]
        done=point("drained",event_id=retire["event_id"])
        _need(done["time_ns"]>=prior,"incomplete vocabulary drain")
    _need(all(len(rows)==used[key] for key,rows in taps.items() if key.startswith("vocab_")),
          "unexpected vocabulary transfer or duplicate fence")
    if sequence and transfers is not None:
        transfers.vocabulary(order,sequence)
    return total


def _nested_geometry(bucket, h, kv, d):
    # The Gather is still rectangular. The SDPA operands contain only live keys.
    n, lengths = len(bucket.indices), bucket.kv_lengths
    qshape = [(h, 1, d)] * n
    kshape = [(h, s, d) for s in lengths]
    scores = h * sum(lengths)
    return dict(q_shape=qshape, k_shape=kshape, v_shape=kshape, output_shape=qshape,
                backend="flash", mask_kind="nested", is_causal=False, mask_shape=None,
                scale=1.0/sqrt(d), mask_bytes=0, kv_alignment_columns=0,
                kv_padding_tokens=0, q_padding_tokens=0, logical_score_elements=scores,
                physical_score_elements=scores, valid_score_elements=scores, extra_score_elements=0,
                kv_gather_bytes=2*n*bucket.max_kv*kv*d*2,
                gqa_expansion_bytes=0 if h == kv else 2*scores*d*2)


def _attention_record(row, fields):
    _record_fields(row, fields, "Attention")


def _varlen_geometry(bucket, h, kv, d):
    """Reconstruct right-aligned owner intervals from the independently replayed job."""
    from itertools import accumulate
    from layer_streaming.attention.paged.native_varlen_abi import VARLEN_OP
    from layer_streaming.attention.paged.native_varlen_pack import SEQ32

    q, k = bucket.q_lengths, bucket.kv_lengths
    shape_q, shape_k = (sum(q), h, d), (sum(k), h, d)
    _need(not bucket.kv_pad and sum(k)*h*d <= SEQ32 and h <= 65535 and d <= 256 and not d % 8,
          "unaddressable varlen Prefill")
    scores = h*sum(x*y for x, y in zip(q, k, strict=True))
    packed = 2*sum(k)*h*d*2
    return dict(q_shape=shape_q, k_shape=shape_k, v_shape=shape_k, output_shape=shape_q,
                cu_q=tuple(accumulate(q, initial=0)), cu_k=tuple(accumulate(k, initial=0)),
                max_q=max(q), max_k=max(k), operator=VARLEN_OP, backend="flash",
                mask_kind="varlen_lower_right", is_causal=True, mask_shape=None, mask_bytes=0,
                kv_alignment_columns=0, q_padding_tokens=0, kv_padding_tokens=0,
                logical_score_elements=scores, physical_score_elements=scores,
                valid_score_elements=scores-h*sum(x*(x-1)//2 for x in q),
                extra_score_elements=0, scale=1.0/sqrt(d),
                kv_gather_bytes=2*len(k)*max(k)*kv*d*2, packed_kv_bytes=packed,
                gqa_expansion_bytes=0 if h == kv else packed)


def _attention(stage, job, rows, taps, prompts):
    from .t08_sdpa_geometry import owner_fields, rectangle_fields, request_fields
    g = stage.plan.geometry
    h, kv, d = g.num_attention_heads, g.num_key_value_heads, g.head_dim
    ids, qs, starts = job["ids"], job["lengths"], job["starts"]
    lengths = [q+p for q,p in zip(qs, starts, strict=True)]
    layers = stage.rank.kv_layer_ids
    phase, cpu = job["phase"], stage.device.type == "cpu"
    prefill, decode = stage.capability.phase_routes
    provider = (prefill if phase == "prefill" else decode)[1]
    _need(len(rows["attention_route"]) == len(layers), "missing layer Attention submission")
    for layer, route in zip(layers, rows["attention_route"], strict=True):
        _attention_record(route, {"route_id", "layer_global", "route"})
        _fields(route, dict(layer_global=layer), "global layer")
        validate_route(route["route"], job, layer-stage.rank.layer_start, decode[1], provider, cpu=cpu)
    if stage.attention_mode == "bucketed_sdpa":
        groups = plan_buckets(qs, lengths, phase=phase)
        if cpu:
            from layer_streaming.attention.paged.bucketed_sdpa import cpu_prefill_buckets
            groups = cpu_prefill_buckets(groups, phase=phase, prompts=prompts)
        # Each layer and bucket reports the same complete reservation, not an
        # additive contribution or a measured peak. BF16 is checked at open.
        workspace = bucketed_workspace(len(ids), max(b.max_kv + b.kv_pad for b in groups),
            max(qs), sum(qs), h, kv, d, 2, stage.capability.page_size,
            nested_decode=phase == "decode" and stage.capability.execution.nested_decode)
        _need(workspace <= stage.phase_workspace_bounds[int(phase == "decode")],
              "unbudgeted SDPA workspace")
        actual = rows["attention_group"]
        _need(len(actual) == len(groups)*len(layers) and not taps["rank_sdpa"], "extra or missing SDPA bucket")
        for i, row in enumerate(actual):
            layer, bucket = layers[i//len(groups)], groups[i%len(groups)]
            suffix = bucket.mask_kind == "suffix"
            right = phase == "prefill" and suffix and stage.capability.execution.lower_right_prefill
            histories = {s-q for s, q in zip(bucket.kv_lengths, bucket.q_lengths, strict=True)}
            variable = right and len(histories) > 1 and getattr(stage, "math_policy", None) in VARLEN_POLICIES
            _attention_record(row, _GROUP_FIELDS | _VARLEN_FIELDS if variable else _GROUP_FIELDS)
            _fields(row, owner_fields(bucket, layer, phase, ids, h, kv), "SDPA owners and lengths")
            if variable:
                _need(not cpu, "packed causal Prefill requires CUDA")
                _fields(row, _varlen_geometry(bucket, h, kv, d), "actual packed Prefill")
            elif suffix and phase == "decode" and stage.capability.execution.nested_decode:
                _need(not cpu, "nested Decode requires CUDA")
                _fields(row, _nested_geometry(bucket, h, kv, d), "actual nested Decode")
            else:
                lower = right and bucket.max_kv > bucket.max_q and not bucket.kv_pad and len(histories) == 1
                _need(not lower or not cpu, "lower-right Prefill requires CUDA")
                _fields(row, rectangle_fields(bucket, h, kv, d, cpu=cpu, lower=lower),
                        "actual SDPA rectangle")
            _fields(row, dict(workspace_bytes=workspace), "microbatch SDPA workspace")
        return [[ids[i] for i in group.indices] for group in groups]
    actual = taps["rank_sdpa"]
    _need(not rows["attention_group"] and len(actual) == len(layers)*len(ids), "requestwise SDPA coverage")
    suffix_flash = stage.capability.execution.requestwise_suffix_flash
    _need(not suffix_flash or (not cpu and stage.attention_mode == "requestwise"
          and stage.options["dense_compute_mode"] == "packed_live_rows"
          and stage.options["requestwise_linear"] is False), "unauthorized requestwise suffix Flash")
    for i, row in enumerate(actual):
        layer, j = layers[i//len(ids)], i % len(ids)
        p, q, s = starts[j], qs[j], lengths[j]
        pad = (_cpu_prefill_padding(p, s, prompts[j]) if cpu and phase == "prefill" else (0,0,0))
        lower = suffix_flash and phase == "prefill" and p > 0 and q > 1 and not any(pad)
        _attention_record(row, _REQUEST_FIELDS | _SUFFIX_FIELDS if lower else _REQUEST_FIELDS)
        _fields(row, request_fields(layer, phase, ids[j], p, q, h, d, pad, prefill[1], lower=lower),
                "requestwise SDPA operator")
    return [[owner] for owner in ids]


def _view(view, shape, label, *, row_width=None):
    """Contiguous dimensions except for a declared BF16 column split."""
    _fields(view, dict(shape=shape), label)
    stride = view.get("stride")
    _need(type(stride) in (list, tuple) and len(stride) == len(shape)
          and all(_int(s, 0) and (dim == 1 or s == (row_width if row_width and i == 1 else prod(shape[i+1:])))
                  for i, (dim, s) in enumerate(zip(shape, stride))), label + " stride")


def _detail(row, expected, label):
    _fields(row["detail"], expected, label)
    _need(row["detail"].keys() == expected.keys(), "unexpected " + label + " metadata")


def _rms_plan(stage, job, *, head):
    if getattr(stage, "math_policy", None) not in RMS_POLICIES or not stage.decode_down_warp:
        return None
    from layer_streaming.rms_layout import plan
    _need(stage.device.type == "cuda" and stage.decode_output_bmm
          and stage.options["dense_compute_mode"] == "packed_live_rows"
          and ("final_head" if head else "residual_rms") in stage.fusions,
          "invalid rank for logical RMS")
    return plan(job["phase"], stage.plan.geometry.hidden_size, tuple(job["lengths"]),
                tuple(job["starts"]), tuple(job["prompts"]), tuple(job["valid_rows"]),
                head_rows=tuple(job["head_rows"]) if head else None)


def _rms_launch(actual, rows, *, vocab=None):
    """Occupancy is an observation. Derive the legal grid and enforce the ABI."""
    stream = actual["stream"]
    _need(_int(stream, 0) and stream < 2**64, "invalid RMS stream")
    if vocab is None:
        return dict(blocks=rows, threads=256, stream=stream, status=0)
    from layer_streaming.fused_head_kernel import _grid
    sm, active = actual["processors"], actual["occupancy"]
    _need(_int(sm) and _int(active) and max(sm, active) < 2**31, "invalid RMS occupancy")
    return dict(blocks=_grid(rows, vocab, sm, active), processors=sm, occupancy=active, stream=stream, status=0)


def _rms_streams(rows, seen, transfer, *, streamed, hardware=None):
    """One SM count per rank and one occupancy per compiled Head program.

    These are repeat observations. They do not authenticate device identity.
    Keep them separate from the handles in the stream namespace.
    """
    if hardware is None:
        hardware = {}
    for row in rows:
        info = row["detail"]
        if "rms_plan" not in info and "vector_plan" not in info:
            continue
        if row["name"] == "final_head":
            # Vector-only generations already recorded actual occupancy.
            # No synthetic RMS receipt is needed to bind repeated launches.
            launch = info["rms_launch"] if "rms_plan" in info else info["vector_plan"]["launch"]
            source = info["identity"]["source_sha256"]
            sm, active = launch["processors"], launch["occupancy"]
            _need(hardware.setdefault("processors", sm) == sm and hardware.setdefault(source, active) == active,
                  "cooperative device or per-program occupancy changed")
            lane = info.get("stage_plan", {}).get("query_stream")
            if lane is not None:
                _query_lane(lane, seen, transfer)
            _head_lane(launch["stream"], seen, transfer, streamed)
        else:
            stream = info["launch"]["stream"]
            _need((transfer is None or stream == transfer[1]) and seen.setdefault(0, stream) == stream
                  and all(v != stream for i,v in seen.items() if type(i) is int and i > 0),
                  "RMS differs from the layer compute stream")


def _head(stage, rows, tiles, m, out, *, vector_plan=None, rms=None, job=None):
    # Even all-row diagnostics receive a fresh position vector on the
    # terminal pipeline stage. A zero-row selection has no Head event.
    from layer_streaming.fused_head_kernel import identity
    cpu = stage.device.type == "cpu"
    h = stage.plan.geometry.hidden_size
    storage = "streamed" if stage.plan.vocab.stream_lm_head else "resident"
    _need(out and tiles and len(rows) == len(tiles) + int(cpu), "wrong Head kernel count")
    first = rows[0]
    inputs, outputs = first["inputs"], first["outputs"]
    split = False
    _need(len(inputs) in ((3,) if cpu else (4,5)) and len(outputs) == (1 if cpu else 2),
          "Head normalization operand count")
    _view(inputs[0], (1,m,h), "Head hidden")
    _view(inputs[1], (h,), "Head norm scale")
    _view(inputs[2], (out,), "Head positions")
    _view(outputs[0], (1,out,h), "Head normalized rows")
    detail = dict(epsilon=stage.config.rms_norm_eps, workspace_bytes=2*out*h)
    if cpu:
        _fields(first, dict(operation="gather_rms", precision="fp32_bf16_round"), "CPU Head")
        _detail(first, dict(detail, kernel="cpu_reference", shared_bytes=0), "CPU Head")
    for row, (start, count) in zip(rows[int(cpu):], tiles, strict=True):
        cooperative = not cpu and start == 0
        tile = dict(storage=storage, vocab_start=start, vocab_end=start+count)
        if cooperative:
            ordered = rms is not None and rms.eligible
            if rms is not None:
                actual = row["detail"]["rms_launch"]
                tile.update(rms_plan=rms.fields(), shared_bytes=1024,
                            rms_launch=_rms_launch(actual, out, vocab=count))
                if vector_plan is not None:
                    _need(_same(actual, vector_plan["launch"]), "conflicting cooperative launches")
            if vector_plan is not None:
                program = identity(vector=bool(vector_plan["lanes"]), ordered=ordered)
                if vector_plan["lanes"] and stage.math_policy not in VECTOR_POLICIES:
                    # v4-v6 produced one immutable contiguous-subgroup source.
                    # A current kernel cannot be replayed under that old ABI.
                    program["source_sha256"] = "e903c6a4652351b83cb2c25fd5882fbb87d69dc245380486f4062e105ce3a422"
                tile.update(detail, identity=program, vector_plan=vector_plan)
            elif (rms is not None and stage.math_policy in MMA_POLICIES and job["phase"] == "prefill"
                  and stage.preparation.stage_lookups):
                _need(count == stage.plan.geometry.vocab_size, "staged projection requires a full table")
                inquiry = _staged_projection(stage, job, row, out, rms)
                split = inquiry["eligible"] and "partition" in inquiry
                tile.update(detail, identity=identity(ordered=ordered, staged=inquiry["eligible"] and not split,
                                                      partitioned=split), stage_plan=inquiry)
            else:
                tile.update(detail, identity=identity(ordered=ordered))
        else:
            _need(len(row["inputs"]) == 2 and len(row["outputs"]) == 1, "Head linear operand count")
            _view(row["inputs"][0], (out,h), "Head linear rows")
            _fields(row["inputs"][0], dict(stride=outputs[0]["stride"][1:]), "Head normalized row reuse")
        _fields(row, dict(operation="norm_projection" if cooperative else "linear",
                precision="fp32_bf16_round" if cooperative else "bf16"), "Head tile")
        _detail(row, tile, "Head tile")
        _view(row["inputs"][-1], (count,h), "Head projection")
        _view(row["outputs"][-1], (out,count), "Head scores")
    _need((len(inputs) == 5) == split, "wrong partitioned Head operands")
    if split:
        _view(inputs[3], (len(job["valid_rows"]),), "Head delivery index")
        _fields(inputs[3], dict(stride=(1,)), "Head delivery index")


def _rotary(stage, row, m, layer, limits):
    from layer_streaming.dense_weight_layout import canonical
    from layer_streaming.kv.rope_kv_source import rope_kv_identity, rope_kv_workspace
    g = stage.plan.geometry
    cpu = stage.device.type == "cpu"
    q = (m, g.num_attention_heads, g.head_dim)
    k = (m, g.num_key_value_heads, g.head_dim)
    inputs, outputs = row["inputs"], row["outputs"]
    _need(len(inputs) == (5 if cpu else 8) and len(outputs) == (2 if cpu else 4),
          "RoPE+KV operand count")
    packed = (q[1] + 2*k[1]) * q[2]
    for view, shape, op in zip(inputs[:3], (q,k,k), ("q","k","v"), strict=True):
        # Learned per-head Q/K normalization materializes a dense result.
        # A singleton row may be restrided by view() within the kernel ABI.
        split = "qkv" in stage.fusions and canonical(layer, f"self_attn.{op}_norm.weight") not in stage.plan.weights
        width = prod(shape[1:])
        strides = (width, packed) if m == 1 else (packed if split else width,)
        _fields(view, dict(shape=shape), "RoPE " + op)
        stride = view["stride"]
        _need(_int(stride[0]) and stride[0] in strides and _same(stride[1:], (shape[2],1)), "RoPE row layout")
    for view in inputs[3:5]:
        _view(view, (1,m,g.head_dim), "rotary coefficients")
    _view(outputs[0], q, "rotated query")
    _view(outputs[-1], k, "rotated key")
    if cpu:
        _fields(row, dict(operation="cpu_rotary_then_append", precision="bf16"), "CPU rotary reference")
        _detail(row, dict(local_layer=layer-stage.rank.layer_start, kernel="cpu_reference", fused=False),
                "CPU rotary reference")
    else:
        # PipelineTrace.observing installs the diagnostic taps, so the
        # writer must also return the rotated K mirror on this path.
        _view(inputs[5], (1,m), "RoPE positions")
        for view in inputs[6:]:
            _fields(view, dict(shape=(m,), stride=(1,)), "RoPE+KV slot layout")
        pool = (limits["page_count"], k[1], limits["page_size"], k[2])
        for view in outputs[1:3]:
            _fields(view, dict(shape=pool, stride=(prod(pool[1:]),prod(pool[2:]),pool[3],1)), "KV pool layout")
        stream = row["detail"]["stream"]
        _need(_int(stream,0), "invalid RoPE+KV stream")
        identity = rope_kv_identity()
        workspace = rope_kv_workspace(m, q[1], k[1], g.head_dim, mirror=True)
        _fields(row, dict(operation=identity["name"], precision="bf16"), "RoPE+KV launch")
        _detail(row, dict(identity=identity, workspace=workspace, stream=stream, mirror=True), "RoPE+KV launch")


def _activation(stage, row, m, name, location, *, rms=None):
    from layer_streaming.fusion_math import SYMBOLS
    g = stage.plan.geometry
    cpu = stage.device.type == "cpu"
    residual = name == "residual_rms"
    width = g.hidden_size if residual else g.intermediate_size
    shape = (1,m,width)
    inputs, outputs = row["inputs"], row["outputs"]
    _need(len(inputs) == 2+int(residual) and len(outputs) == 1+int(residual), name + " operand count")
    # Gate+Up returns two column views into its joint activation. Separate
    # projections produce two packed matrices.
    split = not residual and "gate_up" in stage.fusions
    for view in inputs[:2]:
        _view(view, shape, name + " input", row_width=2*width if split else width)
        _need(view["stride"][2] == 1 and view["stride"][1] >= width, name + " matrix stride")
    for view in outputs:
        _view(view, shape, name + " output")
    detail = dict(kernel="cpu_reference" if cpu else SYMBOLS[0 if residual else 1],
                  workspace_bytes=2*prod(shape)*len(outputs), shared_bytes=1024 if residual and not cpu else 0)
    if residual:
        _view(inputs[2], (width,), "RMS norm scale")
        detail.update(site=location, epsilon=stage.config.rms_norm_eps)
        if rms is not None:
            from layer_streaming.fusion_math import identity
            program = identity(ordered=rms.eligible)
            detail.update(kernel=program["symbols"][0], identity=program, rms_plan=rms.fields(),
                          launch=_rms_launch(row["detail"]["launch"], m))
    _fields(row, dict(operation=name, precision="fp32_bf16_round"), name)
    _detail(row, detail, name)


def _fusion(stage, job, events, tiles, totals, limits, input_receipts=None, *, weight_offsets, vector_plan=None):
    g = stage.plan.geometry
    device = str(stage.device)
    cpu = stage.device.type == "cpu"
    m, h = sum(job["lengths"]), g.hidden_size
    actual = defaultdict(list)
    for event in events:
        _record_fields(event, _FUSION_FIELDS, "fusion")
        name, layer = event["name"], event["layer"]
        _need(layer is None if name == "final_head" else _int(layer,0), "invalid fusion layer")
        actual[layer, name, event["detail"].get("site", name)].append(event)
        inputs, outputs = event["inputs"], event["outputs"]
        _need(type(inputs) is list and type(outputs) is list, "invalid fusion operands")
        types = ["torch.bfloat16"] * len(inputs)
        if name == "rope_kv" and not cpu and len(inputs) == 8:
            types[5:8] = ["torch.int64", "torch.int32", "torch.int32"]
        elif name == "final_head" and event["operation"] in ("gather_rms", "norm_projection"):
            _need(len(inputs) in ((3,) if cpu else (4,5)), "Head normalization operand count")
            types[2] = "torch.int64"
            if len(inputs) == 5:
                types[3] = "torch.int64"
        for view, dtype in zip(inputs + outputs, types + ["torch.bfloat16"]*len(outputs), strict=True):
            _fields(view, dict(device=device, dtype=dtype), "fusion tensor evidence")
            _need(set(view) == {"shape","stride","dtype","device"}, "unknown fusion tensor evidence")
    for site in stage.fusion_sites(tuple(job["head_rows"])):
        layer, name, location = site["layer"], site["name"], site["site"]
        key = layer, name, location
        rows = actual.pop(key, [])
        n = totals.setdefault(key, dict(rank=site["rank"], layer=layer, name=name, site=location,
            planned=0, applicable=0, actual=0, cpu_reference=0, exclusions=Counter()))
        n["planned"] += site["planned"]
        n["applicable"] += site["applicable"]
        if site["exclusion"]:
            n["exclusions"][site["exclusion"]] += 1
            _need(not rows, "excluded fusion ran at " + str(key))
            continue
        reference = cpu and name not in ("qkv", "gate_up")
        n["cpu_reference" if reference else "actual"] += 1
        if name == "final_head":
            _head(stage, rows, tiles, m, len(job["head_rows"]), vector_plan=vector_plan,
                  rms=_rms_plan(stage, job, head=True), job=job)
            continue
        row = _only(rows, str(key))
        detail = row["detail"]
        if name in ("qkv", "gate_up"):
            kv = g.num_key_value_heads * g.head_dim
            parts, sizes = ((("q_proj","k_proj","v_proj"), (g.num_attention_heads*g.head_dim, kv, kv))
                            if name == "qkv" else (("gate_proj","up_proj"), (g.intermediate_size,)*2))
            offsets = detail["storage_offsets"]
            _need(_int(offsets[0], 0), "invalid fused view offset")
            _fields(row, dict(operation="linear", precision="bf16"), "combined projection")
            _fields(detail, dict(operations=parts, split_sizes=sizes, weight_copy_bytes=0,
                    storage_offsets=[offsets[0]+h*sum(sizes[:i]) for i in range(len(parts))]),
                    "contiguous combined projection")
            _need(len(row["inputs"]) == 2 and len(row["outputs"]) == 1, "fused projection operand count")
            _check_offsets(weight_offsets, layer, parts, offsets, name + " weight placement")
            _view(row["inputs"][0], (1,m,h), "fused projection input")
            _fields(row["inputs"][1], dict(shape=(sum(sizes),h), stride=(h,1)), "fused matrix")
            _view(row["outputs"][0], (1,m,sum(sizes)), "fused projection output")
            desc = _projection_impl(stage, job["phase"], name, m, sum(sizes), h, detail)
            fields = {"operations","split_sizes","storage_offsets","weight_copy_bytes"}
            if detail.get("implementation") is not None:
                fields.update(("implementation", detail["implementation"]))
            _need(set(detail) == fields, "unknown fused projection metadata")
            if desc is not None:
                _need(desc["weight_offset"] == offsets[0] and input_receipts is not None and
                      _same(input_receipts.get((layer, name)), desc), "different GEMM and fusion input BMM")
        elif name == "rope_kv":
            _rotary(stage, row, m, layer, limits)
        else:
            order = _rms_plan(stage, job, head=False) if name == "residual_rms" else None
            _activation(stage, row, m, name, location, rms=order)
    _need(not actual, "unexpected fusion layer or site")


def _fusion_order(stage, rows, taps):
    """Join fused operations to their actual producers and consumers in log order."""
    if not stage.fusions:
        return
    expected = []
    def add(layer, name, site=None):
        if name in stage.fusions:
            expected.append(("fusion", layer, name, site))
    for gemm in rows["gemm"]:
        op, layer = gemm["operation"], gemm["layer"]
        if op == "o_proj":
            add(layer, "rope_kv")
        elif op == "down_proj":
            add(layer, "silu_mul")
        elif op == "lm_head":
            if stage.device.type == "cpu" and gemm["vocab_start"] == 0:
                add(layer, "final_head")
            add(layer, "final_head")
        expected.append(("gemm", layer, op, None))
        if op in ("qkv", "gate_up"):
            add(layer, op)
        elif op == "o_proj":
            add(layer, "residual_rms", "post_attention")
        elif op == "down_proj" and layer + 1 < stage.rank.layer_stop:
            add(layer, "residual_rms", "next_input")
    _need(_same(rows["operations"], expected), "fusion order disagrees with physical projections")
    if "rope_kv" in stage.fusions and stage.device.type == "cuda":
        rotary = [r for r in rows["fusion"] if r["name"] == "rope_kv"]
        for event, fence in zip(rotary, taps["kv_write"], strict=True):
            _fields(fence, dict(layer=event["layer"]-stage.rank.layer_start,
                    stream=event["detail"]["stream"]), "RoPE+KV write fence")
            _need(event["time_ns"] <= fence["time_ns"], "premature RoPE+KV write fence")


class _Replay:
    def __init__(self, stage, spec, limits):
        self.stage, self.spec, self.limits = stage, spec, limits
        self.index = stage.rank.rank
        self.leases, self.positions, self.pages, self.last_owner = {}, {}, {}, {}
        self.jobs, self.admissions = [], []
        self.timeline, self.transitions = [], []
        self.used_pages = 0
        self.events = defaultdict(list)
        self.sites = {}
        self.input_algorithms = {}
        self.output_algorithms = {}
        self.head_algorithms = {}
        self.transfers = _Transfers()
        self.graph_streams = {}
        self.cooperative_device = {}
        self.kv = KVReceipts()
        self.pending = set()

    def _ticket(self, row):
        limits = self.limits
        job = {k:row[k] for k in _TICKET}
        ids, starts, lengths = job["ids"], job["starts"], job["lengths"]
        step = self.jobs[-1]["step"] if self.jobs else -1
        _need(_int(job["step"], 0) and step <= job["step"] <= step+1
              and _int(job["microbatch"],0) and job["microbatch"] == len(self.jobs)
              and 0 < len(ids) == len(set(ids)) <= limits["max_batch_size"]
              and all(_int(i,0) for i in ids)
              and sum(lengths) <= limits["max_work_item_tokens"], "invalid PP work sequence")
        valid, prompts = [], []
        ends = [n-1 for n in accumulate(lengths)]
        _need(job["phase"] in ("prefill","decode"), "invalid work phase")
        for rid, epoch, start, q, end in zip(ids, job["epochs"], starts, lengths, ends, strict=True):
            current, prompt, capacity = self.leases[rid]
            prompts.append(prompt)
            _need(_int(epoch) and epoch == current and _int(start,0) and start == self.positions[rid]
                  and _int(q) and start+q < capacity and (
                      (start < prompt and job["phase"] == "prefill" and start+q <= prompt
                       and q <= limits["prefill_chunk_tokens"]) or
                      (start >= prompt and job["phase"] == "decode" and q == 1)), "noncontiguous PP owner")
            if start+q >= prompt:
                valid.append(end)
            self.positions[rid] += q
        head = list(range(sum(lengths))) if self.spec.get("diagnostic") else valid
        _fields(job, dict(input_end_rows=ends, valid_rows=valid, head_rows=head), "output row eligibility")
        job.update(prompts=prompts, begin=row["time_ns"])
        return job

    def _pages(self, job, row):
        limits = self.limits
        for rid, pages in zip(job["ids"],row["kv_pages"], strict=True):
            stop = self.positions[rid]
            previous = self.pages[rid]
            _need(len(pages) == (stop+limits["page_size"]-1)//limits["page_size"]
                  and _same(pages[:len(previous)], previous), "KV page prefix changed")
            for i, (pid, generation) in enumerate(pages):
                identity = (rid, self.leases[rid][0], i)
                prior, old = self.last_owner.get(pid, (None,0))
                _need(_int(pid,0) and pid < limits["page_count"] and _int(generation)
                      and ((prior == identity and generation == old) or
                           (prior != identity and generation == old+1 and
                            (prior is None or self.leases.get(prior[0],(None,))[0] != prior[1]))),
                      "duplicate, borrowed or stale physical KV page")
                self.last_owner[pid] = identity, generation
            self.used_pages += len(pages) - len(previous)
            self.pages[rid] = pages


    def _stage(self, job, rows, done):
        stage = self.stage
        rank = stage.rank
        first, final = rank == stage.topology[0], rank == stage.topology[-1]
        _fields(done, {k:job[k] for k in _TICKET}, "completion")
        path = f"logits-{job['microbatch']}.pt" if final and self.spec.get("capture_logits") else None
        _fields(done, dict(layer_start=rank.layer_start, layer_stop=rank.layer_stop,
                kv_lengths=[self.positions[i] for i in job["ids"]], logits_file=path), "completed layer range")
        self._pages(job, done)
        taps = defaultdict(list)
        for row in rows["tap"]:
            taps[row["point"]].append(row)
        groups, heads = _operands(stage, job)
        tiles = _tiles(stage, job)
        receipts, vocab_receipts = _gemms(stage, job, rows["gemm"], groups, heads, tiles)
        # Per-owner algorithms are outside the column BMM selection cache.
        lt = {key: value for key, value in receipts.items() if key[1] != "down_proj" and "branches" not in value}
        _bind_input_algorithms(self.input_algorithms, lt, output_by_width=self.output_algorithms)
        _bind_input_algorithms(self.head_algorithms, vocab_receipts)
        vectors = [g["vector_plan"] for g in rows["gemm"] if "vector_plan" in g]
        _need(len(vectors) <= 1, "multiple cooperative vector plans")
        _fusion(stage, job, rows["fusion"], tiles, self.sites, self.limits, receipts,
                weight_offsets=self.weight_offsets, vector_plan=vectors[0] if vectors else None)
        _fusion_order(stage, rows, taps)
        attention = _attention(stage, job, rows, taps, job["prompts"])
        transfer = _weight_work(stage, job, taps, groups, receipts, rows["weights"], self.transfers)
        vocabulary = _vocab_work(stage,job,taps,tiles,order=rows["weights"],transfers=self.transfers)
        if stage.device.type == "cuda":
            self.kv.stage(rows["kv"], job, done, self.limits["page_size"], rank.layer_stop-rank.layer_start,
                          self.graph_streams, self.transfers.streams)
        else:
            _need(not taps["kv_release"], "premature CPU KV release")
            self.kv.allocations(taps["kv_allocate"], job, done, self.limits["page_size"])
        _rms_streams(rows["fusion"], self.graph_streams, self.transfers.streams,
                     streamed=stage.plan.vocab.stream_lm_head, hardware=self.cooperative_device)
        if stage.preparation is not None and stage.preparation.streams:
            _need(rows["precision"][0]["precision"]["env"]["CUBLAS_WORKSPACE_CONFIG"] is None,
                  "logical projection requires the default cuBLAS workspace")
            for desc in receipts.values():
                if "branches" in desc:
                    _graph_streams(desc, self.graph_streams, self.transfers.streams)
            for row in rows["gemm"]:
                if "head_plan" in row or "vector_plan" in row:
                    _head_stream(row, self.graph_streams, self.transfers.streams,
                                 streamed=stage.plan.vocab.stream_lm_head)
        if taps["rank_transfer"]:
            ledger = taps["rank_transfer"][0]["ledger"]
            identity = ledger["runtime_instance"]
            _need(identity == getattr(self,"runtime",identity)
                  and ledger["store_generation"] == self.events["rank_load"][0]["resident_load"]["store_generation"],
                  "runtime or checkpoint generation changed between microbatches")
            self.runtime = identity
        _need(len(rows["inputs"]) == int(first) and len(rows["activation_recv"]) == int(not first)
              and len(rows["candidate_ready"]) == int(final), "wrong Embedding, input or Head owner")
        _need(len(rows["precision"]) == int(stage.device.type == "cuda"), "missing Native precision check")
        self.events["precision"].extend(rows["precision"])
        if first:
            job["tokens_in"] = rows["inputs"][0]["tokens"]
        else:
            self.events["activation_recv"].append(rows["activation_recv"][0])
        ids = [i for i, end in zip(job["ids"],job["input_end_rows"]) if end in job["valid_rows"]]
        outcome = "candidates" if ids else "no_output"
        if final:
            _fields(rows["candidate_ready"][0], dict(step=job["step"], ids=ids,
                valid_rows=job["valid_rows"], outcome=outcome,
                nbytes=len(ids)*self.limits["top_k"]*12), "candidate result or successful no-output")
        job.update(end=done["time_ns"], first_gemm=rows["gemm"][0]["time_ns"],
                   last_gemm=rows["gemm"][-1]["time_ns"], output_ids=ids, outcome=outcome,
                   groups=[[o for o,n in group] for group in groups], buckets=attention,
                   gemms=len(rows["gemm"]), h2d=transfer, vocab_h2d=vocabulary)
        self.jobs.append(job)

    def read(self, path, session, headers):
        job = None
        route_id = 0
        fences = set()
        records = _entries(path, session, self.index, last_rank=len(self.spec["layer_counts"])-1)
        for row in _cli_trace(records, self.spec, self.index):
            event = row["event"]
            if event in ("hold_enter", "hold_exit"):
                _need(job is not None and job["microbatch"] == 0 and len(rows["gemm"]) == 1
                      and bool(self.events["hold_enter"]) == (event == "hold_exit"), "misplaced CPU hold")
                _fields(row, dict(microbatch=0), "held CPU ticket")
            elif event in ("hold_release", "duplex_pending"):
                _need(job is None and not self.events["ack"] and self.events["inflight"]
                      and bool(self.events["hold_release"]) == (event == "duplex_pending"), "misplaced CPU release")
                _fields(row, dict(microbatch=self.events["inflight"][-1]["microbatch"]), "CPU release ticket")
            if event in _CONTROL:
                _need(self.events["rank_load"] and not self.events["drained"]
                      and (event not in _DRIVER if self.index else event != "released"),
                      "misplaced PP control or wrong driver rank")
                if event in _PACKET:
                    _need(_int(row["microbatch"], 0), "invalid PP packet identity")
                else:
                    _need("microbatch" not in row, "unexpected PP control identity")
                self.timeline.append(row)
            if event == "cancel_inflight":
                _fields(row, dict(free_pages=self.limits["page_count"]-self.used_pages),
                        "KV ownership during cancellation")
            if event == "drained":
                _need(job is None and not self.pending, "premature rank drain")
            if event == "stage_start":
                _need(job is None and self.events["rank_load"] and not self.events["drained"],
                      "unbound or overlapping local execution")
                job, rows, thread = self._ticket(row), defaultdict(list), row["thread"]
            elif event in _OPERATORS or event == "stage_done":
                _need(job is not None and _same(row["microbatch"],job["microbatch"]) and
                      (row["thread"] == thread or event == "tap" and row["point"].startswith("weight_h2d_")),
                      "physical operator not bound to current stage")
                if event == "attention_route":
                    route_id += 1
                    _fields(row, dict(route_id=route_id), "Attention sequence")
                    # The engine can poll a fence before this stage returns. Stage
                    # validation below must not re-arm a completed submission.
                    if self.stage.device.type == "cuda":
                        data = row["route"]
                        _fields(data, dict(status="submitted", route_result="engine_returned",
                                engine_invoked=True, unresolved_error=False, fallback=False,
                                fence_pending=True, error="unavailable"), "Attention submission")
                        _need(type(data["completion_fence_id"]) is str and
                              data["completion_fence_id"] not in ("", "unavailable"), "missing Attention fence")
                        _need(data["completion_fence_id"] not in fences, "reused Attention fence")
                        fences.add(data["completion_fence_id"])
                        self.pending.add(route_id)
                if event == "stage_done":
                    self._stage(job, rows, row)
                    job = None
                else:
                    rows[event].append(row)
                    if event == "attention_route" or event == "tap" and row["point"] in KV_POINTS:
                        rows["kv"].append(row)
                    if event in ("gemm","fusion","inputs","candidate_ready") or event == "tap" and (
                            row["point"] in (*_WEIGHT_POINTS, "rank_transfer") or row["point"].startswith("vocab_")):
                        rows["weights"].append(row)
                    if event == "gemm":
                        rows["operations"].append((event, row["layer"], row["operation"], None))
                    elif event == "fusion":
                        rows["operations"].append((event, row["layer"], row["name"], row["detail"].get("site")))
            elif event == "attention_completion":
                # _entries binds this per-log ledger to one session, PID and rank.
                _fields(row, dict(status="completed", unresolved_error=False, error=None), "Attention completion")
                _need(set(row) == {"session","pid","rank","time_ns","thread","event","route_id",
                                   "status","unresolved_error","error"} and _int(row["route_id"]) and
                      row["route_id"] in self.pending and not self.events["drained"],
                      "unbound Attention completion")
                self.pending.remove(row["route_id"])
            elif event == "admitted":
                rid, epoch = row["request_id"],row["epoch"]
                prompt, cap = row["prompt_length"],row["capacity"]
                _need(job is None and _int(rid,0) and rid not in self.leases and _int(epoch)
                      and epoch == len(self.admissions)+1 and _int(prompt) and _int(cap)
                      and prompt < cap <= self.limits["max_context_tokens"]
                      and len(self.leases) < self.limits["max_active"], "incorrect generation admission")
                self.leases[rid] = epoch, prompt, cap
                self.admissions.append((rid,epoch,prompt,cap))
                self.transitions.append((len(self.jobs), "open", rid, epoch))
                self.positions[rid], self.pages[rid] = 0, []
            elif event == ("released" if self.index else "terminal"):
                rid = row["id"]
                _need(job is None and _int(rid, 0) and _same(self.leases.pop(rid)[0], row["epoch"]),
                      "stale release")
                self.used_pages -= len(self.pages.pop(rid))
                _fields(row, dict(free_pages=self.limits["page_count"]-self.used_pages), "released KV pages")
                self.transitions.append((len(self.jobs), "close", rid, row["epoch"]))
                self.events[event].append(row)
            elif event == "rank_load":
                opened = _only(self.events["rank_open"], "rank_open")
                self.weight_offsets = _load(self.stage, opened, row, headers, self.limits,
                                            _rank_options(self.spec, self.index))
                self.events[event].append(row)
            elif event in ("rank_open", "connected", "drained", "commit", "token",
                           "result", "request_done", "submitted", "inflight", "activation_send", "last_consume",
                           "hold_enter", "hold_exit", "duplex_pending", "hold_release", "forward_posted",
                           "middle_forward_posted", "return_posted", "ack", "transfer_complete",
                           "cancel_inflight", "reorder"):
                self.events[event].append(row)
        _need(job is None and self.jobs and not self.pending and not self.leases,
              "empty or incomplete stage, Attention fence or owner")
        opened = _only(self.events["rank_open"], "rank_open")
        receipt = _only(self.events["rank_load"], "rank_load")
        self.pid = opened["pid"]
        drained = _only(self.events["drained"],"drained")
        _fields(drained, dict(owners=0, free_pages=self.limits["page_count"],
                              page_count=self.limits["page_count"]), "KV drain")
        _need(opened["time_ns"] <= receipt["time_ns"] <= self.jobs[0]["begin"] and
              self.jobs[-1]["end"] <= drained["time_ns"], "invalid allocation lifetime")
        if self.events["precision"]:
            from layer_streaming.execution_precision import verify_observations
            # CLI stages execute on the opening driver. Transfer callbacks
            # are independent and never supply a precision sample.
            _need(all(r["thread"] == opened["thread"] for r in self.events["precision"]),
                  "foreign CLI precision worker")
            self.precision = verify_observations(self.events["precision"], None, pid=self.pid)
        return self

    def summary(self):
        rank = self.stage.rank
        return dict(rank=self.index, pid=self.pid, device=str(self.stage.device),
                    layers=rank.kv_layer_ids, loaded_weight_bytes=rank.host_weight_bytes,
                    fusions=list(self.sites.values()), gemms=sum(j["gemms"] for j in self.jobs),
                    transformer_h2d_payload_bytes=sum(j["h2d"] for j in self.jobs))


def _query_lane(query, seen, transfer):
    # _graph_streams indexes the caller, capture and first worker as 0,1,2.
    _need(seen.setdefault(2,query) == query and (transfer is None or query not in transfer)
          and all(value != query for key,value in seen.items() if key != 2),
          "changed or aliased cooperative query lane")


def _head_stream(row, seen, transfer, *, streamed):
    """The resident projection uses the caller; a staged Head uses the weight stream."""
    if "vector_plan" in row:
        plan = row["vector_plan"]
        caller, query = plan["launch"]["stream"], plan["query_stream"]
        _query_lane(query, seen, transfer)
    else:
        caller = row["projection_stream"]
    _head_lane(caller, seen, transfer, streamed)
    if "logical_graph" in row:
        _graph_streams(row["logical_graph"], seen, transfer, resident=not streamed)


def _head_lane(caller, seen, transfer, streamed):
    _need((transfer is None or caller != transfer[0]) and seen.setdefault("head", caller) == caller and
          all(caller != value for i,value in seen.items() if type(i) is int and i > 0),
          "Head stream changed or aliases a graph worker")
    if streamed:
        _need(transfer is not None and caller == transfer[1], "Head differs from streamed consumer")


def _graph_streams(desc, seen, transfer, *, resident=False):
    """One owning runtime reuses each private lane over all layers and steps."""
    launch = desc["launch_stream"]
    if transfer is not None and not resident:
        _need(launch == transfer[1], "projection launch differs from weight consumer")
    streams = [launch]
    if "matmul_status" not in desc:
        streams.extend((desc["capture_stream"], *(b["stream"] for b in desc["branches"])))
    for index, stream in enumerate(streams):
        key = "head" if resident and index == 0 else index
        _need(seen.setdefault(key, stream) == stream and (transfer is None or stream != transfer[0])
              and (not index or stream != seen.get("head")),
              "projection stream changed or aliases the copy worker")


def _observed_wire(spec, limits, session):
    """Keep an archived absolute spelling independent of the reader's filesystem."""
    from pathlib import PurePosixPath
    from .t08_protocol import wire_receipt

    path = PurePosixPath(spec["checkpoint"])
    if not path.is_absolute() or ".." in path.parts:
        # Direct CLI input may be relative. This verifier has already opened
        # its actual headers. Portable archive readers never take this branch.
        path = Path(spec["checkpoint"]).resolve(strict=True)
    return wire_receipt(dict(spec, checkpoint=str(path)), limits, session)


def _communications(ranks, directory, spec, session, local):
    from layer_streaming.pipeline_window import Ticket

    first, last = ranks[0], ranks[-1]
    jobs = first.jobs
    n, width = len(jobs), first.stage.plan.geometry.hidden_size
    k = first.limits["top_k"]
    wire = None if local else _observed_wire(spec, first.limits, session)
    payload = 0
    _need(len({r.pid for r in ranks}) == (1 if local else len(ranks)), "wrong process ownership")
    if local:
        _need(len({str(r.stage.device) for r in ranks}) == 1, "local stages changed physical device")
    if spec.get("device","cpu") == "cuda":
        _need(all(str(r.stage.device)=="cuda:0" for r in ranks), "unbound worker-local ordinal")
        if local:
            _need(all(_same(r.precision, first.precision) and
                      r.events["rank_open"][0]["thread"] == first.events["rank_open"][0]["thread"]
                      for r in ranks), "local cuts differ in driver or precision")
    for index, rank in enumerate(ranks):
        events = rank.events
        _need(rank.admissions == first.admissions and rank.transitions == first.transitions
              and len(rank.jobs) == n, "rank admission, release or work mismatch")
        _packets(rank, len(ranks), local)
        _need(len(events["connected"]) == int(not local), "wrong group or local control")
        if not local:
            conn = events["connected"][0]
            _fields(conn,dict(ordered_ranks=list(range(len(ranks))), control="gloo",
                             activation="gloo" if rank.stage.device.type=="cpu" else "nccl",
                             **wire), "ordered groups")
        for name, enabled in (("activation_send",rank is not last), ("activation_recv",rank is not first),
                              ("forward_posted",rank is first and not local),
                              ("middle_forward_posted",not local and rank not in (first,last)),
                              ("return_posted",rank is last and not local), ("last_consume", True)):
            _sequence(events[name], n if enabled else 0, name)
        transfers = events["transfer_complete"]
        directions = set()
        if not local:
            if rank is not first:
                directions.update(("recv","reply"))
            if rank is not last:
                directions.add("forward")
        _need(len(transfers) == len(directions)*n, "incomplete transfer receipts")
        for direction in directions:
            _sequence([t for t in transfers if t["direction"]==direction],n,"completed "+direction)
        for i, job in enumerate(rank.jobs):
            work = jobs[i]
            _fields(job, {key:work[key] for key in (*_TICKET,"groups","buckets")}, "inconsistent rank")
            consume = events["last_consume"][i]
            _fields(consume,dict(source="candidates" if index==0 else "activation"),"last consumption")
            _need(consume["time_ns"] >= job["end"], "early last consumption")
            if not index:
                _need(last.jobs[i]["end"] <= events["result"][i]["time_ns"] <=
                      events["commit"][i]["time_ns"] <= consume["time_ns"], "premature commit")
                if not local:
                    _fields(events["forward_posted"][i],
                            dict(step=job["step"], reserved_replies=len(ranks)-1,
                                 reserved_reply_bytes=(len(ranks)-1)*wire["frame_bytes"],
                                 reserved_return_bytes=len(job["valid_rows"])*k*12), "reserved replies")
                continue
            if not local and rank is not last:
                posted = events["middle_forward_posted"][i]
                _fields(posted, dict(capacity=first.limits["max_inflight"]), "intermediate send lease")
                _need(_int(posted["count"]) and posted["count"] <= posted["capacity"]
                      and posted["time_ns"]>=job["end"],
                      "invalid intermediate send lease")
            shape = (1,sum(job["lengths"]),width)
            size = prod(shape)*2
            payload += size
            left = ranks[index-1]
            send, recv = left.events["activation_send"][i], events["activation_recv"][i]
            _need(left.jobs[i]["end"] <= send["time_ns"] <= job["begin"] <= recv["time_ns"]
                  <= job["first_gemm"], "activation use before completion")
            saved = []
            for row, owner, tag in ((send,index-1,"send"),(recv,index,"recv")):
                from .t08_event_fields import activation_fields
                expected = activation_fields(job, width, owner, tag, spec.get("capture_activations", False))
                _fields(row, expected, "activation handoff")
                path = expected["file"]
                if path:
                    import torch
                    value = torch.load(directory/path, map_location="cpu",weights_only=True)
                    _need(type(value) is torch.Tensor and value.shape == shape and value.is_contiguous()
                          and value.dtype == torch.bfloat16 and torch.isfinite(value).all().item(),
                          "invalid stored activation")
                    saved.append(value.view(torch.uint8))
            if saved:
                _need(torch.equal(*saved), "activation transfer differs bitwise")
    if not local:
        replies = iter(first.events["ack"])
        for i, job in enumerate(jobs):
            ticket = Ticket(**{key:tuple(job[key]) if isinstance(job[key],list) else job[key] for key in _TICKET})
            for rank in ranks[1:]:
                receipt = next(replies)
                _fields(receipt, dict(microbatch=i,source_rank=rank.index,reply=ticket.reply(rank is last,k)),
                        "unbound remote acknowledgement")
                _need(rank.jobs[i]["end"] <= receipt["time_ns"] <= first.events["result"][i]["time_ns"],
                      "stale or incomplete acknowledgement")
        _need(next(replies,None) is None, "duplicate response")
        group = directory/"group.json"
        if group.exists():
            from .t08_event_fields import validate_group
            pids = validate_group(_parse(group.read_bytes()), session, len(ranks))
            _need(pids == [r.pid for r in ranks] and [r.index for r in ranks] == list(range(len(ranks))),
                  "worker group identity or exit")
    return dict(activation_bytes=0 if local else payload,
                candidate_bytes=0 if local else sum(len(j["valid_rows"])*k*12 for j in jobs),
                transport="local" if local else "gloo" if first.stage.device.type=="cpu" else "nccl+gloo")


def _joint(ranks, local, spec, required):
    if not (required or spec.get("cpu_hold")):
        return None
    first, last = ranks[0],ranks[-1]
    _need(not local and len(first.jobs)>=2 and first.limits["max_inflight"]>=2, "no independent pipeline")
    probe = spec.get("cpu_hold")
    if probe:
        a = last.jobs[0]
        enter = _only(last.events["hold_enter"],"hold enter")
        leave = _only(last.events["hold_exit"],"hold exit")
        release = _only(first.events["hold_release"],"hold release")
        duplex = _only(first.events["duplex_pending"],"pending duplex")
        b = first.jobs[1]
        # before_collect observes the last ticket actually posted in the
        # first step. The probing window can be shorter than the slot count.
        tail = max(j["microbatch"] for j in first.jobs if j["step"] == 0)
        forwarded = first.events["forward_posted"][tail]
        returned = last.events["return_posted"][0]
        _need(release["microbatch"] == duplex["microbatch"] == tail >= 1 and
              a["first_gemm"] <= enter["time_ns"] < b["begin"] <= b["first_gemm"] <= b["last_gemm"]
              <= b["end"] < forwarded["time_ns"] <= release["time_ns"] < leave["time_ns"] <= a["end"]
              < returned["time_ns"] < duplex["time_ns"] < first.events["ack"][0]["time_ns"],
              "no blocked-stage progress or simultaneous outstanding forward and reply")
    best = None
    for i,a in enumerate(last.jobs):
        for b in first.jobs[i+1:i+first.limits["max_inflight"]]:
            if a["step"] != b["step"] or (probe and (i,b["microbatch"]) != (0,1)):
                continue
            if (a["first_gemm"] < b["last_gemm"] <= b["end"] < a["end"]
                    and not set(a["ids"]).intersection(b["ids"]) and
                    all(len(j["ids"])>=2 and j["groups"]==j["buckets"]==[j["ids"]] for j in (a,b))):
                best = dict(step=a["step"], first=i, second=b["microbatch"], owners=[a["ids"],b["ids"]],
                            controlled_cpu_hold=bool(probe), duplex_pending=bool(probe),
                            last_rank_first_gemm_ns=a["first_gemm"], first_rank_second_done_ns=b["end"],
                            last_rank_first_done_ns=a["end"], gpu_overlap_proven=False)
                break
        if best is not None:
            break
    _need(best is not None or not required, "no same-run packed Linear, full SDPA and stage progress")
    return best


def _verify(directory, spec, require_joint, required_width, expected_math_policy):
    layout, limits = _layout(spec), _limits(spec)
    local = len(layout)==1 or spec.get("local",False)
    _need(type(require_joint) is bool and spec.get("observe",True) and not spec.get("timing")
          and "http" not in spec and spec["requests"], "observed CLI evidence required")
    result = _parse((directory/"result.json").read_bytes())
    active = ComputePolicy.parse(spec.get("options", {})).active
    _result_fields(result, active)
    version = result.get("math_policy")
    _need(expected_math_policy is None or version == expected_math_policy,
          "foreign or missing PP math policy")
    planner = plan_pipeline_rank
    if active and version != MATH_POLICY:
        # Legacy readers cannot authorize a live plan.
        from functools import partial
        from layer_streaming.pipeline_rank import plan_recorded_rank
        planner = partial(plan_recorded_rank, math_policy=version)
    session = spec.get("session",result["session"])
    _need(type(session) is str and session and
          {p.name for p in directory.glob("rank-*.jsonl")} == {f"rank-{i}.jsonl" for i in range(len(layout))},
          "missing or extra PP rank")
    checkpoint = Path(spec["checkpoint"])
    headers = CheckpointManifest.from_path(checkpoint).tensors
    ranks = []
    for i in range(len(layout)):
        path = directory/f"rank-{i}.jsonl"
        with path.open("rb") as f:
            start = _parse(f.readline())
        device = start["local_device"]
        _need(device.split(":")[0] == spec.get("device","cpu"), "wrong device class")
        options = _rank_options(spec,i)
        _need(options.get("validate_headers",True) is True,"unvalidated checkpoint")
        stage = planner(checkpoint,layout,i,device=device,**limits,**options)
        _need(stage.math_policy == version, "rank math differs from recorded result")
        ranks.append(_Replay(stage,spec,limits).read(path, session, headers))
    first = ranks[0]
    jobs = first.jobs
    _fields(result,dict(session=session,drained=True,microbatches=len(jobs),steps=jobs[-1]["step"]+1),
            "work count or drain")
    delivered = _outputs(first,result,spec,vocab_size=first.stage.plan.geometry.vocab_size)
    links = _communications(ranks,directory,spec,session,local)
    joint = _joint(ranks,local,spec,require_joint)
    decodes = [j for j in jobs if j["phase"]=="decode"]
    widths = [len(j["ids"]) for j in decodes]
    if required_width is not None:
        _need(_int(required_width) and widths == list(range(required_width,0,-1)),
              "missing ordered full-width to singleton Decode")
        if first.stage.attention_mode=="bucketed_sdpa":
            _need(all(j["buckets"]==[j["ids"]] for j in decodes), "split bucket cannot prove full width")
    work = [dict(**{k:j[k] for k in (*_TICKET,"delivered","groups","buckets")},
            gemms=[r.jobs[i]["gemms"] for r in ranks],h2d=[r.jobs[i]["h2d"] for r in ranks],
            vocab_h2d=[r.jobs[i]["vocab_h2d"] for r in ranks])
            for i,j in enumerate(jobs)]
    return dict(passed=True,qualification=False,session=session,rank_count=len(ranks),steps=result["steps"],
                microbatches=len(jobs),decode_widths=widths,ranks=[r.summary() for r in ranks],work=work,
                joint=joint,delivered=delivered,**links)


def verify(directory: Path, spec: dict, *, require_joint=False, required_width=None, expected_math_policy=None):
    """Reject missing, inconsistent or split physical evidence, independent of numeric qualification."""
    try:
        return _verify(Path(directory), spec, require_joint, required_width, expected_math_policy)
    except (StopIteration, KeyError, IndexError, TypeError, AttributeError, OSError, RuntimeError, OverflowError) as error:
        raise ValueError(f"incomplete PP evidence: {error}") from error
