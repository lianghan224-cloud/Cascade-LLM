"""Independent, ordered replay of the Dense R6 physical fusion records.

This module uses no tensor library or product planning functions. G4 separately
binds the records to observed kernels, GEMMs, selected token IDs and numerical
checks. A descriptor alone cannot prove memory aliasing or numerical results.
"""

import ast
import ctypes
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path

from .t05_attention_proof import _integer, _need, _work


_NAMES = ("qkv", "gate_up", "residual_rms", "silu_mul", "rope_kv", "final_head")
_OPTIONS = b"--gpu-architecture=compute_89\0--std=c++14\0--device-as-default-execution-space"
_BF = "torch.bfloat16"


def _same(actual, expected):
    # Live tuple details become JSON arrays on disk. Never coerce a bool or float to int.
    if type(expected) in (tuple, list):
        return (type(actual) in (tuple, list) and len(actual) == len(expected)
                and all(_same(a, b) for a, b in zip(actual, expected)))
    if type(expected) is dict:
        return (type(actual) is dict and actual.keys() == expected.keys()
                and all(_same(actual[k], v) for k, v in expected.items()))
    return type(actual) is type(expected) and actual == expected


@lru_cache(maxsize=None)
def _source(path, name):
    # Read the source distributed in this checkout or wheel, independently of
    # the fingerprint reported by the code under test. Never execute that code.
    file = Path(__file__).resolve().parents[1] / "layer_streaming" / path
    tree = ast.parse(file.read_text(encoding="utf-8"))
    matches = [expr.value for expr in tree.body if isinstance(expr, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == name for t in expr.targets)]
    _need(len(matches) == 1, "ambiguous R6 translation unit")
    return sha256(ast.literal_eval(matches[0]).encode()).hexdigest()


def _rope_identity():
    return dict(name="rope_kv_bf16_sm89", architecture="sm89",
                abi="rope_kv:bf16-rne:split-half:thd-strided:hnd:i32:v1",
                source_sha256=_source("kv/rope_kv_source.py", "ROPE_KV_SOURCE"),
                options_sha256=sha256(_OPTIONS).hexdigest())


def _head_identity():
    options = _OPTIONS + b"\0--include-path={nvidia.cuda_runtime}/include"
    return dict(architecture="sm89", symbols=["cascade_cooperative_rms_head_bf16"],
                source_sha256=_source("fused_head_kernel.py", "HEAD_SOURCE"),
                options_sha256=sha256(options).hexdigest(),
                launch="cuLaunchCooperativeKernel", threads=256)


def _tensor(t, device, dims, dtype=_BF, *, stride=None):
    _need(type(t) is dict and set(t) == {"shape", "stride", "dtype", "device"}
          and type(t["shape"]) is list and _same(t["shape"], dims)
          and t["dtype"] == dtype and t["device"] == device,
          "R6 tensor shape, precision or device mismatch")
    if stride is None:
        stride = [math.prod(dims[i+1:]) for i in range(len(dims))]
    _need(type(t["stride"]) is list and _same(t["stride"], stride), "R6 tensor stride mismatch")


def _transfer_index(step):
    # CPU math unit tests need no transfer ledger. In G4 this ledger is also
    # checked against the independently rebuilt model plan and CUPTI activity.
    if "transfers" not in step:
        return None
    ledger = step["transfers"]
    _need(type(ledger) is dict and type(ledger.get("entries")) is list, "missing R6 transfer ledger")
    index = {}
    for entry in ledger["entries"]:
        _need(type(entry) is dict and type(entry.get("unit")) is str and entry["unit"] not in index
              and type(entry.get("shards")) in (list, tuple), "ambiguous R6 transfer unit")
        index[entry["unit"]] = entry["shards"]
    return index


def _projection(inputs, outputs, detail, name, device, rows, hidden, sizes, transfers, layer):
    members = ("q_proj", "k_proj", "v_proj") if name == "qkv" else ("gate_proj", "up_proj")
    starts = detail.get("storage_offsets")
    _need(type(starts) in (list, tuple) and len(starts) == len(sizes)
          and _integer(starts[0], 0), "missing R6 adjacent projection offsets")
    offsets = [starts[0] + sum(sizes[:i]) * hidden for i in range(len(sizes))]
    _need(_same(detail, dict(operations=members, split_sizes=sizes,
                             storage_offsets=offsets, weight_copy_bytes=0)),
          "R6 copied, discontiguous or wrong projection")
    if transfers is not None:
        shards = transfers.get(f"layer_{layer:04d}.{name}")
        prefix = "self_attn" if name == "qkv" else "mlp"
        _need(shards is not None and len(shards) == len(members),
              "missing physical grouped projection transfer")
        for shard, op, size, offset in zip(shards, members, sizes, offsets):
            # The slot ledger measures bytes. Tensor storage_offset counts BF16 values.
            _need(type(shard) in (tuple, list) and len(shard) == 5
                  and shard[0] == f"model.layers.{layer}.{prefix}.{op}.weight"
                  and _same(shard[3:], (size*hidden*2, offset*2)),
                  "grouped projection does not match the live weight slot")
    _tensor(inputs[0], device, (1, rows, hidden))
    _tensor(inputs[1], device, (sum(sizes), hidden))
    _tensor(outputs[0], device, (1, rows, sum(sizes)))


def _rope(inputs, outputs, detail, device, rows, geometry, sequences, page, joined):
    h, kv, d = geometry
    mirror, stream = detail.get("mirror"), detail.get("stream")
    _need(device == "cuda:0" and type(mirror) is bool and _integer(stream, 0)
          and stream < 2**64 and len(outputs) == 3 + int(mirror) and _integer(page) and page in (16, 32)
          and h + kv <= 65535 and d <= 256 and d % 8 == 0, "invalid RoPE KV launch")
    row = rows * d * 2
    sizes = dict(qkv_bytes=row * (h + 2*kv), rotary_bytes=2*row,
                 positions_bytes=8*rows, slots_bytes=8*rows, query_output_bytes=row*h,
                 key_mirror_bytes=row*kv if mirror else 0)
    sizes["total_bytes"] = sum(sizes.values())
    _need(_same(detail, dict(identity=_rope_identity(), workspace=sizes, stream=stream, mirror=mirror)),
          "RoPE KV source, options or live bytes mismatch")
    for i, (t, heads) in enumerate(zip(inputs[:3], (h, kv, kv))):
        # Qwen normalizes Q and K before the writer. V is the original split.
        packed = (h + 2*kv)*d
        strides = (packed, heads*d) if joined and (i < 2 or rows == 1) else (packed if joined else heads*d,)
        _need(type(t) is dict and type(t.get("stride")) is list and t["stride"]
              and _integer(t["stride"][0]) and t["stride"][0] in strides, "wrong RoPE source row pitch")
        _tensor(t, device, (rows, heads, d), stride=(t["stride"][0], d, 1))
    for t in inputs[3:5]:
        _tensor(t, device, (1, rows, d))
    _tensor(inputs[5], device, (1, rows), "torch.int64")
    for t in inputs[6:]:
        _tensor(t, device, (rows,), "torch.int32")
    _tensor(outputs[0], device, (rows, h, d))
    pool = outputs[1]
    _need(type(pool) is dict and type(pool.get("shape")) is list and pool["shape"]
          and _integer(pool["shape"][0], sum((n+page-1)//page for n in sequences)),
          "RoPE KV pool cannot hold all owners")
    pages = pool["shape"][0]
    _need(pages <= 2**31 and pages*kv*page*d*2 < 2**63, "RoPE KV address overflow")
    for t in outputs[1:3]:
        _tensor(t, device, (pages, kv, page, d))
    if mirror:
        _tensor(outputs[3], device, (rows, kv, d))
    return pages, stream, mirror


def _math(detail, operation, device, nbytes, **extra):
    kernel = "cpu_reference" if device == "cpu" else "cascade_" + operation + "_bf16"
    shared = 0 if device == "cpu" or operation == "silu_mul" else 1024
    _need(_same(detail, dict(kernel=kernel, workspace_bytes=nbytes, shared_bytes=shared, **extra)),
          "R6 arithmetic kernel, precision boundary, site or budget mismatch")


def _selected(step, owners):
    pairs = step.get("selected_rows")
    _need(type(pairs) is list and all(type(p) in (list, tuple) and len(p) == 2
          and _integer(p[0]) and _integer(p[1], 0) for p in pairs), "invalid R6 selected rows")
    selected = [p[0] for p in pairs]
    want = set(selected)
    _need(selected == [r for r in owners if r in want]
          and (all(p[1] == 0 for p in pairs) if step["phase"] == "prefill"
               else selected == owners and all(p[1] > 0 for p in pairs)),
          "R6 selected owner count, order or phase mismatch")
    return len(pairs)


def _rms_inputs(inputs, device, rows, selected, hidden):
    _need(len(inputs) == 3 or len(inputs) == 2 and selected == rows,
          "missing final RMS selection or extra inputs")
    _tensor(inputs[0], device, (1, rows, hidden))
    _tensor(inputs[1], device, (hidden,))
    if len(inputs) == 3:
        _tensor(inputs[2], device, (selected,), "torch.int64")


def _tile(step, storage, hidden, vocab):
    if storage == "resident":
        return vocab
    chunk, slot = step.get("vocab_chunk_rows"), step.get("vocab_slot_bytes")
    mib = step.get("vocab_chunk_mib")
    bpr = 2*hidden
    _need(_integer(chunk) and _integer(slot) and type(mib) in (int, float)
          and 0 < mib < math.inf and chunk <= min(vocab, int(mib*2**20)//bpr)
          and slot >= chunk*bpr, "invalid R6 vocabulary transfer plan")
    budget = (32 if step["phase"] == "decode" else 64)*2**20
    return chunk*max(1, min(slot, budget)//(bpr*chunk))


def _head(take, step, storage, device, rows, selected, hidden, vocab, eps):
    if not selected:
        return
    if device == "cpu":
        ins, outs, detail = take("final_head", "gather_rms", None, (2, 3), (1,))
        _rms_inputs(ins, device, rows, selected, hidden)
        _tensor(outs[0], device, (1, selected, hidden))
        _math(detail, "gather_rms", device, selected*hidden*2, epsilon=eps)
    tile = _tile(step, storage, hidden, vocab)
    for start in range(0, vocab, tile):
        end = min(vocab, start + tile)
        expected = dict(storage=storage, vocab_start=start, vocab_end=end)
        if device == "cuda:0" and start == 0:
            ins, outs, detail = take("final_head", "norm_projection", None, (3, 4), (2,))
            _rms_inputs(ins[:-1], device, rows, selected, hidden)
            _tensor(outs[0], device, (1, selected, hidden))
            expected.update(epsilon=eps, identity=_head_identity(), workspace_bytes=selected*hidden*2)
        else:
            ins, outs, detail = take("final_head", "linear", None, (2,), (1,))
            _tensor(ins[0], device, (selected, hidden))
        _tensor(ins[-1], device, (end - start, hidden))
        _tensor(outs[-1], device, (selected, end - start))
        _need(_same(detail, expected), "R6 final projection identity, RMS or tile mismatch")


def verify_step(step, names, *, layers, geometry, hidden, intermediate, vocab, storage, device="cuda:0",
                project_all=False):
    """Return physical counts by selected name, or reject any unaccounted call."""
    _need(type(names) in (tuple, list, set, frozenset) and all(type(n) is str and n in _NAMES for n in names)
          and len(set(names)) == len(names), "invalid R6 selection")
    _need(type(step) is dict and type(step.get("fusions")) is list, "missing R6 stream")
    events = step["fusions"]
    if not names:
        _need(not events, "R6 call in the unfused control")
        return {}
    _need(device in ("cpu", "cuda:0") and storage in ("resident", "streamed")
          and all(_integer(v) for v in (layers, hidden, intermediate, vocab))
          and step.get("mode", "packed_live_rows") == "packed_live_rows", "invalid R6 geometry or mode")
    owners, lengths, sequences = _work(step, geometry)
    rows = sum(lengths)
    h, kv, d = geometry
    m = _selected(step, owners)
    if project_all:
        m = rows
    eps = step.get("rms_norm_eps")
    _need(rows < 2**31 and max(hidden, intermediate) < 2**30 and type(eps) in (float, int)
          and 0 < eps <= 3.403e38 and 0 < ctypes.c_float(eps).value < math.inf,
          "unsupported R6 kernel dimensions or RMS epsilon")
    counts = {n: 0 for n in _NAMES if n in names}
    cursor = 0

    def take(name, operation, layer, arities, results):
        nonlocal cursor
        _need(cursor < len(events), f"missing R6 {name} at layer {layer}")
        rec = events[cursor]
        cursor += 1
        precision = "bf16" if operation in ("linear", "rope_kv_bf16_sm89") else "fp32_bf16_round"
        _need(type(rec) is dict and set(rec) == {"name", "operation", "layer", "precision",
                                                "inputs", "outputs", "detail"}
              and rec["name"] == name and rec["operation"] == operation and _same(rec["layer"], layer)
              and rec["precision"] == precision and type(rec["detail"]) is dict
              and type(rec["inputs"]) is list and len(rec["inputs"]) in arities
              and type(rec["outputs"]) is list and len(rec["outputs"]) in results,
              f"wrong R6 call, order or precision for {name} at layer {layer}")
        counts[name] += 1
        return rec["inputs"], rec["outputs"], rec["detail"]

    def rms(layer, site):
        ins, outs, detail = take("residual_rms", "residual_rms", layer, (3,), (2,))
        for tensor in ins[:2] + outs:
            _tensor(tensor, device, (1, rows, hidden))
        _tensor(ins[2], device, (hidden,))
        _math(detail, "residual_rms", device, 4*rows*hidden, site=site, epsilon=eps)

    transfers = _transfer_index(step)
    binding = None
    for layer in range(layers):
        if "qkv" in counts:
            _projection(*take("qkv", "linear", layer, (2,), (1,)),
                        "qkv", device, rows, hidden, (h*d, kv*d, kv*d), transfers, layer)
        if "rope_kv" in counts:
            current = _rope(*take("rope_kv", "rope_kv_bf16_sm89", layer, (8,), (3, 4)),
                            device, rows, geometry, sequences, step.get("page_size"), "qkv" in counts)
            _need(binding is None or binding == current, "RoPE KV pool, stream or mirror changed")
            binding = current
        if "residual_rms" in counts:
            rms(layer, "post_attention")
        if "gate_up" in counts:
            _projection(*take("gate_up", "linear", layer, (2,), (1,)),
                        "gate_up", device, rows, hidden, (intermediate, intermediate), transfers, layer)
        if "silu_mul" in counts:
            ins, outs, detail = take("silu_mul", "silu_mul", layer, (2,), (1,))
            width = intermediate * (2 if "gate_up" in counts else 1)
            for t in ins:
                _tensor(t, device, (1, rows, intermediate), stride=(rows*width, width, 1))
            _tensor(outs[0], device, (1, rows, intermediate))
            _math(detail, "silu_mul", device, 2*rows*intermediate)
        if "residual_rms" in counts and layer + 1 < layers:
            rms(layer, "next_input")
    if "final_head" in counts:
        _head(take, step, storage, device, rows, m, hidden, vocab, eps)
    _need(cursor == len(events), "unaccounted R6 call")
    return counts
