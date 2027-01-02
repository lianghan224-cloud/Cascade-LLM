"""Independent verifier for the two frozen SM89 BF16 service profiles.

This module reads local config, index and every physical safetensors header.
It does not import the executor or infer dimensions or tiles from a capture.
Payload SHA256 verification remains the deployment gate's responsibility.
The synthetic entry point is for explicit, in-memory test fixtures only.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re


_MIB = 1 << 20
_NAMES = ("qkv", "gate_up", "residual_rms", "silu_mul", "rope_kv", "final_head")
_ROLES = ("g4", "teacher", "teacher-ordinary", "free", "free-ordinary", "serial", "serial2")
_GROUPS = (("qkv", ("q_proj", "k_proj", "v_proj")), ("o_proj", ("o_proj",)),
           ("gate_up", ("gate_proj", "up_proj")), ("down_proj", ("down_proj",)))


def _need(check, message):
    if not check:
        raise ValueError(message)


def _int(value, low=1):
    return type(value) is int and value >= low


def _same(a, b):
    if type(b) in (tuple, list):
        return (type(a) in (tuple, list) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b)))
    if type(b) is dict:
        return type(a) is dict and a.keys() == b.keys() and all(_same(a[k], v) for k, v in b.items())
    return type(a) is type(b) and a == b


def _fields(observed, expected, scope):
    for key, value in expected.items():
        _need(type(observed) is dict and key in observed and _same(observed[key], value),
              f"{scope} disagrees with independent {key}")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return sha256(_json(value)).hexdigest()


def _parse(raw):
    def pairs(items):
        obj = dict(items)
        _need(len(items) == len(obj), "duplicate JSON key in model metadata")
        return obj

    def invalid(_):
        raise ValueError("non-finite JSON in model metadata")

    result = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
    _need(type(result) is dict, "invalid model metadata")
    return result


@dataclass(frozen=True)
class _Model:
    family: str
    layers: int
    geometry: tuple
    hidden: int
    intermediate: int
    vocab: int
    storage: str
    checkpoint: str
    config: str
    index: str
    sizes: tuple


# Pinned independently of the report, model path and service budget receipt.
_MODELS = (
    _Model("llama", 32, (32, 8, 128), 4096, 14336, 128256, "resident",
           "8ebaa174cce6f6ba2c491563f95f49ecb62ed6c72e6242ad0513e99fed04c1a3",
           "29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e",
           "146776fce3f6db1103aa6f249e65ee5544c5923ce6f971b092eee79aa6e5d37b",
           (4976698672, 4999802720, 4915916176, 1168138808)),
    _Model("qwen", 36, (32, 8, 128), 4096, 12288, 151936, "streamed",
           "b225467840bf0eafe9d81a2a49c61b8239b2444a8f273ff03a066dc2d2cf092a",
           "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
           "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc",
           (3996250744, 3993160032, 3959604768, 3187841392, 1244659840)),
)

# Header pins use the eight-byte little-endian length and the full header,
# including alignment. This also fixes order of equal-sized physical tensors.
_HEADER_DIGESTS = {
    "llama": (
        "a6239c5b959b8f0e8b9609c03dc5ebbae46f7ce4339076a85a4ef66c174c8093",
        "f4db7a10daf383d475531196c3fb505b862117e664ae01ad4c42d2ea18dfa10b",
        "e0f90da0d6a4b5f5eecd40afee2378a5e3afc6673f0e572725259d6f26c8ab24",
        "357de072302ff1c3137326f97807689b58e0e3d42a2c7d50d390896548b8ec0f",
    ),
    "qwen": (
        "ed346f107488641acd6f53d38806d2781333953d011dfe0dc94f428694e30ced",
        "2c44d0fa7849265ae98de8ecb61d2ddb3535b50a9828a26276ab2b90f87972b3",
        "3f86da86dba4b3a4896323c3f1f660682ef93e0ed966e5ce72a23bae056f16a9",
        "f6affbde08a5eca2233a6f23b9a3e3ed60e8d985f04c7e962501589304708b83",
        "2358f01593ffc5065e2d8ed4d3c0d7edacb36168aca59ac9bba27b226499ede2",
    ),
}

# SHA256 of canonical [entry without the relocatable checkpoint path, case].
# Compute, attention, fusion and prefetch controls are checked separately.
_CASES = {
    ("llama", "dynamic"): "36bc04d379079daecb8c3102528c3cb6508429707ebc5a2aa3c2696ddec966ec",
    ("llama", "fresh"): "2b7bffa3ae8411276f27c81185aa00692516c663666b6742f929c62ad2ffd041",
    ("llama", "holdout"): "27f0d0aef71264b122a768161025d22f6517120df36042b0629bda5dd782236f",
    ("llama", "long1024"): "029cb4e39e7f406b67639046248909af4127f2e1b7e681a72d4eb889ab557518",
    ("llama", "long2048"): "70ead153f7ef6ff12afca774e1e607fc4396753e9f079aa247c3d3c7d7c0284e",
    ("llama", "long512"): "0c3f5012c7b918a717325f4d0da648296fdd5c6e88f94bae0a7a77e30e407503",
    ("llama", "p128"): "0275a3bf31573d27ddb645b624ec58c64a393069ef856bc9dcc099364c292914",
    ("llama", "primary"): "818076d06fa46d6061aab91198af33cf3400bf2a6927a1670bd61f8d5397b4c9",
    ("llama", "whole"): "60ddfca4b81327b658193ae3c90d90b376a2abe7e3d6811f1b846a50f213c8db",
    ("qwen", "dynamic"): "40d7cd5b0fd17c6545e2d3df710b5418c22cd21559dc9b791d64195dd5b4033f",
    ("qwen", "fresh"): "9c88a0c63fa5fccd94ba121fec24797e57621d07997bca856fd6c3eb22f1cad3",
    ("qwen", "holdout"): "09a068863f9f65b9c1377026b7f3a2035212dd08236ca3d7e3b54b70dc7e4c1e",
    ("qwen", "long1024"): "61633c7395a75f0d5f289aceb00de9ce1fdb7c72c13c34a6536977598956104b",
    ("qwen", "long2048"): "3bf8bb622a5f26ed04f86e3798007983cdf3982e51a2231da7d842ba6fa9665e",
    ("qwen", "long512"): "19ddad02c042a6093b319bc557f582dad91245df8e054a5332a7316f9e75b36c",
    ("qwen", "p128"): "1070cd7b9413d374b699582e88235cacb671d071f6d84ac4cbb13553f956f6bb",
    ("qwen", "primary"): "7e45e0375860f6d63d3094c7d41ed30bb87383675bb1c1e7ba027539a6ec9f3a",
    ("qwen", "whole"): "358f747462718c549952a239c34d6797b83c19a4b0444f8d100d4b081fdcc712",
}


def _projections(h, i, geometry, fusions):
    q, kv, d = geometry
    out = (("qkv", (q + 2 * kv) * d, h),) if "qkv" in fusions else (
        ("q_proj", q * d, h), ("k_proj", kv * d, h), ("v_proj", kv * d, h))
    out += (("o_proj", h, q * d),)
    out += (("gate_up", 2 * i, h),) if "gate_up" in fusions else (
        ("gate_proj", i, h), ("up_proj", i, h))
    return out + (("down_proj", h, i),)


def _weight(layer, op):
    bank = "mlp" if op in ("gate_proj", "up_proj", "down_proj") else "self_attn"
    return f"model.layers.{layer}.{bank}.{op}.weight"


def _weights(model):
    """Host region order and all physical BF16 tensors, including non-GEMM weights."""
    h, v = model.hidden, model.vocab
    weights = {"model.embed_tokens.weight": (v, h), "lm_head.weight": (v, h)}
    for layer in range(model.layers):
        for op, n, k in _projections(h, model.intermediate, model.geometry, ()):
            weights[_weight(layer, op)] = (n, k)
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[f"model.layers.{layer}.{norm}.weight"] = (h,)
    weights["model.norm.weight"] = (h,)
    if model.family == "qwen":
        for layer in range(model.layers):
            for norm in ("q_norm", "k_norm"):
                weights[_weight(layer, norm)] = (model.geometry[2],)
    return weights


def _pinned_metadata(path, digest):
    _need(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 16 * _MIB,
          "missing or invalid model metadata")
    raw = path.read_bytes()
    _need(sha256(raw).hexdigest() == digest, "changed pinned " + path.name)
    return _parse(raw)


def _read_headers(root, model, weights):
    """Read metadata only. Offsets are bytes relative to each shard's data section."""
    _need(root.is_dir() and not root.is_symlink(), "missing or linked checkpoint directory")
    config = _pinned_metadata(root / "config.json", model.config)
    h, kv, d = model.geometry
    _fields(config, dict(model_type="qwen3" if model.family == "qwen" else "llama",
                         num_hidden_layers=model.layers, hidden_size=model.hidden,
                         intermediate_size=model.intermediate, vocab_size=model.vocab,
                         num_attention_heads=h, num_key_value_heads=kv,
                         tie_word_embeddings=False, torch_dtype="bfloat16"), "config")
    _need(_same(config.get("head_dim", model.hidden // h), d), "model head dimension")
    index = _pinned_metadata(root / "model.safetensors.index.json", model.index)
    mapping = index["weight_map"]
    sizes = {f"model-{i:05d}-of-{len(model.sizes):05d}.safetensors": size
             for i, size in enumerate(model.sizes, 1)}
    _need(type(mapping) is dict and mapping.keys() == weights.keys()
          and set(mapping.values()) == sizes.keys()
          and {p.name for p in root.glob("*.safetensors")} == sizes.keys(),
          "shard roster disagrees with pinned weight index")
    _fields(index["metadata"], dict(total_size=sum(2 * math.prod(s) for s in weights.values())), "index")
    headers = []
    for name, size in sizes.items():
        path = root / name
        _need(path.is_file() and not path.is_symlink() and path.stat().st_size == size,
              "missing, linked or truncated weight shard")
        with path.open("rb") as stream:
            prefix = stream.read(8)
            length = int.from_bytes(prefix, "little")
            _need(len(prefix) == 8 and 0 < length <= 16 * _MIB and not length % 8
                  and length + 8 < size, "invalid safetensors header length")
            raw = stream.read(length)
        _need(len(raw) == length and raw.startswith(b"{"), "truncated safetensors header")
        header = _parse(raw)
        metadata = header.pop("__metadata__", {})
        _need(type(metadata) is dict and all(type(v) is str for v in metadata.values())
              and header.keys() == {k for k in weights if mapping[k] == name},
              "unindexed, absent or misplaced tensor")
        spans = []
        for key, value in header.items():
            shape = weights[key]
            _fields(value, dict(shape=shape, dtype="BF16"), key)
            a, b = value["data_offsets"]
            _need(type(value["data_offsets"]) is list and _int(a, 0) and _int(b)
                  and b - a == 2 * math.prod(shape), "wrong BF16 byte extent")
            spans.append((a, b))
        end = 0
        for start, stop in sorted(spans):
            _need(start == end, "overlap or gap in physical weight data")
            end = stop
        _need(end + length + 8 == size, "unbound shard data")
        headers.append((name, sha256(prefix + raw).hexdigest(), size, len(header)))
    return tuple(headers)


@dataclass(frozen=True)
class _Tick:
    phase: str
    owners: tuple
    lengths: tuple
    outputs: tuple
    starts: tuple = ()
    selected: tuple = ()
    tokens: tuple = ()


@dataclass(frozen=True)
class _Plan:
    role: str
    layers: int
    geometry: tuple
    hidden: int
    intermediate: int
    vocab: int
    storage: str
    mode: str
    steps: tuple
    chunk_rows: int | None
    slot_bytes: int | None
    device: str
    fusions: tuple
    attention: str
    slots: int = 0
    units: tuple = ()
    budget: tuple = ()
    model: _Model | None = None
    headers: tuple = ()
    input_digest: str = ""
    page_size: int | None = None
    vocab_chunk_mib: int | None = None
    prefetch_depth: int = 2
    precision_sha256: str | None = None
    rms_norm_eps: float | None = None


def _validate_plan(p):
    _need(p.mode in ("requestwise", "packed_live_rows") and p.storage in ("resident", "streamed")
          and p.attention in ("requestwise", "bucketed_sdpa")
          and p.fusions == tuple(k for k in _NAMES if k in p.fusions)
          and (not p.fusions or (p.mode == "packed_live_rows" and p.attention == "bucketed_sdpa"))
          and len(p.geometry) == 3 and p.device in ("cpu", "cuda:0")
          and all(_int(x) for x in (p.layers, p.hidden, p.intermediate, p.vocab, *p.geometry))
          and p.geometry[0] % p.geometry[1] == 0 and p.steps, "invalid independent GEMM plan")
    if p.storage == "streamed":
        _need(_int(p.chunk_rows) and _int(p.slot_bytes) and p.chunk_rows <= p.vocab
              and 2 * p.chunk_rows * p.hidden <= p.slot_bytes, "invalid vocabulary slot")
    for t in p.steps:
        _need(t.phase in ("prefill", "decode") and len(set(t.owners)) == len(t.owners) > 0
              and len(t.owners) == len(t.lengths) == len(t.outputs)
              and all(_int(x, 0) for x in t.owners)
              and all(_int(q) and (q == 1 or t.phase == "prefill")
                      and _int(o, 0) and o in (0, 1, q) for q, o in zip(t.lengths, t.outputs)),
              "invalid independent projection rows")
    return p


def synthetic_plan(*, layers, geometry, hidden, intermediate, vocab, storage, mode, steps,
                   chunk_rows=None, slot_bytes=None, device="cpu", fusions=(), attention=None):
    """Construct an explicit fixture oracle. No production caller uses this function."""
    ticks = tuple(_Tick(phase, tuple(ids), tuple(q), tuple(out)) for phase, ids, q, out in steps)
    return _validate_plan(_Plan("synthetic", layers, tuple(geometry), hidden, intermediate, vocab,
                                storage, mode, ticks, chunk_rows, slot_bytes, device, tuple(fusions),
                                attention or ("bucketed_sdpa" if fusions else "requestwise")))


def _schedule(case, role):
    """Independent FIFO admission, phase selection, rotation and output selection."""
    limits = case["limits"]
    serial = role in ("serial", "serial2")
    selected_only = role == "g4" or role.endswith("-ordinary")
    requests = {i: r for i, r in enumerate(case["requests"], 1)}
    end = {i: len(r["prompt_ids"]) + len(r["forced_ids"]) for i, r in requests.items()}
    prompt = {i: len(r["prompt_ids"]) for i, r in requests.items()}
    pages = {i: length // limits["page_size"] + 1 for i, length in end.items()}
    cursor = dict.fromkeys(requests, 0)
    queue, live, ticks = [], [], []
    submitted = set()
    streak = 0
    while live or queue or len(submitted) < len(requests):
        tick = len(ticks)
        if serial:
            if not live:
                queue.append(len(submitted) + 1)
                submitted.add(queue[-1])
        else:
            for owner, r in requests.items():
                if r.get("admit_tick", 0) == tick:
                    queue.append(owner)
                    submitted.add(owner)
                if r.get("cancel_tick") == tick:
                    _need(owner in live, "cancellation outside admission")
                    live.remove(owner)
        while (queue and len(live) < limits["max_active"]
               and pages[queue[0]] + sum(pages[i] for i in live) <= limits["page_count"]):
            live.append(queue.pop(0))
        _need(live and tick <= sum(end.values()), "impossible frozen schedule")
        prefill = [i for i in live if cursor[i] < prompt[i]]
        decode = [i for i in live if cursor[i] >= prompt[i]]
        is_prompt = bool(prefill and (not decode or streak < 2))
        streak = streak + 1 if is_prompt else 0
        phase = "prefill" if is_prompt else "decode"
        owners = tuple((prefill if is_prompt else decode)[:limits["max_batch_requests"]])
        remaining = limits["max_batch_tokens"]
        starts, lengths, outputs, selected, tokens = [], [], [], [], []
        for j, owner in enumerate(owners):
            start = cursor[owner]
            length = (min(prompt[owner] - start, limits["prefill_chunk_tokens"],
                          remaining - len(owners) + j + 1) if is_prompt else 1)
            stop = start + length
            _need(0 < length <= remaining and stop <= end[owner], "invalid frozen prefix")
            remaining -= length
            starts.append(start)
            lengths.append(length)
            outputs.append(int(stop >= prompt[owner]) if selected_only else length)
            if stop >= prompt[owner]:
                selected.append((owner, stop - prompt[owner]))
            req = requests[owner]
            tokens.append(tuple((req["prompt_ids"] + req["forced_ids"])[start:stop]))
            cursor[owner] = stop
            live.remove(owner)
            if stop < end[owner]:
                live.append(owner)
        ticks.append(_Tick(phase, owners, tuple(lengths), tuple(outputs), tuple(starts),
                           tuple(selected), tuple(tokens)))
    return tuple(ticks)


def _tile(storage, hidden, vocab, chunk, slot, phase):
    if storage == "resident":
        return vocab
    target = (64 if phase == "prefill" else 32) * _MIB
    return chunk * max(1, min(target, slot) // (chunk * 2 * hidden))


def _tiles(plan, phase):
    width = _tile(plan.storage, plan.hidden, plan.vocab, plan.chunk_rows, plan.slot_bytes, phase)
    return tuple((start, min(plan.vocab - start, width)) for start in range(0, plan.vocab, width))


def _attention_reserve(model, controls, native):
    """Recompute the phase guard and reference software reservation in bytes."""
    h, kv, d = model.geometry
    b, page = controls["max_batch_size"], controls["page_size"]
    q, total = controls["prefill_chunk_tokens"], native["prefill_batch_tokens"]
    s = native["max_context"]
    decode = native["workspace_mib"] * _MIB
    if native.get("attention_mode") == "bucketed_sdpa":
        m, n = b * q, b * s
        pages = b * ((s + page - 1) // page)
        idx = 192 * b + 48 + 48 * total + 120 * pages + 73 * n + 8 * kv + 16 * n * kv + 48 * m
        live = idx + 4 * d * (n * (h + kv) + h * (total + 3 * m))
        live += 64 * m * ((s + 7) // 8) + 512 * h * b * ((q + 127) // 128)
        extra = 0
    else:
        live = 4 * s * d * (h + kv) + 2 * total * h * d + 8 * (2 * s + q) + q * s
        extra = 2 * total * h * d + 4 * s * h * d + 4 * (2 * s + q) * h * d + 16 * h * q * s
    return decode + live + max(256 << 10, (live + 3) // 4) + extra


def _placement(model, weights, controls, native, mode):
    sizes = {k: 2 * math.prod(shape) for k, shape in weights.items()}
    offsets, host = {}, 0
    for name, size in sizes.items():
        host = (host + 255) // 256 * 256
        offsets[name] = host
        host += size
    units = []
    largest = 0
    for layer in range(model.layers):
        for group, ops in _GROUPS:
            shards = []
            cursor = 0
            for op in ops:
                key = _weight(layer, op)
                _need(cursor % 256 == 0 and sizes[key] % 256 == 0, "unaligned projection")
                shards.append((key, "bfloat16", offsets[key], sizes[key], cursor))
                cursor += sizes[key]
            units.append((f"layer_{layer:04d}.{group}", tuple(shards)))
            largest = max(largest, cursor)
    h, kv, d = model.geometry
    width = model.hidden
    slots, total = controls["slots"], native["prefill_batch_tokens"]
    chunk = min(model.vocab, controls["vocab_chunk_mib"] * _MIB // (2 * width))
    streamed = model.storage == "streamed"
    staged = 2 * width * chunk if streamed else 0
    slot = max(largest, staged)
    tile = _tile(model.storage, width, model.vocab, chunk, slot, "prefill")
    host = (host + 255) // 256 * 256
    pinned = slots * (slot + staged) + 2 * total * width
    load = max(sizes.values())
    resident = sum(size for key, size in sizes.items() if len(weights[key]) == 1)
    if not streamed:
        resident += sizes["lm_head.weight"]
    gpu_weights = resident + slots * slot
    cache = 4 * model.layers * controls["page_size"] * controls["page_count"] * kv * d
    activations = total * (8 * width + 16 * max(width, h*d, kv*d) + 4 * model.vocab + 22 * tile)
    if mode == "requestwise":
        activations += 4 * total * max(width, model.intermediate)
    guard = controls["safety_margin_mib"] * _MIB + _attention_reserve(model, controls, native)
    budget = dict(host_pageable_bytes=host, host_pinned_bytes=pinned, host_load_temp_bytes=load,
                  host_total_bytes=host + pinned + load, gpu_resident_bytes=resident,
                  gpu_transfer_slots_bytes=slots * slot, gpu_workspace_bytes=0,
                  gpu_weight_bytes=gpu_weights, gpu_kv_bytes=cache, gpu_activation_bytes=activations,
                  gpu_total_bytes=gpu_weights + cache + activations + guard)
    depth = controls["prefetch_depth"]
    _need(type(depth) is int and depth in (0, 2) and depth <= slots
          and _int(slots) and _same(controls.get("resident_prefix_layers", 0), 0)
          and pinned <= controls["pinned_budget_mib"] * _MIB
          and host + pinned + load <= controls["host_budget_mib"] * _MIB
          and gpu_weights <= controls["gpu_weight_budget_mib"] * _MIB, "independent weight budget exceeded")
    return tuple(units), chunk, slot, budget


def plan_for_case(entry, case, *, role, mode=None, fusions=None, budget=None):
    """Build the verifier's trusted plan *without* looking at the observed document."""
    try:
        _need(role in _ROLES and type(entry) is dict and type(case) is dict,
              "unsupported GEMM case or role")
        model = next((m for m in _MODELS if m.checkpoint == entry["checkpoint_sha256"]), None)
        _need(model is not None, "unrecognized checkpoint pin")
        controls, native = entry["limits"], entry["native"]
        portable = dict(entry, native=dict(native), limits=dict(controls))
        root = Path(portable.pop("checkpoint"))
        attention = portable["native"].pop("attention_mode", "requestwise")
        _need(role != "g4" or case["case_id"] == "p128", "ineligible GEMM plan for this role")
        from .t07_selection import ARMS, KEYS, select, selection
        explicit = bool(KEYS.intersection(native))
        override = mode is not None
        precision = native.get("precision_sha256")
        if explicit:
            declared, _, names, _ = selection(entry)
            _need((mode is None or mode == declared) and (fusions is None or _same(fusions, names)),
                  "explicit GEMM selection disagrees with manifest")
            for key in KEYS:
                portable["native"].pop(key)
            mode, fusions = declared, names
        mode = "requestwise" if mode is None else mode
        fusions = () if fusions is None else fusions
        _need(mode in ("requestwise", "packed_live_rows")
              and ("attention_mode" not in native or attention == "bucketed_sdpa")
              and type(fusions) in (tuple, list) and tuple(fusions) == tuple(k for k in _NAMES if k in fusions)
              and (not fusions or (mode, attention) == ("packed_live_rows", "bucketed_sdpa")),
              "unsupported GEMM selection")
        depth = controls.get("prefetch_depth", 2)
        _need(_int(depth, 0) and depth in (0, 2) and _same(controls.get("resident_prefix_layers", 0), 0),
              "unsupported projection prefetch or resident placement")
        if "prefetch_depth" in controls:
            portable["limits"]["prefetch_depth"] = 2
        portable["limits"].pop("resident_prefix_layers", None)
        if role != "g4" and not explicit:
            # The descriptor-only API may select a plan before materializing
            # a manifest. Capture and replay supply no override and may only
            # use the original unmodified A entry or an explicit selection.
            if override:
                label = next(k for k, v in ARMS.items() if v == (mode,attention))
                derived = select(portable, label, fusions, depth)
                precision = derived["native"]["precision_sha256"]
            else:
                _need(attention == "requestwise" and depth == 2 and not fusions,
                      "formal compute requires a complete execution selection")
        digest = _digest([portable, case])
        key = (model.family, case["case_id"])
        expected_digest = _CASES.get(key)
        if key not in _CASES:
            from .t07_scenes import _CASES as extensions
            expected_digest = extensions.get(key)
        _need(expected_digest == digest, "case, limits or trajectory differ from the frozen suite")
        weights = _weights(model)
        headers = _read_headers(root, model, weights)
        _need(tuple(h[1] for h in headers) == _HEADER_DIGESTS[model.family],
              "changed safetensors header or physical tensor ordering")
        units, chunk, slot, expected = _placement(model, weights, controls, native, mode)
        if budget is not None:
            _need(_same(budget, expected), "rank budget differs from independent placement")
        epsilon = None
        if fusions:
            epsilon = _pinned_metadata(root / "config.json", model.config)["rms_norm_eps"]
            _need(type(epsilon) is float and 0 < epsilon < math.inf, "unbound normalization epsilon")
        return _validate_plan(_Plan(role, model.layers, model.geometry, model.hidden,
                                    model.intermediate, model.vocab, model.storage, mode,
                                    _schedule(case, role), chunk, slot, "cuda:0", tuple(fusions),
                                    attention, controls["slots"], units, tuple(expected.items()),
                                    model, headers, digest, controls["page_size"],
                                    controls["vocab_chunk_mib"], depth, precision, epsilon))
    except (OSError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("missing or malformed pinned GEMM inputs") from exc


def plan_receipt(plan):
    """Portable replay record. Never accepted as a substitute for a local plan."""
    _need(type(plan) is _Plan, "independent GEMM plan required")
    p = plan
    data = dict(schema="cascade.t06.gemm-plan.v1", role=p.role, input_sha256=p.input_digest,
                mode=p.mode, attention=p.attention, fusions=p.fusions, device=p.device,
                layers=p.layers, geometry=p.geometry, hidden=p.hidden, intermediate=p.intermediate,
                vocab=p.vocab, storage=p.storage, chunk_rows=p.chunk_rows, slots=p.slots,
                slot_bytes=p.slot_bytes, page_size=p.page_size, vocab_chunk_mib=p.vocab_chunk_mib,
                budget=dict(p.budget), transfer_layout_sha256=_digest(p.units),
                projections=_projections(p.hidden, p.intermediate, p.geometry, p.fusions),
                tiles={phase: _tiles(p, phase) for phase in ("prefill", "decode")},
                steps=[dict(phase=t.phase, owners=t.owners, q_lengths=t.lengths,
                            outputs=t.outputs, starts=t.starts, selected=t.selected) for t in p.steps])
    if p.model is not None:
        data.update(checkpoint_sha256=p.model.checkpoint, config_sha256=p.model.config,
                    index_sha256=p.model.index, shard_headers=p.headers)
        if p.precision_sha256 is not None or p.prefetch_depth != 2:
            data.update(prefetch_depth=p.prefetch_depth, resident_prefix_layers=0,
                        precision_sha256=p.precision_sha256)
        if p.rms_norm_eps is not None:
            data.update(rms_norm_eps=p.rms_norm_eps)
    return json.loads(_json(data))


def _groups(p, t, head):
    rows = tuple((owner, q) for owner, q in zip(t.owners, t.outputs if head else t.lengths) if q)
    if p.mode == "packed_live_rows" and rows:
        return (rows,)
    return tuple((row,) for row in rows)


def _transfers(step, tick, plan):
    """Reconcile every logical matrix consumer even for a single fused submission."""
    info = step["transfers"]
    payload = sum(s[3] for _, group in plan.units for s in group)
    _fields(info, dict(device=plan.device, phase=tick.phase, request_ids=tick.owners,
                       starts=tick.starts, store_mode="pinned_staging", resident_units=(),
                       scope="streamed_transformer_units_only", checked_physical_pcie=False,
                       expected_units=len(plan.units), actual_units=len(plan.units),
                       commands=len(plan.units), payload_bytes=payload), "transfer ledger")
    _need(_int(info["store_generation"]) and type(info["runtime_instance"]) is str
          and re.fullmatch(r"[0-9a-f]{32}", info["runtime_instance"])
          and len(info["entries"]) == len(plan.units) and not info.get("resident_entries"),
          "incomplete or unbound transfer generation")
    groups = _groups(plan, tick, False)
    consumers = tuple((tuple(i for i, _ in group), sum(m for _, m in group)) for group in groups)
    copies = []
    # Serial copies reuse slot zero. The two-slot FIFO completes a whole
    # number of rotations because all four groups are streamed on every layer.
    for pos, (entry, (unit, shards)) in enumerate(zip(info["entries"], plan.units, strict=True)):
        size = sum(s[3] for s in shards)
        _fields(entry, dict(unit=unit, shards=shards, commands=1, payload_bytes=size,
                            events=("copy_record", "compute_wait", "compute_record", "coordinator_drained"),
                            consumers={s[0]: consumers for s in shards}), "weight unit " + unit)
        slot = 0 if getattr(plan, "prefetch_depth", 2) == 0 else pos % plan.slots
        _need(_int(entry["slot"], 0) and entry["slot"] == slot and size <= plan.slot_bytes,
              "weight slot outside independent placement")
        copies.append(dict(unit=unit, slot=entry["slot"], commands=1, payload_bytes=size,
                           fragments=[size]))
    if plan.role != "g4":
        _fields(step, dict(weight_copies=copies), "weight copy commands")
    return info["runtime_instance"], info["store_generation"]


def _verify_step(step, tick, index, plan):
    _fields(step, dict(tick=index, phase=tick.phase, owners=tick.owners, q_lengths=tick.lengths),
            "scheduled GEMM step")
    _need(_int(step["thread"]) and _int(step["started_ns"], 0) and _int(step["ended_ns"])
          and step["started_ns"] <= step["ended_ns"], "invalid host work interval")
    actual = tuple((r["owner"], r["shape"]) for r in step["tensors"] if r["name"] == "logits")
    expected = tuple((i, (m, plan.vocab)) for i, m in zip(tick.owners, tick.outputs) if m)
    _need(_same(actual, expected), "wrong logits owner, row count or vocabulary")
    if plan.role == "synthetic":
        return None
    _fields(step, dict(start_positions=tick.starts), "GEMM prefix")
    if plan.role == "g4":
        positions = tuple(tuple(range(s, s + q)) for s, q in zip(tick.starts, tick.lengths))
        _fields(step, dict(selected_rows=tick.selected, submitted=tick.tokens, positions=positions),
                "G4 selected projection")
    elif tick.phase == "prefill" or not plan.role.startswith("free"):
        _fields(step, dict(inputs=tick.tokens), "GEMM trajectory")
    for key, value in (("vocab_chunk_rows", plan.chunk_rows), ("vocab_slot_bytes", plan.slot_bytes),
                       ("page_size", plan.page_size), ("vocab_chunk_mib", plan.vocab_chunk_mib)):
        if key in step:
            _fields(step, {key: value}, "vocabulary transfer")
    return _transfers(step, tick, plan)


def _verify(doc, storage, fusions, p):
    _need(type(p) is _Plan, "missing independent GEMM plan")
    _need((storage is None or storage == p.storage) and tuple(fusions) == p.fusions
          and _same(doc.get("fusion_names", ()), p.fusions), "undeclared GEMM placement or fusion")
    _fields(doc, dict(gemm_schema="cascade.dense.linear.v1", device=p.device, layers=p.layers,
                      geometry=p.geometry, hidden_size=p.hidden, vocab_size=p.vocab), "model")
    if p.role != "synthetic" or "intermediate_size" in doc or "fusion_names" in doc:
        _fields(doc, dict(intermediate_size=p.intermediate), "MLP width")
    if p.role != "synthetic" or "gemm_plan" in doc:
        _fields(doc, dict(gemm_plan=plan_receipt(p)), "independent GEMM plan")
    if p.role not in ("synthetic", "g4"):
        _fields(doc, dict(role=p.role), "projection role")
    if p.precision_sha256 is not None:
        _fields(doc, dict(mode=p.mode, attention_mode=p.attention, fusion_names=p.fusions,
                          prefetch_depth=p.prefetch_depth, precision_sha256=p.precision_sha256,
                          storage=p.storage), "formal projection policy")
    if p.fusions or "attention_mode" in doc:
        _fields(doc, dict(attention_mode=p.attention), "attention variant")
    for key, value in (("storage", p.storage), ("mode", p.mode)):
        if key in doc:
            _fields(doc, {key: value}, "GEMM execution")
    events = [e for e in doc["events"] if e["name"] == "dense_gemm"]
    _need(events and len(doc["steps"]) == len(p.steps), "incomplete GEMM capture")
    cursor = head_calls = 0
    generation = None

    def take(layer, op, rows, n, k, start=None):
        nonlocal cursor
        _need(cursor < len(events), "truncated Dense projection coverage")
        event = events[cursor]
        cursor += 1
        owners, lengths = zip(*rows, strict=True)
        m = sum(lengths)
        head = layer is None
        cooperative = head and start == 0 and "final_head" in p.fusions and p.device == "cuda:0"
        _need(event.get("implementation") == ("cooperative" if cooperative else None),
              "unexpected projection kernel contract")
        prefix = (m,) if head else (1, m)
        _fields(event, dict(tick=index, thread=step["thread"], mode=p.mode, phase=tick.phase,
                            layer=layer, operation=op, device=p.device, dtype="torch.bfloat16",
                            logical_width=len(tick.owners), owner_ids=owners, rows_per_owner=lengths,
                            b=None if head else 1, t=None if head else m, m=m, n=n, k=k,
                            input_shape=(*prefix, k), weight_shape=(n, k), output_shape=(*prefix, n),
                            vocab_start=start, storage=p.storage if head else None),
                f"tick {index}, layer {layer}, {op}, call {cursor}")
        _need(_int(event["host_ns"], 0) and step["started_ns"] <= event["host_ns"] <= step["ended_ns"]
              and (cursor == 1 or events[cursor-2]["tick"] != index
                   or events[cursor-2]["host_ns"] <= event["host_ns"]),
              "out-of-order projection or invalid work interval")

    projections = _projections(p.hidden, p.intermediate, p.geometry, p.fusions)
    for index, (step, tick) in enumerate(zip(doc["steps"], p.steps, strict=True)):
        observed = _verify_step(step, tick, index, p)
        _need(not index or observed == generation, "changed weight store or runtime generation")
        generation = observed
        groups = _groups(p, tick, False)
        for layer in range(p.layers):
            for op, n, k in projections:
                for group in groups:
                    take(layer, op, group, n, k)
        outputs = _groups(p, tick, True)
        if outputs:
            for start, n in _tiles(p, tick.phase):
                for group in outputs:
                    take(None, "lm_head", group, n, p.hidden, start)
                    head_calls += 1
    _need(cursor == len(events), "extra Dense Linear calls")
    return dict(mode=p.mode, transformer_calls=cursor-head_calls, head_calls=head_calls,
                max_owners_per_call=max(len(e["owner_ids"]) for e in events))


def verify(doc, storage=None, *, fusions=(), plan=None):
    try:
        return _verify(doc, storage, fusions, plan)
    except (KeyError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError("missing or malformed Dense GEMM evidence") from exc
