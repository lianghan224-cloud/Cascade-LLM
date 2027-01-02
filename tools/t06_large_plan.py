"""Frozen G3+ 70B controls and independent CPU-only header and budget checks."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math

from . import l40s_large as g3
from .practical_device import require
from .practical_oversize_hf import fixed_request


PREFIX = 16
ARMS = {"stream0": (0, 0), "stream2": (0, 2), "resident0": (PREFIX, 0), "resident2": (PREFIX, 2)}
ACTORS = ("hf", *ARMS)
COUNTS = {"warm_diagnostic": 1, "timed": 2}
THRESHOLDS = dict(top1=0.99, top5=0.98, mean_kl=0.001, min_cosine=0.995,
                  require_bitwise_placement=True, require_identical_delivery=True)
CHUNK = 32 * g3.MIB
HEADS = 64
ROPE = dict(rope_type="llama3", factor=8.0, high_freq_factor=4.0,
            low_freq_factor=1.0, original_max_position_embeddings=8192)
MODEL = dict(model_type="llama", num_hidden_layers=g3.LAYERS, hidden_size=g3.HIDDEN,
             num_attention_heads=HEADS, num_key_value_heads=g3.KV_HEADS,
             intermediate_size=g3.INTERMEDIATE, vocab_size=g3.VOCAB,
             max_position_embeddings=131072, hidden_act="silu", rms_norm_eps=1e-5,
             rope_theta=500000.0, tie_word_embeddings=False)
NAMES = {"qkv": ("self_attn.q", "self_attn.k", "self_attn.v"),
         "o_proj": ("self_attn.o",), "gate_up": ("mlp.gate", "mlp.up"), "down_proj": ("mlp.down",)}


def check_config(config):
    for name, expected in MODEL.items():
        val = config.get(name)
        require(val == expected and (type(val) is type(expected) or
                (type(expected) is float and type(val) is int)), "wrong 70B config: " + name)
    head = config.get("head_dim")
    require(config["torch_dtype"] == "bfloat16" and
            (head is None or type(head) is int and head == g3.HEAD_DIM)
            and config.get("attention_dropout", 0.) == 0.
            and all(config.get(k, False) is False for k in
                    ("attention_bias","mlp_bias","use_sliding_window"))
            and config.get("sliding_window") is None and config.get("partial_rotary_factor",1.) == 1.
            and config.get("rope_scaling") == ROPE, "wrong 70B BF16, full attention or Llama3 RoPE")


def layer_shapes(layer):
    require(type(layer) is int and 0 <= layer < g3.LAYERS, "layer outside 70B")
    h, q, kv, inter = g3.HIDDEN, HEADS*g3.HEAD_DIM, g3.KV_HEADS*g3.HEAD_DIM, g3.INTERMEDIATE
    prefix = f"model.layers.{layer}."
    shapes = [(q,h),(kv,h),(kv,h),(h,q),(inter,h),(inter,h),(h,inter)]
    names = [target for group in NAMES.values() for target in group]
    result = {prefix+name+"_proj.weight": list(shape) for name, shape in zip(names, shapes, strict=True)}
    for key in ("input_layernorm", "post_attention_layernorm"):
        result[prefix+key+".weight"] = [h]
    return result


def shapes():
    result = {"model.embed_tokens.weight":[g3.VOCAB,g3.HIDDEN],
              "lm_head.weight":[g3.VOCAB,g3.HIDDEN]}
    for layer in range(g3.LAYERS):
        result.update(layer_shapes(layer))
    result["model.norm.weight"] = [g3.HIDDEN]
    return result


def units(prefix, stop):
    return {f"layer_{i:04d}.{op}":[f"model.layers.{i}.{name}_proj.weight" for name in names]
            for i in range(prefix,stop) for op,names in NAMES.items()}


def byte_layout():
    """Reconstruct the adapter's host order, slot-local offsets and initial resident arena.

    All 723 BF16 tensors are multiples of 256 bytes. Only the base resident
    tensors use lexicographic order. Prefix matrices follow numerical layer order.
    """
    dims = shapes()
    sizes = {name:2*math.prod(shape) for name,shape in dims.items()}
    def pack(names):
        offsets = {}
        cursor = 0
        for name in names:
            require(cursor%256==0 and name not in offsets,"unaligned or repeated rank tensor")
            offsets[name] = cursor
            cursor += sizes[name]
        return offsets, cursor
    host, total = pack(sizes)
    def pieces(names):
        offsets,_ = pack(names)
        return [[k,"bfloat16",host[k],sizes[k],off] for k,off in offsets.items()]
    base = pieces(sorted(k for k,d in dims.items() if k=="lm_head.weight" or len(d)==1))
    shards = {unit:pieces(names) for unit,names in units(0,g3.LAYERS).items()}
    require(total==g3._expected()["payload_bytes"] and sum(r[3] for r in base)==g3._expected()["resident_payload_bytes"],
            "inconsistent 70B tensor extents")
    return dict(host=host,base=base,shards=shards)


def inspect_shard(header, shape_map, mapping, filename):
    """Require the independent logical dimensions and a contiguous, alias-free payload."""
    md = header.get("__metadata__", {})
    require(type(md) is dict and not (set(md) & shape_map.keys()), "unexpected tied tensor")
    rows = [(k,v) for k,v in header.items() if k != "__metadata__"]
    end = 0
    for name, spec in sorted(rows,key=lambda pair:pair[1]["data_offsets"][0]):
        start, stop = spec["data_offsets"]
        dims = spec["shape"]
        require(mapping.get(name) == filename and spec["dtype"] == "BF16"
                and dims == shape_map.get(name) and all(type(n) is int for n in dims)
                and type(start) is type(stop) is int and start == end
                and stop-start == 2*math.prod(dims), "70B shard binding or BF16 layout: " + name)
        end = stop
    require(rows and len(rows)==sum(f==filename for f in mapping.values()), "missing tensor in " + filename)
    return len(rows), end


def headers(root):
    config = g3._load(root/"config.json")
    check_config(config)
    expected, mapping = shapes(), g3._load(root/g3.INDEX)["weight_map"]
    require(mapping.keys()==expected.keys() and set(mapping.values())==g3.SHARDS, "wrong 70B tensor inventory")
    files = []
    for filename in sorted(g3.SHARDS):
        path = root/filename
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8),"little")
            require(0<n<=64*g3.MIB, "invalid safetensors header")
            raw = f.read(n)
        count, size = inspect_shard(json.loads(raw,object_pairs_hook=g3._unique),expected,mapping,filename)
        require(len(raw)==n and size+n+8==path.stat().st_size, "truncated or trailing safetensors data")
        files.append(dict(name=filename,header_sha256=sha256(raw).hexdigest(),tensors=count,payload_bytes=size))
    total = sum(row["payload_bytes"] for row in files)
    require(total == g3._expected()["payload_bytes"], "wrong 70B byte total")
    return dict(files=files,bytes=total,tensors=len(expected))


def convert(body, config):
    """Drop only the service-local identifier. Preserve the exact G3 request bytes separately."""
    require(type(body) is dict and set(body)=={"request_id","prompt_tokens","sampling","seed","eos_token_ids"}
            and type(body["request_id"]) is int and body["request_id"]==1
            and type(body["seed"]) is int and body["seed"]==0 and body["eos_token_ids"]==[]
            and body["sampling"]==dict(max_new_tokens=g3.OUTPUT,temperature=0,top_k=1),
            "G3+ requires the unchanged G3 request")
    converted = [{k:v for k,v in body.items() if k!="request_id"}]
    ids, count = fixed_request(converted, config, g3.NATIVE["max_context"])
    require(len(ids)==g3.INPUT and count==g3.OUTPUT, "wrong G3+ input or output count")
    return converted


def controls(arm):
    prefix, depth = ARMS[arm]
    limits = dict(g3.LIMITS, prefetch_depth=depth, gpu_weight_budget_mib=36*1024)
    if prefix:
        limits["resident_prefix_layers"] = prefix
    return limits


def expected(arm):
    prefix,depth = ARMS[arm]
    e = g3._expected()
    resident = prefix * sum(e["unit_bytes"].values())
    payload = e["transformer_bytes_per_forward"]-resident
    return dict(prefix=prefix,prefetch_depth=depth,resident_matrix_bytes=resident,
                resident_total_bytes=e["resident_payload_bytes"]+resident,
                resident_commands=2*g3.LAYERS+2+7*prefix,streamed_units=4*(g3.LAYERS-prefix),
                streamed_transformer_bytes=payload,prefill_h2d_bytes=e["prefill_h2d_bytes"]-resident,
                decode_h2d_bytes=e["decode_h2d_bytes"]-resident,
                request_h2d_bytes=e["total_request_h2d_bytes"]-resident*g3.OUTPUT,
                saved_h2d_per_step_bytes=resident,slot_bytes=max(e["unit_bytes"].values()))


def placement(arm):
    e = expected(arm)
    n, size = e["prefix"], e["resident_matrix_bytes"]
    return dict(strategy="prefix_complete_layers" if n else "rank_streamed",
                budget_bytes=size,resident_layer_ids=list(range(n)),resident_unit_ids=list(units(0,n)),
                streamed_unit_ids=list(units(n,g3.LAYERS)),resident_weight_bytes=size,
                streamed_weight_bytes=e["streamed_transformer_bytes"],resident_arena_bytes=e["resident_total_bytes"],
                resident_hit_ratio=n/g3.LAYERS)


def attention_bytes(q):
    # One request, variable prompt reservation and an explicit causal mask.
    s = g3.NATIVE["max_context"]
    width = HEADS*g3.HEAD_DIM
    gathered = 4*s*g3.KV_HEADS*g3.HEAD_DIM
    expanded, output = 4*s*width, 2*q*width
    explicit = gathered+expanded+output+8*(2*s+q)+q*s
    guard = max(256*1024,(explicit+3)//4)
    return explicit+guard+output+expanded+4*(2*s+q)*width+16*HEADS*q*s


def check_budget(b, arm, attention):
    e, limits, base = expected(arm), controls(arm), g3._expected()
    require(type(attention) is int and attention==attention_bytes(g3.INPUT)+g3.NATIVE["workspace_mib"]*g3.MIB
            and all(type(v) is int and v>=0 for v in b.values()),
            "invalid budget or attention bytes")
    host = b["host_pageable_bytes"]+b["host_pinned_bytes"]+b["host_load_temp_bytes"]
    pinned = base["transfer_slots_bytes"]+g3.INPUT*g3.HIDDEN*2
    weight = e["resident_total_bytes"]+base["transfer_slots_bytes"]
    activation = g3.INPUT*(24*g3.HIDDEN+4*g3.INTERMEDIATE+26*g3.VOCAB)
    require(b["host_pageable_bytes"]==base["payload_bytes"] and b["host_load_temp_bytes"]==base["resident_lm_head_bytes"]
            and b["host_pinned_bytes"]==pinned<=limits["pinned_budget_mib"]*g3.MIB
            and b["host_total_bytes"]==host and host+CHUNK<=limits["host_budget_mib"]*g3.MIB,
            "70B host staging, scratch or arena mismatch")
    require(b["gpu_kv_bytes"]==base["kv_bytes"] and b["gpu_workspace_bytes"]==0
            and b["gpu_transfer_slots_bytes"]==base["transfer_slots_bytes"]
            and b["gpu_resident_bytes"]==e["resident_total_bytes"]
            and b["gpu_weight_bytes"]==weight<=limits["gpu_weight_budget_mib"]*g3.MIB
            and b["gpu_activation_bytes"]==activation and b["gpu_total_bytes"]==weight+base["kv_bytes"]
            +b["gpu_activation_bytes"]+limits["safety_margin_mib"]*g3.MIB+attention
            and b["gpu_total_bytes"]<=44*g3.GIB, "70B active GPU reservations or placement mismatch")


def official(root, arm):
    from layer_streaming.entry_manifest import SDPA, service_arguments
    from layer_streaming.kv.cuda_writer import writer_identity
    from .serve_native_varlen_research import main
    limits = controls(arm)
    args = service_arguments(SDPA, root, limits, g3.NATIVE)+["--plan-only"]
    buf = StringIO()
    with redirect_stdout(buf):
        main(args)
    raw = json.loads(buf.getvalue(),object_pairs_hook=g3._unique)
    native = raw["native_phased_decode"]
    rank, = raw["ranks"]
    require(raw["mode"]=="single" and raw["device"]=="cuda" and raw["lm_head"]=="resident"
            and raw["weight_mode"]=="pinned_staging" and raw["host_arena"]=="pageable"
            and raw["model_compatibility"]["structural"]["status"]=="headers_valid"
            and raw["checkpoint"]==str(root) and raw["slots"]==2
            and raw["prefetch_depth"]==ARMS[arm][1] and raw["safety_margin_mib"]==limits["safety_margin_mib"]
            and all(raw["kv"][k]==limits[k] for k in ("page_size","page_count"))
            and all(raw["scheduler"][k]==limits[k] for k in ("max_queued","max_active","max_batch_size","prefill_chunk_tokens"))
            and raw["scheduler"]["top_k"]==1 and rank["layers"]==[0,g3.LAYERS]
            and rank["kv_layers"]==list(range(g3.LAYERS)) and rank["kv_capacity_bytes"]==g3._expected()["kv_bytes"]
            and rank["host_weight_bytes"]==g3._expected()["payload_bytes"]
            and native["planned_writer"]==writer_identity(g3.SM) and native["decode"]==SDPA
            and native["prefill"]=="gather_sdpa_prefill" and native["max_context"]==g3.NATIVE["max_context"]
            and native["phase_separated"] is True and native["fallback"] is False
            and native["execution"].get("attention_mode","requestwise")=="requestwise", "G3+ route drift")
    budget = rank["streaming_budget"]
    attn = native["execution"]["total_reserved_bytes"]
    execution = native["execution"]
    for phase,q in (("prefill",g3.INPUT),("decode",1)):
        row = execution[phase]
        required = attention_bytes(q)
        reserved = required if phase=="prefill" else g3.NATIVE["workspace_mib"]*g3.MIB
        require(row["required_bytes"]==required<=reserved==row["reserved_bytes"]
                and row["max_scheduled_requests"]==row["operator_width_at_max"]
                ==row["operator_calls_per_layer_at_max"]==1 and execution["compact_output"] is True,
                "unexpected 70B Attention workspace, geometry or operator count")
    require(rank["resident_weight_bytes"]==g3._expected()["resident_payload_bytes"]
            and native.get("placement")== (placement(arm) if ARMS[arm][0] else None),
            "70B rank placement or prefix debt differs from explicit request")
    check_budget(budget, arm, attn)
    return dict(args=args, limits=limits, receipt=raw, expected=expected(arm))


def plan(root, pins, *, live):
    from layer_streaming.benchmarking import comparison_fingerprint
    info = g3._catalog(root, g3._pins(g3._load(pins)), live=live)
    inventory = headers(root)
    choices = {arm:official(root,arm) for arm in ARMS}
    budgets = [choice["receipt"]["ranks"][0]["streaming_budget"] for choice in choices.values()]
    require(budgets[0]==budgets[1] and budgets[2]==budgets[3] and
            budgets[2]["gpu_total_bytes"]-budgets[0]["gpu_total_bytes"]==expected("resident0")["resident_matrix_bytes"],
            "prefetch changed reservations or prefix unbudgeted")
    return dict(schema="cascade.t06.large.plan.v1",qualification=False,scope="HEADERS_AND_PLAN_ONLY",
                checkpoint=str(root),pins_sha256=g3._digest(pins),identity=info,
                checkpoint_sha256=comparison_fingerprint(info),headers=inventory,controls=choices,
                thresholds=THRESHOLDS,counts=COUNTS,host_diagnostic_scratch_bytes=CHUNK,
                hf_available_exclusive_min_bytes=5*g3.LIMITS["host_budget_mib"]*g3.MIB//4,
                hf_host_budget_bytes=g3.LIMITS["host_budget_mib"]*g3.MIB,physical_pcie_bytes=None)
