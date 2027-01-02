"""Offline Dense rehearsal. No device discovery, lease, winner or execution."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from .practical_device import require
from .t07_scenes import MODELS, ORDER, ROLES, members
from .t07_selection import ARMS, FUSIONS, POLICY, digest, selection
from .t08_model import _geometry, _object, _required, logical_tensors, prepare
from .t08_plan import controls, partition, residency
from .t08_protocol import PERFORMANCE
from .t08_topology import normalize


def _save(path, obj):
    with path.open("x", encoding="utf8") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def _approved(path, pin):
    value = path.read_bytes()
    require(sha256(value).hexdigest() == pin, "expected approved file SHA-256")
    return _object(value)


def _measure(checkpoint, pin):
    data = prepare(checkpoint)
    require(digest(data) == pin, "unapproved checkpoint")
    return data


def _hex_digest(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _storage(manifest, geometry, names):
    """Check the same physical partition on compact metadata and full T08 manifests."""
    files, records = manifest.get("files"), manifest.get("tensors")
    full = "schema" in manifest
    backing = logical_tensors(manifest)
    require(type(files) is dict and type(records) is dict and set(backing) == set(names)
            and digest(manifest.get("geometry")) == digest(geometry), "wrong tensor set or geometry")
    if full:
        require(manifest["schema"] == "cascade.t08.model.v1" and "index" in manifest,
                "unknown or incomplete T08 manifest")
    by_shard = {}
    ownership = {}
    for key, row in records.items():
        require(type(row) is dict and _hex_digest(row.get("sha256"))
                and type(row.get("offsets")) is list and len(row["offsets"]) == 2
                and all(type(n) is int for n in row["offsets"]), "missing or invalid tensor metadata")
        shard = row.get("shard")
        require(type(shard) is str and shard and "/" not in shard and "\\" not in shard
                and shard not in (".","..") and type(files.get(shard)) is dict,
                "unknown tensor shard")
        by_shard.setdefault(shard, []).append(row["offsets"])
        ownership[key] = shard
    declared = {k for k,v in files.items() if k.endswith(".safetensors") or "header_bytes" in v}
    require(set(by_shard) == declared, "unbound or missing tensor shard")
    total = 0
    for shard, spans in by_shard.items():
        file = files[shard]
        header, length = file.get("header_bytes"), file.get("bytes")
        require(type(header) is type(length) is int and 0 < header < length,
                "invalid shard length")
        if full:
            require(shard.endswith(".safetensors") and _hex_digest(file.get("sha256"))
                    and _hex_digest(file.get("header_sha256")), "invalid physical file identity")
        cursor = 0
        for start, end in sorted(spans):
            require(cursor == start < end, "overlapping or noncontiguous tensor storage")
            cursor = end
        require(cursor + header == length, "unaccounted for shard payload")
        total += cursor
    index = manifest.get("index")
    if index is not None:
        require(type(index) is dict and index.get("weight_map") == ownership
                and type(index.get("metadata",{})) is dict, "wrong index tensor ownership")
        size = index.get("metadata",{}).get("total_size", total)
        require(type(size) is int and size == total, "wrong index payload")
    elif full:
        require(declared == {"model.safetensors"}, "missing sharded checkpoint index")
    if full:
        payload = {name:{k:t[k] for k in ("sha256","shape","dtype")} for name,t in records.items()}
        require(manifest.get("weights_sha256") == digest(payload), "tensor identity mismatch")
    return backing, total


def stages(config, counts, pages, size, *, resident=0, manifest=None):
    """Unpadded BF16 payload by owner; actual file offsets only from a measured manifest."""
    g = _geometry(config)
    n = g["layers"]
    require(type(counts) is list and counts and all(type(v) is int and v > 0 for v in (pages, size)),
            "missing layers, pages or page size")
    partition(n, len(counts), counts)
    selected, _ = residency(n, resident)
    shapes = dict(_required(g))
    embedding, head = "model.embed_tokens.weight", "lm_head.weight"
    aliases = {head:embedding} if g["tied"] else {}
    if manifest is not None:
        require(digest(config) == digest(manifest["config"]) and manifest["aliases"] == aliases,
                "changed physical ownership")
        backing, payload = _storage(manifest, g, shapes)
    records = {}
    layers = [[] for _ in range(n)]
    for name, shape in shapes.items():
        tensor = dict(shape=shape, bytes=math.prod(shape)*2)
        if manifest is not None:
            entry = backing[name]
            shard = entry["shard"]
            file = manifest["files"][shard]
            begin, end = entry["offsets"]
            header = file["header_bytes"]
            require(digest(shape) == digest(entry["shape"]) and entry["dtype"] == "BF16" and
                    all(type(x) is int for x in (begin, end, header)) and header > 0 and begin >= 0
                    and end-begin == tensor["bytes"] and header+end <= file["bytes"],
                    "invalid tensor span")
            tensor.update(shard=shard, file_span=[header+begin, header+end], sha256=entry["sha256"])
        records[name] = tensor
        if name.startswith("model.layers."):
            layers[int(name.split(".")[2])].append(name)
    result = []
    start = 0
    physical_total = sum(r["bytes"] for r in records.values())
    for rank, width in enumerate(counts):
        stop = start + width
        logical = [k for names in layers[start:stop] for k in names]
        if start == 0:
            logical.append(embedding)
        if stop == n:
            logical.extend(["model.norm.weight", head])
        sources = sorted({aliases.get(k, k) for k in logical})
        matrix = sum(records[k]["bytes"] for i in range(start,stop) if i not in selected
                     for k in layers[i] if len(shapes[k]) == 2)
        result.append(dict(rank=rank, layer_span=[start, stop], logical=logical, sources=sources,
                           local_weight_bytes=sum(records[k]["bytes"] for k in sources),
                           resident_layers=[i for i in selected if start <= i < stop],
                           streamed_matrix_bytes_per_pass=matrix,
                           kv_payload_bytes=2*2*pages*size*g["kv_heads"]*g["head_dim"]*width))
        start = stop
    reads = sum(r["local_weight_bytes"] for r in result)
    duplicate = records[embedding]["bytes"] if g["tied"] and len(counts) > 1 else 0
    require(reads == physical_total + duplicate and {k for r in result for k in r["sources"]} == set(records),
            "missing or duplicated ownership")
    return dict(schema="cascade.t08.payload.v1", qualification=False,
                scope="manifest" if manifest is not None else "shape_only", geometry=g,
                config=digest(config), manifest=digest(manifest) if manifest is not None else None,
                aliases=aliases, tensors=records, stages=result, counts=counts,
                pages=pages, page_size=size, weight_bytes=physical_total,
                stored_tensor_bytes=payload if manifest is not None else None,
                extra_tied_source_bytes=duplicate, total_materialized_weight_bytes=reads,
                bytes_per_pass=[row["streamed_matrix_bytes_per_pass"] for row in result])


def archive(suite, pin):
    """Rebuild every immutable scene and every bare or singleton-fusion arm."""
    from .t08_select import required
    expected = {}
    axes = []
    for arm, names in [*((a, []) for a in ARMS), *(("D",[name]) for name in FUSIONS)]:
        payload = members(suite, pin, arm, names)
        cases = {}
        for model in MODELS:
            for scene in ORDER:
                key = model+"/"+scene
                entry, case = [_object(payload[f"{key}/{part}.json"]) for part in ("entry","case")]
                mode, attn, fused, _ = selection(entry)
                require((mode,attn) == ARMS[arm] and list(fused) == names
                        and entry["limits"].get("resident_prefix_layers",0) == 0,
                        "unbound arm or unexpected residency")
                cases[key] = dict(case=digest(case), owners=[r["id"] for r in case["requests"]],
                                  widths=case.get("assertions",{}).get("required_widths",[]))
        if not expected:
            expected = cases
        require(digest(cases) == digest(expected), "nonidentical comparison panels")
        for depth in PERFORMANCE["depths"]:
            settings = controls(arm, names, depth, 0, 512)
            axes.append(dict(arm=arm, fusions=names, depth=depth, prerequisites=required(arm,names),
                             mode=ARMS[arm], options=digest(settings)))
    requests = sum(len(c["owners"]) for c in expected.values())
    roles = len(expected)*len(ROLES)
    require((len(expected),requests,roles) == (30,112,180), "changed frozen denominator")
    return dict(schema="cascade.t08.rehearsal.v1", qualification=False, winner=None, completed_scenes=0,
                parent=pin, scenes=expected, roles=ROLES, requests=requests, candidate_roles=roles,
                shortlist_axes=axes, numerical_policy_identity=POLICY)


def long_profiles(prompts, config, topology, resident, depth, seconds):
    """Build the four independent, same-work 128+64 profiles at a single depth."""
    from .t08_profiles import long_case
    from .t08_study import validate
    n = config["num_hidden_layers"]
    pp = normalize(topology, n)
    require(not pp["local"] and len(pp["ranks"]) == 2 and len(prompts) == 4
            and type(depth) is int and depth in PERFORMANCE["depths"], "expected dual-rank long controls")
    single = normalize(dict(pp, layer_counts=[n], ranks=pp["ranks"][:1]), n)
    profiles = {}
    for kind in PERFORMANCE["order"]:
        split = kind in ("pp-split", "pp-pipeline")
        topo = single if kind == "single-natural" else pp
        pipeline = kind == "pp-pipeline"
        case = long_case([list(x) for x in prompts])
        if split:
            case["limits"].update(max_batch_requests=2, max_batch_tokens=2*PERFORMANCE["prompt_tokens"])
        profile = dict(schema="cascade.t08.study.v1", device="cuda", model="large", large=True,
                       scope="diagnostic", layer_counts=topo["layer_counts"], topology=topo,
                       arm="D", fusions=[], depth=depth, joint=pipeline, max_inflight=2 if pipeline else 1,
                       roles=["free-ordinary"], performance=True, cases=[case], seconds=seconds,
                       resident_prefix_layers=resident)
        validate(profile, config)
        # The caller may serialize or transform each independent study separately.
        profiles[kind] = json.loads(json.dumps(profile))
    return profiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = ap.add_subparsers(required=True, dest="action")
    for key in ("archive", "layout", "long"):
        cmd = actions.add_parser(key, allow_abbrev=False)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--sha256", required=True, help="approved suite inputs.json, config file, or T08 manifest digest")
        if key == "archive":
            cmd.add_argument("--suite", type=Path, required=True)
            continue
        cmd.add_argument("--resident", required=True, type=int)
        if key == "layout":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--config", type=Path, help="unmaterialized shape only")
            source.add_argument("--checkpoint", type=Path)
            cmd.add_argument("--counts", type=int, nargs="+", required=True)
            cmd.add_argument("--pages", required=True, type=int)
            cmd.add_argument("--page-size", required=True, type=int)
        else:
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--topology", type=Path, required=True)
            cmd.add_argument("--depth", choices=PERFORMANCE["depths"], type=int, required=True)
            cmd.add_argument("--seconds", type=int, required=True)
    a = ap.parse_args()
    require(not a.out.exists(), "new output required")
    if a.action == "archive":
        _save(a.out, archive(a.suite, a.sha256))
        return
    manifest = _measure(a.checkpoint,a.sha256) if a.checkpoint else None
    cfg = manifest["config"] if manifest else _approved(a.config, a.sha256)
    if a.action == "layout":
        _save(a.out, stages(cfg,a.counts,a.pages,a.page_size,resident=a.resident,manifest=manifest))
        return
    from .t08_large import natural_requests
    from .t08_study import validate_inputs
    prompts = [r["prompt"] for r in natural_requests(a.checkpoint,4,PERFORMANCE["output_tokens"])]
    profiles = long_profiles(prompts,cfg,_object(a.topology.read_bytes()),a.resident,a.depth,a.seconds)
    for profile in profiles.values():
        validate_inputs(a.checkpoint,manifest,profile)
    _measure(a.checkpoint,a.sha256)
    a.out.mkdir()
    for kind, profile in profiles.items():
        _save(a.out/(kind+".json"), profile)
    print(digest(profiles))


if __name__ == "__main__":
    main()
