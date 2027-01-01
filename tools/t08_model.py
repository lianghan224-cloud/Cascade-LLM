"""Relocatable, independently approvable Dense checkpoint manifests.

prepare() only measures a candidate. verify() additionally needs an externally
approved digest. Neither the directory name nor its mtime is a trust anchor.
This module can run in a clean interpreter without importing torch or Cascade.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .t07_selection import digest

ARCH = {"llama": "LlamaForCausalLM", "qwen3": "Qwen3ForCausalLM"}
INDEX = "model.safetensors.index.json"
TOKEN_FILES = frozenset((
    "tokenizer.json", "tokenizer_config.json", "added_tokens.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "tokenizer.model", "chat_template.json", "chat_template.jinja",
))
_CONFIG = frozenset("""
    model_type architectures vocab_size hidden_size intermediate_size num_hidden_layers
    num_attention_heads num_key_value_heads head_dim hidden_act max_position_embeddings
    initializer_range rms_norm_eps use_cache tie_word_embeddings rope_theta rope_scaling
    attention_bias attention_dropout mlp_bias torch_dtype dtype bos_token_id eos_token_id
    pad_token_id transformers_version _name_or_path partial_rotary_factor
""".split())


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _need(key not in result, f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _object(data):
    result = json.loads(data.decode("utf8"), object_pairs_hook=_unique)
    _need(type(result) is dict, "expected a JSON object")
    digest(result)  # reject nonfinite numbers
    return result


def _num(n):
    return type(n) in (float, int) and math.isfinite(n) and n > 0


def _positive(n):
    return type(n) is int and n > 0


def _geometry(cfg):
    family = cfg["model_type"]
    _need(family in ARCH and cfg.get("architectures", [ARCH[family]]) == [ARCH[family]],
          "unsupported or contradictory Dense architecture")
    qwen = family == "qwen3"
    extra = {"use_sliding_window", "sliding_window", "max_window_layers", "layer_types"} if qwen else {"pretraining_tp"}
    unknown = set(cfg) - (_CONFIG | extra)
    _need(not unknown, f"unreviewed model semantics: {sorted(unknown)}")
    _need(all(cfg.get(key, False) is False for key in ("attention_bias", "mlp_bias", "use_sliding_window"))
          and type(cfg.get("tie_word_embeddings", False)) is bool
          and cfg.get("use_cache", True) is True and cfg.get("hidden_act", "silu") == "silu"
          and _positive(cfg.get("pretraining_tp", 1)) and cfg.get("pretraining_tp", 1) == 1
          and _num(cfg.get("partial_rotary_factor", 1)) and cfg.get("partial_rotary_factor", 1) == 1
          and _num(cfg.get("rms_norm_eps", 1e-6)) and _num(cfg.get("rope_theta", 10000.0))
          and all(cfg.get(k, "bfloat16") == "bfloat16" for k in ("torch_dtype", "dtype")),
          "expected BF16, full-attention, SiLU Dense semantics")
    h, m, n, a, v = [cfg[key] for key in ("hidden_size", "intermediate_size",
                                          "num_hidden_layers", "num_attention_heads", "vocab_size")]
    _need(all(map(_positive, (h, m, n, a, v, cfg["max_position_embeddings"]))), "invalid dimensions")
    kv, d = cfg.get("num_key_value_heads", a), cfg.get("head_dim", h // a)
    _need(_positive(kv) and _positive(d) and not a % kv and not d % 2 and (qwen or a*d == h),
          "incompatible GQA, rotary or projection dimensions")
    if qwen:
        _need("head_dim" in cfg and "num_key_value_heads" in cfg, "ambiguous Qwen3 head geometry")
        types = cfg.get("layer_types")
        _need(types is None or (type(types) is list and len(types) == n and
                                all(t == "full_attention" for t in types)), "non-full Qwen3 Attention")
    rope = cfg.get("rope_scaling")
    if rope is not None:
        _need(not qwen and type(rope) is dict and set(rope) == {
            "rope_type", "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"
        } and rope["rope_type"] == "llama3" and _positive(rope["original_max_position_embeddings"])
              and all(_num(rope[k]) for k in ("factor", "low_freq_factor", "high_freq_factor"))
              and rope["factor"] >= 1 and rope["high_freq_factor"] > rope["low_freq_factor"],
              "unsupported rotary scaling")
    return dict(hidden=h, intermediate=m, layers=n, heads=a, kv_heads=kv, head_dim=d, vocab=v,
                qk_norm=qwen, tied=cfg.get("tie_word_embeddings", False))


def _required(g):
    h, m, d = g["hidden"], g["intermediate"], g["head_dim"]
    q, k = d*g["heads"], d*g["kv_heads"]
    yield "model.embed_tokens.weight", [g["vocab"], h]
    yield "model.norm.weight", [h]
    if not g["tied"]:
        yield "lm_head.weight", [g["vocab"], h]
    for i in range(g["layers"]):
        p = f"model.layers.{i}."
        yield p+"input_layernorm.weight", [h]
        yield p+"post_attention_layernorm.weight", [h]
        for name, shape in (("q_proj", [q, h]), ("k_proj", [k, h]), ("v_proj", [k, h]), ("o_proj", [h, q])):
            yield p+"self_attn."+name+".weight", shape
        if g["qk_norm"]:
            for name in ("q_norm", "k_norm"):
                yield p+"self_attn."+name+".weight", [d]
        for name, shape in (("up_proj", [m, h]), ("gate_proj", [m, h]), ("down_proj", [h, m])):
            yield p+"mlp."+name+".weight", shape


def _stat(path):
    _need(path.is_file() and not path.is_symlink(), f"missing or linked checkpoint file {path.name}")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _shard(path, size, tensors):
    whole = hashlib.sha256()
    with path.open("rb") as f:
        prefix = f.read(8)
        length = int.from_bytes(prefix, "little")
        _need(2 <= length <= min(size-8, 100 << 20), "bad safetensors header size")
        header = f.read(length)
        whole.update(prefix)
        whole.update(header)
        entries = _object(header)
        meta = entries.pop("__metadata__", {})
        _need(entries and type(meta) is dict and all(type(v) is str for v in meta.values())
              and meta.get("format", "pt") == "pt", "empty or unsupported safetensors metadata")
        for name, info in entries.items():
            _need(name not in tensors and type(info) is dict and set(info) == {"shape", "dtype", "data_offsets"}
                  and info["dtype"] == "BF16" and type(info["shape"]) is list
                  and 1 <= len(info["shape"]) <= 2 and all(map(_positive, info["shape"]))
                  and type(info["data_offsets"]) is list and len(info["data_offsets"]) == 2 and
                  all(type(offset) is int for offset in info["data_offsets"]), "invalid or duplicate tensor "+name)
        cursor = 0
        for name, info in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
            start, end = info["data_offsets"]
            _need(start == cursor and end-start == math.prod(info["shape"])*2
                  and end <= size-8-length, "noncontiguous or incorrect storage for "+name)
            body = hashlib.sha256()
            while cursor < end:
                chunk = f.read(min(8 << 20, end-cursor))
                _need(chunk, "truncated tensor "+name)
                cursor += len(chunk)
                whole.update(chunk)
                body.update(chunk)
            tensors[name] = dict(shape=info["shape"], dtype="BF16", shard=path.name,
                                 offsets=[start, end], sha256=body.hexdigest())
        _need(f.tell() == size and not f.read(1), "unaccounted shard bytes")
    return dict(bytes=size, sha256=whole.hexdigest(), header_sha256=hashlib.sha256(header).hexdigest(),
                header_bytes=length+8, metadata=meta)


def _files(root):
    names = {p.name for p in root.iterdir()}
    disallowed = {name for name in names if name.endswith((".bin", ".pt", ".pth", ".gguf", ".py"))
                  or name in ("adapter_config.json", "chat_templates") or
                  (name.endswith(".index.json") and name != INDEX) or
                  (name.startswith(("tokenizer", "chat_template")) and name not in TOKEN_FILES)}
    _need(not disallowed, f"ambiguous override or unsupported layout {sorted(disallowed)}")
    recognized = TOKEN_FILES | {"config.json", INDEX, "generation_config.json", "configuration.json"}
    return sorted(name for name in names if name in recognized or name.endswith(".safetensors"))


def _tokenizer(files, settings):
    names = sorted(TOKEN_FILES.intersection(files))
    if not names:
        return dict(mode="token_ids_only", files=[], template_sha256=None)
    _need({"tokenizer.json", "tokenizer_config.json"} <= set(names), "partial tokenizer")
    _need(not settings.get("auto_map") and not settings.get("tokenizer_file"),
          "external tokenizer loader or file")
    template = settings.get("chat_template")
    return dict(mode="local", files=names, tokenizer_class=settings.get("tokenizer_class"),
                template_sha256=digest(template) if template is not None else None,
                external_templates=[name for name in names if name.startswith("chat_template.")])


def logical_tensors(manifest):
    """Map physical T08 storage to one backing per logical parameter, keeping raw records intact."""
    rows = manifest["tensors"]
    _need(type(rows) is dict, "missing tensor headers")
    alias, target = "lm_head.weight", "model.embed_tokens.weight"
    geometry = manifest.get("geometry")
    if geometry is not None and "aliases" in manifest:
        _need(manifest["aliases"] == ({alias: target} if geometry["tied"] else {}),
              "incorrect embedding aliases")
    if manifest.get("aliases") != {alias: target}:
        return rows
    _need(target in rows, "missing tied embedding")
    if alias not in rows:
        return rows
    source, extra = rows[target], rows[alias]
    _need(type(source) is dict and type(extra) is dict and source.get("dtype") == "BF16" and
          type(source.get("shape")) is list and len(source["shape"]) == 2 and
          type(extra.get("shape")) is list and all(_positive(k) for k in source["shape"] + extra["shape"]) and
          type(source.get("sha256")) is str and len(source["sha256"]) == 64 and
          all(c in "0123456789abcdef" for c in source["sha256"]) and
          all(source[k] == extra.get(k) for k in ("shape", "dtype", "sha256")),
          "conflicting tied embedding and output weights")
    for row in (source, extra):
        span = row.get("offsets")
        _need(type(row.get("shard")) is str and row["shard"] and
              type(span) is list and len(span) == 2 and all(type(i) is int for i in span)
              and 0 <= span[0] and span[1]-span[0] == 2*math.prod(source["shape"]),
              "invalid tied storage interval")
    _need(source["shard"] != extra["shard"] or source["offsets"][1] <= extra["offsets"][0]
          or extra["offsets"][1] <= source["offsets"][0], "overlapping tied weights")
    return {key: row for key, row in rows.items() if key != alias}


def prepare(checkpoint: Path) -> dict:
    root = Path(checkpoint).resolve(strict=True)
    names = _files(root)
    states = {name: _stat(root/name) for name in names}
    _need("config.json" in states, "missing config")
    # Parse and hash each metadata file from the very same immutable
    # bytes. Do not keep data between readings, actors or approval gates.
    files = dict.fromkeys(names)

    def metadata(name, *, parse=False):
        data = (root/name).read_bytes()
        _need(len(data) == states[name][2], "metadata length changed while reading")
        files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return _object(data) if parse else None

    cfg = metadata("config.json", parse=True)
    g = _geometry(cfg)
    generation = metadata("generation_config.json", parse=True) if "generation_config.json" in names else None
    for source in (cfg, generation or {}):
        for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
            value = source.get(field)
            if value is not None:
                ids = value if field == "eos_token_id" and type(value) is list else [value]
                _need(ids and all(type(i) is int and 0 <= i < g["vocab"] for i in ids),
                      "invalid special token "+field)
    shards = {name for name in names if name.endswith(".safetensors")}
    index = metadata(INDEX, parse=True) if INDEX in names else None
    if index is None:
        _need(shards == {"model.safetensors"}, "expected a single model.safetensors or indexed shards")
    else:
        weights = index.get("weight_map")
        _need(type(weights) is dict and weights and "model.safetensors" not in shards
              and all(type(name) is str and name in shards for name in weights.values())
              and set(weights.values()) == shards, "missing, unindexed, ambiguous or outside shard")
    tensors = {}
    settings = None
    for name in names:
        if name in shards:
            files[name] = _shard(root/name, states[name][2], tensors)
        elif name == "tokenizer_config.json":
            settings = metadata(name, parse=True)
        elif files[name] is None:
            metadata(name)
    physical = {name: t["shard"] for name, t in tensors.items()}
    if index is not None:
        _need(index["weight_map"] == physical, "index and shard tensor ownership differ")
        size = index.get("metadata", {}).get("total_size")
        if size is not None:
            _need(_positive(size) and size == sum(t["offsets"][1]-t["offsets"][0] for t in tensors.values()),
                  "index total size differs from physical storage")
    aliases = {"lm_head.weight": "model.embed_tokens.weight"} if g["tied"] else {}
    backing = logical_tensors(dict(tensors=tensors, aliases=aliases))
    count = 0
    for name, shape in _required(g):
        _need(name in backing and backing[name]["shape"] == shape, "missing or invalid projection "+name)
        count += 1
    _need(count == len(backing), "extra tensor or inconsistent embedding tie")
    tokenizer = _tokenizer(files, settings)
    _need(states == {name: _stat(root/name) for name in _files(root)}, "checkpoint changed while reading")
    contents = {name: {k: t[k] for k in ("sha256", "shape", "dtype")} for name, t in tensors.items()}
    return dict(schema="cascade.t08.model.v1", config=cfg, generation_config=generation, files=files,
                geometry=g, tensors=tensors, weights_sha256=digest(contents), index=index, tokenizer=tokenizer,
                aliases=aliases)


def verify(checkpoint: Path, manifest: dict, sha256: str):
    _need(type(sha256) is str and type(manifest) is dict and digest(manifest) == sha256,
          "manifest does not match external approval")
    _need(digest(prepare(checkpoint)) == sha256, "local model differs from approved manifest")


def validate_ids(checkpoint: Path, manifest: dict, ids):
    """Check actual local tokenizer membership, including any holes below vocab_size."""
    root = Path(checkpoint)
    _need(manifest["tokenizer"]["mode"] == "local", "semantic inputs require a real local tokenizer")
    _need(sorted(set(_files(root)).intersection(TOKEN_FILES)) == manifest["tokenizer"]["files"],
          "tokenizer file set changed")
    for name in manifest["tokenizer"]["files"]:
        _need(hashlib.sha256((root/name).read_bytes()).hexdigest() == manifest["files"][name]["sha256"],
              "changed tokenizer file")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                             use_fast=True)
    return validate_members(tokenizer, manifest["config"], ids)


def validate_members(tokenizer, config, ids, *, check_bos=False):
    """Validate IDs. The BOS placement rule applies only to one plain-text prompt."""
    vocab = tokenizer.get_vocab()
    _need(tokenizer.is_fast and vocab and ids, "incomplete tokenizer or prompt")
    size = config["vocab_size"]
    if check_bos:
        bos = tokenizer.bos_token_id
        _need(bos is None or bos not in ids[1:], "misplaced or repeated BOS token")
    _need(all(type(i) is int and 0 <= i < size for i in vocab.values())
          and len(set(vocab.values())) == len(vocab), "ambiguous or oversized tokenizer vocabulary")
    # Embedding padding is legal. A numeric ID in that padding, or a hole
    # silently mapped to the unknown token, is not a tokenizer member.
    for token in ids:
        _need(type(token) is int and 0 <= token < size
              and vocab.get(tokenizer.convert_ids_to_tokens(token)) == token, "token ID outside tokenizer")
    return dict(tokenizer=type(tokenizer).__name__, size=len(vocab), vocab_sha256=digest(vocab),
                tokens=len(ids), ids_sha256=digest(list(ids)))


def validate_trajectories(checkpoint, manifest, cases, *, require_tokenizer=False):
    """Cases are (request rows, consumes_teacher) pairs validated by case_check."""
    if not require_tokenizer and manifest["tokenizer"]["mode"] == "token_ids_only":
        return  # Synthetic numerical workloads use only the embedding range.
    ids = []
    for rows, teacher in cases:
        for row in rows:
            ids.extend(row["prompt_ids"])
            if teacher:
                ids.extend(row["forced_ids"])
    # A free-only forced trajectory controls the output length. It is never
    # a teacher label, even though HF records a separate control trajectory.
    for source in (manifest["config"], manifest.get("generation_config") or {}):
        for field in ("bos_token_id", "eos_token_id", "pad_token_id"):
            token = source.get(field)
            if token is not None:
                ids.extend(token if type(token) is list else [token])
    validate_ids(checkpoint, manifest, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.action == "prepare":
        _need(args.sha256 is None, "preparation does not grant approval")
        manifest = prepare(args.checkpoint)
        with args.manifest.open("x", encoding="utf8") as out:
            json.dump(manifest, out, sort_keys=True, allow_nan=False)
            out.write("\n")
    else:
        manifest = _object(args.manifest.read_bytes())
        verify(args.checkpoint, manifest, args.sha256)
    print(digest(manifest))


if __name__ == "__main__":
    main()
