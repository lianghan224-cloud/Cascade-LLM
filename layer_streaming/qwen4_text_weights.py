"""Metadata-only text layout for Qwen/Qwen4-35B-A3B, revision be841953a262e728c8cee0ce171d052a070ad512.

Based on transformers v5.27.0 models/qwen4_moe/{configuration,modeling}_qwen4_moe.py.
A passing header audit is not a runtime plan, payload digest or numerical test.
"""
from collections import Counter
from collections.abc import Mapping
from itertools import islice
import json
from math import isqrt
from pathlib import Path

from .advanced_preflight import _value
from .checkpoint import CheckpointManifest, _unique_json_object


def _natural(c, key, limit=None, default=None):
    n = _value(c, key, default)
    if type(n) is not int or n < 1 or (limit and n > limit):
        raise ValueError("invalid or unsupported Qwen4 " + key)
    return n


def _primes_from(n):
    n = max(n, 2)
    while True:
        if n == 2 or (n % 2 and all(n % i for i in range(3, isqrt(n) + 1, 2))):
            yield n
        n += 1


def qwen4_text_weight_specs(config):
    """Map serialized physical text keys to (shape, dtype)."""
    if _value(config, "model_type") != "qwen4_moe" or _value(config, "architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("expected Qwen4MoeForConditionalGeneration wrapper")
    t = _value(config, "text_config")
    if _value(t, "model_type") != "qwen4_moe_text":
        raise ValueError("expected Qwen4 nested text_config")
    if any(_value(c, "quantization_config") is not None or _value(c, "tie_word_embeddings", False) is not False for c in (config, t)):
        raise ValueError("quantized/tied Qwen4 layouts are not verified")
    if _value(t, "attention_bias", False) is not False or _value(t, "output_gate_type", "sigmoid") != "sigmoid":
        raise ValueError("unsupported Qwen4 attention layout")
    dtype = _value(t, "dtype", _value(config, "dtype"))
    if dtype not in ("bfloat16", "float32"):
        raise ValueError("unsupported Qwen4 dtype")

    def dim(key, limit=None, default=None):
        return _natural(t, key, limit, default)

    h, v, count = dim("hidden_size"), dim("vocab_size"), dim("num_hidden_layers", 512)
    kinds = _value(t, "layer_types")
    if not isinstance(kinds, (tuple, list)) or len(kinds) != count or any(k not in ("linear_attention", "full_attention", "indexed_attention") for k in kinds):
        raise ValueError("invalid Qwen4 layer_types")
    hc, rank = dim("hc_count"), dim("hc_lowrank")
    e, m, shared = map(dim, ("num_experts", "moe_intermediate_size", "shared_expert_intermediate_size"))
    if dim("num_experts_per_tok") > e:
        raise ValueError("top-k exceeds experts")
    kh,vh,kd,vd,conv = map(dim, ("linear_num_key_heads","linear_num_value_heads","linear_key_head_dim","linear_value_head_dim","linear_conv_kernel_dim"))
    q,kv,head = map(dim, ("num_attention_heads","num_key_value_heads","head_dim"))
    iq,ik,idim = map(dim, ("indexer_n_heads","indexer_kv_heads","indexer_head_dim"))
    if q % kv or vh % kh or iq % ik:
        raise ValueError("invalid Qwen4 head groups")
    ple = _value(t, "ple_layer_ids", [])
    if not isinstance(ple, (list,tuple)) or any(type(i) is not int or not 1 <= i <= count for i in ple) or len(set(ple)) != len(ple):
        raise ValueError("invalid one-based Qwen4 ple_layer_ids")
    psize = dim("ple_embed_dim", default=h)
    ng = dim("ngram_size",16)
    nh = (ng-1)*dim("heads_per_ngram",64)
    if not nh or psize % nh:
        raise ValueError("invalid Qwen4 PLE dimensions")
    split = dim("split_ngram_parts",1024,1)
    if len(ple)*max(split,nh) > 8192:
        raise ValueError("Qwen4 PLE metadata exceeds bounded preflight")
    div = dim("make_ngram_vocab_size_divisible_by")
    primes = _primes_from(dim("ngram_vocab_size_base",100_000_000))
    rows = {}
    for layer_no in ple:
        total = sum(islice(primes,nh))
        padded = ((total+div-1)//div)*div
        if padded % split:
            raise ValueError("uneven Qwen4 ngram split")
        rows[layer_no] = padded//split
    H = h*hc
    prefix = "model.language_model."
    shapes = {"lm_head.weight": (v,h), prefix+"embed_tokens.weight": (v,h)}
    i64 = set()

    def add(p, values):
        shapes.update((p+k, s) for k,s in values.items())

    def mixer(p, inject):
        add(p, {"hc_norm.weight": (H,), "input_mix_weight_down.weight": (rank,H),
                "input_mix_weight_up.weight": (H,rank)})
        if inject:
            shapes[p+"block_inject_weight.weight"] = (hc,H)
    mixer(prefix+"hyper_connection_mixer.", False)
    for i, kind in enumerate(kinds):
        p = prefix+"layers.{}.".format(i)
        mixer(p+"attn_hyper_connection.", True)
        mixer(p+"mlp_hyper_connection.", True)
        add(p+"mlp.", {"gate.weight": (e,h), "experts.gate_up_proj": (e,2*m,h),
            "experts.down_proj": (e,h,m), "shared_expert.gate_proj.weight": (shared,h),
            "shared_expert.up_proj.weight": (shared,h), "shared_expert.down_proj.weight": (h,shared),
            "shared_expert_gate.weight": (1,h)})
        if kind == "linear_attention":
            k, w = kh*kd, vh*vd
            add(p+"linear_attn.", {"A_log": (vh,), "dt_bias": (vh,), "conv1d.weight": (2*k+w,1,conv),
                "in_proj_qkv.weight": (2*k+w,h), "in_proj_a.weight": (vh,h),
                "in_proj_b.weight": (vh,h), "in_proj_z.weight": (w,h),
                "out_proj.weight": (h,w), "norm.weight": (vd,)})
        else:
            add(p+"self_attn.", {"q_proj.weight": (2*q*head,h), "k_proj.weight": (kv*head,h),
                "v_proj.weight": (kv*head,h), "o_proj.weight": (h,q*head), "q_norm.weight": (head,),
                "k_norm.weight": (head,), "indexer.index_qk_proj.weight": ((iq+ik)*idim,h),
                "indexer.k_layernorm.weight": (idim,), "indexer.q_layernorm.weight": (idim,)})
        if i+1 in rows:
            p += "ple."
            add(p, {"conv1d.weight": (H,1,dim("ple_conv_kernel_size")), "key_proj.weight": (H,psize),
                    "value_proj.weight": (h,psize), "norm_key.weight": (H,), "norm_query.weight": (H,),
                    "norm_conv.weight": (H,)})
            p += "ple_embedding."
            for key, shape in (("ngram_heads_offsets",(nh,)), ("ngram_heads_vocab_sizes",(nh,)),
                               ("layer_multipliers",(ng,))):
                shapes[p+key] = shape
                i64.add(p+key)
            p += "ngram_embedding."
            for part in range(split):
                key = "shard_{}.weight".format(part) if split > 1 else "weight"
                shapes[p+key] = (rows[i+1],psize//nh)
    return {k: (s, "int64" if k in i64 else dtype) for k,s in shapes.items()}


def _confine(checkpoint):
    root = Path(checkpoint).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Qwen4 preflight expects a directory")
    index = root / "model.safetensors.index.json"
    if index.exists():
        if index.resolve().parent != root:
            raise ValueError("external Qwen4 index")
        data = json.loads(index.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        mapping = data.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("missing Qwen4 shard map")
        if any(not isinstance(n,str) or Path(n).name != n or not n.endswith(".safetensors")
               for n in mapping.values()):
            raise ValueError("invalid Qwen4 shard path")
        names = set(mapping.values())
        if any((root/n).resolve().parent != root for n in names):
            raise ValueError("external Qwen4 shard")
        if names != {p.name for p in root.glob("*.safetensors")}:
            raise ValueError("Qwen4 indexed and on-disk shards differ")
    else:
        single = root / "model.safetensors"
        if (not single.is_file() or single.resolve().parent != root
                or {p.name for p in root.glob("*.safetensors")} != {single.name}):
            raise ValueError("Qwen4 single-file checkpoint missing, external or ambiguous")
    return root


def preflight_qwen4_text_checkpoint(checkpoint, config):
    """Verify the text schema only; other model components are counted, not validated."""
    expected = qwen4_text_weight_specs(config)
    manifest = CheckpointManifest.from_path(_confine(checkpoint))
    return _audit(manifest,expected)


def _audit(manifest, expected):
    errors = list(manifest.errors)
    counts, sizes = Counter(), Counter()
    for name,(shape,dtype) in expected.items():
        tensor = manifest.tensors.get(name)
        if tensor is None:
            errors.append("missing "+name)
        elif tensor.shape != shape or tensor.dtype != dtype:
            errors.append("{} expected {}/{}, got {}/{}".format(name,shape,dtype,tensor.shape,tensor.dtype))
    for name,tensor in manifest.tensors.items():
        group = ("text" if name in expected else "vision" if name.startswith("model.visual.")
                 else "mtp" if name.startswith("mtp.") else None)
        if group is None:
            errors.append("unrecognized tensor "+name)
        else:
            counts[group] += 1
            sizes[group] += tensor.nbytes
    if errors:
        raise ValueError("Qwen4 text metadata: "+"; ".join(errors[:10]))
    return {"metadata_only": True, "runtime_qualified": False, "shards": len(manifest.files),
            "text_tensor_count": counts["text"], "text_weight_bytes": sizes["text"],
            "excluded_vision_count": counts["vision"], "excluded_vision_bytes": sizes["vision"],
            "excluded_mtp_count": counts["mtp"], "excluded_mtp_bytes": sizes["mtp"]}


def _file_id(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Qwen4TextTensorStore(Mapping):
    """Linux CPU text tensor views, with no eager weight concatenation or cast.

    Use only with a trusted, quiescent local checkpoint. File descriptors opened
    O_RDONLY pin the checked inodes; observed replacement/modification fails closed.
    Metadata checks cannot attest bytes or protect hostile concurrent writes.
    Borrow tensors during the context only and do not mutate them in-place.
    """
    def __init__(self, checkpoint, config):
        self.root = _confine(checkpoint)
        self.config = config
        self._active = False
        self._stack = None

    def __enter__(self):
        import os
        from contextlib import ExitStack
        from safetensors import safe_open

        if self._active or self._stack is not None:
            raise RuntimeError("Qwen4 store is already open")
        if not Path("/proc/self/fd").is_dir():
            raise RuntimeError("Qwen4 CPU store requires Linux procfs")
        with ExitStack() as stack:
            # Open all files before header validation; compare against both the
            # pathname and pinned descriptor after validation and on each access.
            specs = qwen4_text_weight_specs(self.config)
            fds, ids, handles = {}, {}, {}
            index = self.root / "model.safetensors.index.json"
            index_id = _file_id(index.stat()) if index.exists() else None
            names = sorted(self.root.glob("*.safetensors"))
            if not names or len(names) > 256:
                raise ValueError("Qwen4 CPU store supports 1..256 physical shards")
            for filename in names:
                fd = os.open(filename, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
                stack.callback(os.close,fd)
                fds[str(filename)] = fd
                ids[str(filename)] = _file_id(os.fstat(fd))
            info = CheckpointManifest.from_path(self.root)
            self.audit = _audit(info,specs)
            if (set(info.files) != set(fds) or
                    (index_id != (_file_id(index.stat()) if index.exists() else None))):
                raise ValueError("Qwen4 shards/index changed during audit")
            for name,fd in fds.items():
                if ids[name] != _file_id(os.stat(name)) or ids[name] != _file_id(os.fstat(fd)):
                    raise ValueError("Qwen4 checkpoint changed during audit")
                handles[name] = stack.enter_context(safe_open(
                    "/proc/self/fd/{}".format(fd), framework="pt", device="cpu"))
            self._specs, self._tensors = specs, info.tensors
            self._fds, self._ids, self._handles = fds, ids, handles
            self._index, self._index_id = index, index_id
            self._stack = stack.pop_all()
            self._active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self._active = False
        stack, self._stack = self._stack, None
        try:
            if stack is not None:
                stack.close()
        finally:
            self._handles, self._fds, self._ids, self._tensors, self._specs = {}, {}, {}, {}, {}

    def __getitem__(self, key):
        import os

        if not self._active:
            raise RuntimeError("Qwen4 text store is closed")
        if key not in self._specs:
            raise KeyError(key)
        name = self._tensors[key].file
        if (_file_id(os.stat(name)) != self._ids[name] or
                _file_id(os.fstat(self._fds[name])) != self._ids[name] or
                self._index_id != (_file_id(self._index.stat()) if self._index.exists() else None)):
            raise ValueError("Qwen4 checkpoint changed after header audit")
        return self._handles[name].get_tensor(key)

    def __contains__(self, key):
        return self._active and key in self._specs

    def __iter__(self):
        if not self._active:
            raise RuntimeError("Qwen4 text store is closed")
        return iter(self._specs)

    def __len__(self):
        if not self._active:
            raise RuntimeError("Qwen4 text store is closed")
        return len(self._specs)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Qwen4 text-only checkpoint header audit; not inference.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    root = _confine(args.checkpoint)
    config = json.loads((root/"config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
    result = preflight_qwen4_text_checkpoint(root,config)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
