"""Content-addressed quantization cache keys and completion manifests."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


QUANTIZATION_CACHE_SCHEMA_VERSION = 2


def indexed_shards(index):
    """Return the exact relative file names used by the converter."""
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("empty or invalid weight_map")
    for name in mapping.values():
        if (not isinstance(name, str) or not name or Path(name).is_absolute()
                or ".." in Path(name).parts or Path(name).as_posix() != name
                or Path(name).suffix != ".safetensors"):
            raise ValueError("invalid indexed shard path")
    return sorted(set(mapping.values()))


def _files(root):
    from .checkpoint import _unique_json_object
    paths = {f for f in root.iterdir() if f.is_file() and (
        f.suffix in {".json", ".safetensors", ".model"} or f.name.startswith("tokenizer")
    )}
    idx = root / "model.safetensors.index.json"
    if idx.exists():
        index = json.loads(idx.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        paths.update(root / name for name in indexed_shards(index))
    return sorted(paths, key=lambda p: p.relative_to(root).as_posix())


def _digest(root, paths, chunk_bytes=8 * 1024 * 1024):
    if type(chunk_bytes) is not int or chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        with path.open("rb") as handle:
            digest.update(os.fstat(handle.fileno()).st_size.to_bytes(8, "little"))
            for chunk in iter(lambda: handle.read(chunk_bytes), b""):
                digest.update(chunk)
    return digest.hexdigest()


def checkpoint_digest(checkpoint, chunk_bytes=8 * 1024 * 1024):
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_dir():
        raise ValueError("checkpoint must be a directory")
    paths = _files(checkpoint)
    if not paths:
        raise ValueError("checkpoint contains no hashable model files")
    return _digest(checkpoint, paths, chunk_bytes)


def quantization_cache_key(
    checkpoint_sha256,
    geometry,
    quantization_format,
    group_size,
    scale_dtype,
    physical_layout,
    provider_abi,
    converter_version,
):
    payload = {
        "checkpoint_sha256": str(checkpoint_sha256),
        "geometry": dict(geometry),
        "quantization_format": str(quantization_format),
        "group_size": group_size,
        "scale_dtype": str(scale_dtype),
        "physical_layout": str(physical_layout),
        "provider_abi": int(provider_abi),
        "converter_version": str(converter_version),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return "sha256-{}".format(hashlib.sha256(encoded).hexdigest()), payload


def _output_digest(path):
    from .checkpoint import CheckpointManifest
    root = path.parent
    required = ("config.json", "model.safetensors.index.json", "quantization.json",
                "quantization_report.json")
    if not all((root / name).is_file() for name in required):
        raise ValueError("quantized output metadata is incomplete")
    files = [p for p in _files(root) if p != path]
    checkpoint = CheckpointManifest.from_path(root)
    if checkpoint.errors or not checkpoint.tensors:
        raise ValueError("quantized output shards do not match the index")
    return _digest(root, files)


def write_quantization_cache_manifest(path, cache_key, inputs):
    path = Path(path)
    payload = {
        "schema_version": QUANTIZATION_CACHE_SCHEMA_VERSION,
        "complete": True,
        "cache_key": str(cache_key),
        "inputs": dict(inputs),
        "outputs_sha256": _output_digest(path),
    }
    # Never publish a partially written completion record.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                    delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return payload


def valid_quantization_cache(path, cache_key):
    from .checkpoint import _unique_json_object
    path = Path(path)
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        if (not isinstance(value, dict)
                or value.get("schema_version") != QUANTIZATION_CACHE_SCHEMA_VERSION
                or value.get("complete") is not True or value.get("cache_key") != cache_key
                or not isinstance(value.get("inputs"), dict)):
            return False
        actual_key, inputs = quantization_cache_key(**value["inputs"])
        return (actual_key == cache_key and inputs == value["inputs"]
                and value.get("outputs_sha256") == _output_digest(path))
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        return False
