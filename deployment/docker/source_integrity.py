"""Canonical checkout/Docker source integrity, with no project or CUDA imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile

CHECKSUMS = ("SOURCE_SHA256SUMS", "TEST_SHA256SUMS")
LAYOUT = "DOCKER_SOURCE_LAYOUT.json"
SEAL_FILES = (*CHECKSUMS, LAYOUT)
SOURCE_DIRS = frozenset((".github", "benchmarks", "configs", "deployment",
                        "docker", "layer_streaming", "providers", "requirements", "scripts", "tools"))
SOURCE_FILES = frozenset((".dockerignore", ".env.example", "README.md", "NOTICE",
                         "compose.dev.yaml", "compose.yaml", "pyproject.toml",
                         "requirements.cpu.lock", "requirements.lock"))
SKIP_DIRS = frozenset(("__pycache__", "_build", ".pytest_cache", ".mypy_cache",
                       ".ruff_cache", "build", "dist"))
GENERATED_DIRS = frozenset(("venv", "provider-wheels"))
GENERATED_FILES = frozenset(("image-manifest.json", "installed-providers.json"))
SAFE_PATH = re.compile(r"[A-Za-z0-9._/-]+\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
MAX_INPUT = 16 * 1024 * 1024


class ContractError(ValueError):
    pass


def _name(value):
    if not isinstance(value, str) or not SAFE_PATH.fullmatch(value):
        raise ContractError("unsupported path spelling: {!r}".format(value))
    p = PurePosixPath(value)
    if p.is_absolute() or value != p.as_posix() or value == "." or ".." in p.parts:
        raise ContractError("noncanonical relative path: " + value)
    return value


def _bucket(name):
    top = name.split("/", 1)[0]
    if top == "tests" and top != name:
        return CHECKSUMS[1]
    if top in SOURCE_DIRS and top != name or name in SOURCE_FILES:
        return CHECKSUMS[0]
    raise ContractError("path is outside the declared source/test scope: " + name)


def _excluded(name):
    parts = PurePosixPath(name).parts
    return (any(x in SKIP_DIRS or x.endswith(".egg-info") for x in parts)
            or name.endswith((".pyc", ".pyo")))


def _path_inventory(root, strict=None):
    entries = set()
    if strict:
        for p in root.iterdir():
            if strict == "runtime" and p.name in GENERATED_DIRS | GENERATED_FILES:
                if (p.is_symlink() or
                    (not p.is_dir() if p.name in GENERATED_DIRS else not p.is_file())):
                    raise ContractError("invalid image-generated entry: " + p.name)
                continue
            if p.name in SOURCE_DIRS | {"tests"}:
                if p.is_symlink() or not p.is_dir():
                    raise ContractError("source root directory is not real: " + p.name)
            elif p.name not in SOURCE_FILES | set(SEAL_FILES):
                raise ContractError("unexpected entry in image source root: " + p.name)
    for name in SOURCE_FILES:
        p = root / name
        if p.exists() or p.is_symlink():
            if p.is_dir():
                raise ContractError("file path is a directory: " + name)
            entries.add(name)
    for top in sorted(SOURCE_DIRS | {"tests"}):
        p = root / top
        if p.is_symlink() or (p.exists() and not p.is_dir()):
            raise ContractError("invalid source root directory: " + top)
        if not p.exists():
            continue
        for base, dirs, files in os.walk(p, followlinks=False, onerror=_raise):
            current = Path(base)
            for name in sorted(list(dirs)):
                child = current / name
                rel = child.relative_to(root).as_posix()
                if child.is_symlink():
                    raise ContractError("directory symlink is not allowed: " + rel)
                if _excluded(rel):
                    if strict:
                        raise ContractError("unexpected build/cache path: " + rel)
                    dirs.remove(name)
            for name in files:
                rel = (current / name).relative_to(root).as_posix()
                if _excluded(rel):
                    if strict:
                        raise ContractError("unexpected build/cache path: " + rel)
                    continue
                entries.add(_name(rel))
    return entries


def _raise(error):
    raise error


def _record(root, name, owned):
    p = root / name
    mode = p.lstat().st_mode
    if stat.S_ISLNK(mode):
        target = os.readlink(p)
        if not SAFE_PATH.fullmatch(target) or PurePosixPath(target).is_absolute():
            raise ContractError("symlink must use a portable relative target: " + name)
        real = p.resolve(strict=True)
        if not real.is_relative_to(root):
            raise ContractError("symlink escapes source root: " + name)
        if real.relative_to(root).as_posix() not in owned or not real.is_file():
            raise ContractError("symlink target must be an owned file: " + name)
        kind = {"target": target}
    elif stat.S_ISREG(mode):
        real = p
        if p.resolve(strict=True) != p:
            raise ContractError("unexpected alternate source path: " + name)
        kind = {"executable": bool(mode & stat.S_IXUSR)}
    else:
        raise ContractError("source path is not a file: " + name)
    if real.stat().st_size > MAX_INPUT:
        raise ContractError("oversize source input: " + name)
    return kind, hashlib.sha256(real.read_bytes()).hexdigest()


def _canonical(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode()


def state(root, *, strict=None):
    owned = _path_inventory(root, strict)
    rows = {filename: [] for filename in CHECKSUMS}
    kinds = {}
    for p in sorted(owned):
        item, digest = _record(root, p, owned)
        kinds[p] = item
        rows[_bucket(p)].append((p, digest))
    if not all(rows.values()):
        raise ContractError("empty source or test inventory")
    manifests = {f: "".join("{}  {}\n".format(h, p) for p, h in data).encode()
                 for f, data in rows.items()}
    manifests[LAYOUT] = _canonical({"schema": 1, "paths": kinds})
    return manifests

def _read_manifests(root):
    result = {}
    for name in SEAL_FILES:
        p = root / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_INPUT:
            raise ContractError("missing or invalid source manifest: " + name)
        result[name] = p.read_bytes()
    return result


def _parse_checksums(data, bucket):
    rows = {}
    for row in data.decode("ascii").splitlines():
        digest, sep, name = row.partition("  ")
        if not sep or not HEX.fullmatch(digest):
            raise ContractError("invalid digest row in " + bucket)
        name = _name(name)
        if _bucket(name) != bucket or name in rows:
            raise ContractError("duplicate or wrong inventory owner for " + name)
        rows[name] = digest
    return rows


def _attestation(manifests):
    return _canonical({
        "schema": 1,
        "manifest_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in manifests.items()}
    })


def verify(root, *, strict=None, stamp=None):
    frozen = _read_manifests(root)
    if stamp is not None:
        if stamp.is_symlink() or not stamp.is_file():
            raise ContractError("missing build source attestation")
        if stamp.read_bytes() != _attestation(frozen):
            raise ContractError("image manifests do not match build attestation")
    live = state(root, strict=strict)
    failures = []
    for f in CHECKSUMS:
        old, now = _parse_checksums(frozen[f], f), _parse_checksums(live[f], f)
        failures.extend("{}: listed file missing: {}".format(f, p)
                        for p in sorted(old.keys() - now.keys()))
        failures.extend("{}: unlisted file: {}".format(f, p)
                        for p in sorted(now.keys() - old.keys()))
        failures.extend("{}: digest mismatch: {}".format(f, p)
                        for p in sorted(old.keys() & now.keys()) if old[p] != now[p])
        if frozen[f] != live[f] and old == now:
            failures.append(f + ": noncanonical manifest")
    if frozen[LAYOUT] != live[LAYOUT]:
        try:
            old = json.loads(frozen[LAYOUT])["paths"]
            now = json.loads(live[LAYOUT])["paths"]
            paths = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
        except (TypeError, KeyError, ValueError, AttributeError):
            paths = []
        failures.append(LAYOUT + ": path type/target/mode mismatch" +
                        (": " + ", ".join(paths[:15]) if paths else ""))
    if failures:
        raise ContractError("\n".join(failures))
    return frozen


def _write_atomic(path, contents):
    if path.is_symlink():
        raise ContractError("will not replace a symlink: " + str(path))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(contents)
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o644)
            temp.replace(path)
        finally:
            if temp.exists():
                temp.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "verify", "attest"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--strict", choices=("context", "runtime"))
    parser.add_argument("--stamp", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.action == "generate":
            if args.strict or args.stamp or args.out:
                raise ContractError("generate only accepts a checkout root and --replace")
            if not args.replace and any((root / f).exists() or (root / f).is_symlink()
                                        for f in SEAL_FILES):
                raise ContractError("refusing to overwrite identity files without --replace")
            for f, data in state(root).items():
                _write_atomic(root / f, data)
        else:
            data = verify(root, strict=args.strict, stamp=args.stamp)
            if args.action == "attest":
                if args.strict != "context" or args.stamp or args.out is None:
                    raise ContractError("attest requires --strict context and --out")
                if args.out.exists():
                    raise ContractError("refusing to overwrite build attestation")
                _write_atomic(args.out, _attestation(data))
        print("source integrity {} OK".format(args.action))
        return 0
    except (ContractError, OSError, UnicodeError, RuntimeError) as exc:
        print("source integrity rejected:\n" + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
