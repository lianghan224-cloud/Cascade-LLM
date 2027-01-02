"""Read-only pre-install capacity check. No credentials, workers, or downloads.

Use an independently pinned plan and capacity evidence. This never substitutes
for kit verification or the live reservation checks. An optional model_cache
in a prepare or capacity plan separates model storage from the wheel media.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _count(value, positive=False):
    _need(type(value) is int and value >= int(positive), "unknown or invalid byte count")
    return value


def _label(value):
    _need(isinstance(value, str) and value.strip(), "empty identifier")
    return value


def _fields(row, names, optional=()):
    _need(isinstance(row, dict) and set(names) <= set(row) <= set(names).union(optional),
          "incomplete or unknown budget fields")


def peak(volumes, phases, items, floors=()):
    """Inclusive lifetimes. Free is observed after all existing allocations."""
    _need(isinstance(volumes, dict) and volumes and isinstance(phases, (list, tuple)) and phases,
          "empty budget")
    _need(len({_label(p) for p in phases}) == len(phases), "duplicate phase")
    table = {}
    for key, info in volumes.items():
        _fields(info, ("used", "free", "reserve"))
        for v in info.values():
            _count(v)
        table[_label(key)] = {p: dict(added=0, reserve=info["reserve"]) for p in phases}
    seen = set()
    for row in items:
        _fields(row, ("name", "volume", "first", "last", "bytes"))
        key = _label(row["volume"])
        name = _label(row["name"])
        _need(key in table and name not in seen, "unknown volume or repeated allocation")
        seen.add(name)
        i, j = phases.index(row["first"]), phases.index(row["last"])
        _need(i <= j, "backwards lifetime")
        for phase in phases[i:j+1]:
            table[key][phase]["added"] += _count(row["bytes"])
    for row in floors:
        _fields(row, ("volume", "phase", "bytes"))
        key, phase = _label(row["volume"]), _label(row["phase"])
        _need(key in table and phase in table[key], "unknown reserve target")
        cell = table[key][phase]
        cell["reserve"] = max(cell["reserve"], _count(row["bytes"]))
    reports, short = {}, []
    for key, stages in table.items():
        for cell in stages.values():
            cell["required"] = cell["added"] + cell["reserve"]
        required = max(c["required"] for c in stages.values())
        margin = volumes[key]["free"] - required
        reports[key] = dict(volumes[key], stages=stages, required=required, margin=margin)
        if margin < 0:
            short.append(f"{key} short by {-margin} bytes")
    _need(not short, ", ".join(short))
    return dict(volumes=reports, qualification=False)


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pairs(pairs):
    _need(len(dict(pairs)) == len(pairs), "ambiguous JSON")
    return dict(pairs)


def _read(path, digest):
    raw = Path(path).read_bytes()
    _need(hashlib.sha256(raw).hexdigest() == digest, "budget input digest mismatch")
    return json.loads(raw, object_pairs_hook=_pairs)


def _abs(value):
    p = Path(value)
    _need(p.is_absolute() and ".." not in p.parts, "need physical absolute path")
    # Refuse aliases before resolving or descending through them.
    for parent in reversed(p.parents):
        _need(not parent.is_symlink(), "linked path component")
    _need(not p.is_symlink() and p == p.resolve(), "need physical absolute path")
    return p


def _segment(value):
    _need(Path(_label(value)).name == value and value not in (".", ".."), "unsafe lock member")
    return value


def _member(path, pin):
    size = _count(pin["bytes"], True)
    digest = pin["sha256"]
    _need(len(digest) == 64 and bytes.fromhex(digest).hex() == digest, "invalid member pin")
    _abs(path)
    if not path.exists():
        return None
    st = path.stat()
    _need(path.is_file() and st.st_nlink == 1 and st.st_size == size and _digest(path) == digest,
          "linked or wrong cached member")
    return st.st_dev, st.st_ino


def _dependencies(deps):
    _need(deps and isinstance(deps, dict), "missing dependencies")
    pins = {Path("wheelhouse") / _segment(d["filename"]): d for d in deps.values()}
    _need(len(pins) == len(deps) and all(p.suffix == ".whl" for p in pins),
          "duplicate or invalid dependency")
    return pins


def _selected(pins, models, families):
    _need(isinstance(families, list) and families and len(families) == len(set(families))
          and set(families) <= {"llama", "qwen"}, "invalid preparation scope")
    dirs = {}
    for family in families:
        entry = models[family]
        folder = _segment(entry["name"])
        # The deployment kit also forbids a selected name aliasing any other family.
        _need(entry["files"] and all(key == family or other.get("name") != folder
                                    for key, other in models.items()), "missing pins or aliased family")
        dirs[family] = folder
        for name, pin in entry["files"].items():
            pins[Path("models") / folder / _segment(name)] = pin
    return dirs


def _document(spec):
    _fields(spec, ("path", "sha256"))
    return _read(_abs(spec["path"]), spec["sha256"])


def _exact(folder, names):
    _abs(folder)
    if not folder.exists():
        return
    _need(folder.is_dir(), "bad media directory")
    for p in folder.iterdir():
        _need(not p.is_symlink() and p.is_file() and p.name in names and p.stat().st_nlink == 1,
              "unexpected or linked media member")


def _separate(a, b):
    return (not a.is_relative_to(b) and not b.is_relative_to(a)
            and not (a.exists() and b.exists() and a.samefile(b)))


def _sources(data, wheels, install=None):
    """Bind each locked namespace once. No search or fallback across roots."""
    models = _abs(data["model_cache"]) if "model_cache" in data else wheels
    if wheels is not None and models != wheels:
        _need(_separate(wheels, models), "overlapping media roots")
    for root in {wheels, models} - {None}:
        _need(not root.exists() or root.is_dir(), "bad media root")
        if install is not None:
            _need(_separate(root, install), "cache overlaps install")
    return {"wheelhouse": wheels, "models": models}


def materials(data, stage):
    """Validate independent media for the named operation, never authorize a launch."""
    _need(stage in ("install", "prepare"), "explicit media stage required")
    fields = ("root", "dependencies")
    if stage == "install":
        _fields(data, fields)
    else:
        _fields(data, fields + ("models", "families"), optional=("model_cache",))
    roots = _sources(data, _abs(data["root"]))
    pins = _dependencies(_document(data["dependencies"]))
    families = []
    if stage == "prepare":
        families = data["families"]
        _selected(pins, _document(data["models"]), families)
    # Never enumerate the parent models directory. Traverse only selected namespaces.
    for folder in {p.parent for p in pins}:
        _exact(roots[folder.parts[0]] / folder, {p.name for p in pins if p.parent == folder})
    missing, verified = [], []
    for rel, pin in pins.items():
        if _member(roots[rel.parts[0]] / rel, pin) is None:
            missing.append(str(rel))
        else:
            verified.append(str(rel))
    _need(not missing, "missing offline material: " + ", ".join(missing))
    return dict(stage=stage, families=families, verified=verified,
                verified_bytes=sum(p["bytes"] for p in pins.values()), unavailable_offline=[],
                qualification=False, launches=0)


def _locks(plan, families):
    pins = _dependencies(_document(plan["dependencies"]))
    dirs = _selected(pins, _document(plan["models"]), families)
    return pins, _document(plan["bounds"]), dirs


def _existing(directory, proof):
    """A separately approved complete inventory of the final location, never a cache hit."""
    _fields(proof, ("action", "files"))
    files = proof["files"]
    _need(proof["action"] == "reuse" and isinstance(files, dict) and files, "unproven zero increment")
    _need(_abs(directory).is_dir(), "missing settled directory")
    seen = set()
    for path in directory.rglob("*"):
        _need(not path.is_symlink(), "linked settled member")
        if path.is_dir():
            continue
        rel = path.relative_to(directory).as_posix()
        _need(path.is_file() and rel in files and path.stat().st_nlink == 1, "unexpected settled member")
        pin = files[rel]
        _fields(pin, ("bytes", "sha256"))
        _need(path.stat().st_size == _count(pin["bytes"]) and _digest(path) == pin["sha256"],
              "settled member changed")
        seen.add(rel)
    _need(seen == set(files), "missing settled members")
    return len(seen)



def assess(plan):
    """One or two ordered 8B families. Explicit bounds include filesystem overhead."""
    _fields(plan, ("families", "dependencies", "models", "bounds", "root", "cache", "kit",
                   "tmp", "reserve", "runs"), optional=("model_cache",))
    families = plan["families"]
    pins, bounds, directories = _locks(plan, families)
    _fields(plan["runs"], families)
    _fields(bounds["runs"], families)
    _label(bounds["basis"])
    _need(bounds["dependencies"] == plan["dependencies"]["sha256"]
          and bounds["models"] == plan["models"]["sha256"], "bounds for different locks")
    root, kit, tmp = (_abs(plan[k]) for k in ("root", "kit", "tmp"))
    roots = _sources(plan, _abs(plan["cache"]) if plan["cache"] is not None else None, root)
    _need(not kit.is_relative_to(root) and not root.is_relative_to(kit), "kit overlaps install")
    volumes, mounts, items, floors, inventory = {}, {}, [], [], []
    reserve = _count(plan["reserve"])
    phases = ["stage", "import", "checkout", "install", "models", "bind", "audit"]
    for family in families:
        phases += [family + "/start", family + "/run", family + "/export"]
    phases.append("exit")

    def locate(path):
        here = _abs(path)
        while not here.exists():
            here = here.parent
        _need(here.is_dir(), "not a directory")
        dev = str(here.stat().st_dev)
        block = _count(os.statvfs(here).f_frsize, True)
        if dev not in volumes:
            now = shutil.disk_usage(here)
            volumes[dev] = dict(used=now.used, free=now.free, reserve=reserve)
        mounts[str(path)] = dict(volume=dev, unit=block)
        return dev, block

    def add(name, directory, start, size, last="exit"):
        dev, unit = locate(directory)
        n = _count(size, True)
        items.append(dict(volume=dev, name=name, first=start, last=last,
                          bytes=((n + unit - 1) // unit) * unit))

    # Missing offline media must be acquired separately. Charge its full
    # footprint even if it would later be copied on the same filesystem.
    for rel, pin in pins.items():
        cache = roots[rel.parts[0]]
        dest = _member(root / rel, pin)
        origin = None
        if dest is not None and cache is not None and _abs(cache / rel).exists():
            _need(not (cache / rel).samefile(root / rel), "writable cache alias")
        if dest is None:
            if cache is not None:
                origin = _member(cache / rel, pin)
                if origin is None:
                    add("media/" + str(rel), (cache / rel).parent, "stage", pin["bytes"])
            # With split media, setup imports only wheels. Scoped prepare copies
            # the models after setup, before checking the remaining-space floor.
            start = "models" if cache != roots["wheelhouse"] else "import"
            add("install/" + str(rel), (root / rel).parent, start, pin["bytes"])
        inventory.append(dict(path=str(rel), size=pin["bytes"], installed=dest, source=origin))
    # Bounds are *increments*, except per-copy suite and independently
    # bounded transient working sets. Reserve metadata on each used device.
    existing = bounds.get("existing", {})
    settled = {}
    _need(isinstance(existing, dict), "invalid settled inventory")

    def fixed(key, directory, start, name):
        size = _count(bounds[key])
        if size:
            add(name, directory, start, size)
            return
        _need(key in existing, "missing evidence for zero increment")
        settled[key] = _existing(directory, existing[key])
        dev, _ = locate(directory)
        items.append(dict(volume=dev, name=name, first=start, last="exit", bytes=0))

    fixed("kit", kit, "stage", "kit")
    fixed("source", root / "src", "checkout", "source")
    fixed("c8", root / "c8", "checkout", "baseline")
    add("checkout scratch", root, "checkout", bounds["checkout_tmp"], "checkout")
    fixed("venv", root / "venv", "install", "venv")
    add("pip scratch", tmp, "install", bounds["pip_tmp"], "install")
    fixed("suite", root / "suite-sm89", "bind", "bound suite")
    _need(set(settled) == set(existing), "unexpected settled declaration")
    suite_tmp = _count(bounds.get("suite_tmp", bounds["suite"]), True)
    add("suite scratch", root, "bind", max(suite_tmp, bounds["suite"]), "bind")
    # t08_deploy_check.offline verifies a temporary bare copy of the
    # bundle under root, while both checkouts and the bound suite persist.
    add("offline unbundle", root, "audit", bounds["audit_tmp"], "audit")
    add("teardown", tmp, "exit", bounds["cleanup"], "exit")
    for family in families:
        # kit.models checks strictly greater than remaining + 65 GiB.
        # All imported files already count above. This is a momentary floor.
        dev, _ = locate(root / "models" / directories[family])
        floors.append(dict(volume=dev, phase="models", bytes=(65 << 30) + 1))
        row = bounds["runs"][family]
        raw = _abs(plan["runs"][family]["raw"])
        export = _abs(plan["runs"][family]["export"])
        floors.append(dict(volume=locate(raw)[0], phase=family + "/start",
                           bytes=_count(row["run_start_bytes"], True)))
        add(family + "/raw", raw, family + "/run", row["planned_raw_bytes"])
        # Failed and successful export of one attempt are exclusive.
        size = max(_count(row["export_bytes"], True), _count(row["incident_bytes"], True))
        add(family + "/archive", export, family + "/export", size)
        for directory, phase in ((raw, "/run"), (export, "/export")):
            floors.append(dict(volume=locate(directory)[0], phase=family + phase, bytes=1))
    for dev in volumes:
        items.append(dict(name="metadata/" + dev, volume=dev, first="stage", last="exit",
                          bytes=_count(bounds["metadata_per_volume"], True)))
    schedule = dict(volumes=volumes, phases=phases, items=items, floors=floors)
    missing = [r["path"] for r in inventory if r["installed"] is None and r["source"] is None]
    return dict(peak(**schedule), settled=settled, unavailable_offline=missing, schedule=schedule, mounts=mounts, inventory=inventory,
                basis=bounds["basis"], families=families)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path)
    source.add_argument("--schedule", type=Path)
    source.add_argument("--materials", type=Path)
    parser.add_argument("--stage", choices=("install", "prepare"))
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        _need(bool(args.stage) == bool(args.materials), "stage requires a materials plan")
        data = _read(args.plan or args.schedule or args.materials, args.sha256)
        if args.materials:
            result = materials(data, args.stage)
        else:
            result = assess(data) if args.plan else peak(**data)
    except (KeyError, TypeError, ValueError, OSError, AttributeError, RuntimeError) as exc:
        parser.error(f"capacity undetermined or insufficient: {exc}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
