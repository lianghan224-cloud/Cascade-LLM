"""Source dependencies for reusing T08 receipts. Never import the compared build.

Trace each authenticated source archive separately. The v1 hash map on its own
is diagnostic only. Never use the reviewer's own modules as the dependency
graph of a compared build, even for an admission with no numerical rows.
"""
import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import re


def _tools(*names):
    return frozenset("tools/" + n + ".py" for n in names)


# Process boundaries and public entry points, not a list of their helpers.
_LOCAL = _tools("run_llama31", "qwen_single_cuda_service", "serve_gloo_pp_cpu")
_COMMON = _tools("practical_quality", "practical_score", "practical_device", "release_d2_evidence",
                 "t07_selection", "t07_scenes", "t08_policy", "t08_regression", "t08_reference_check",
                 "t08_l3", "t08_l3_score", "t08_l3_replay", "t08_chain", "t08_model", "serve_hf_reference")
_FORMAL = _tools("t08_worker", "t08_cpu", "t08_score", "t08_archive", "t08_review", "t08_large_review",
                 "t08_replay", "t08_select", "t08_campaign", "t08_actors")
# These commands run the CPU test suite itself, outside model execution and
# adjudication. An explicit registration or import still takes precedence.
_TEST_DRIVERS = _tools("run_cpu_file", "run_cpu_matrix", "run_cpu_profile", "run_cpu_loopback")


def _edges(raw):
    """Follow local imports (including lazy ones), module names and child CLIs."""
    names = set()
    dynamic = False
    for node in ast.walk(ast.parse(raw)):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = node.module or ""
            if node.level:
                package = "tools." + package if package else "tools"
            if package == "tools":
                names.update("tools." + a.name for a in node.names)
            else:
                names.add(package)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if value.startswith(("tools.", "tools/")):
                names.add(value.replace("/", "."))
        elif isinstance(node, ast.Call):
            func = getattr(node.func, "attr", getattr(node.func, "id", None))
            if node.args and isinstance(node.args[0], ast.Constant):
                target = node.args[0].value
                if func == "invoke" and isinstance(target, str) and re.match(r"t[0-9]+_", target):
                    names.add("tools." + target)
                if func == "with_name" and isinstance(target, str) and target.endswith(".py"):
                    names.add("tools." + target[:-3])
            if func in {"import_module", "__import__", "run_module", "run_path", "spec_from_file_location"}:
                if func == "spec_from_file_location" or not node.args or not isinstance(node.args[0], ast.Constant):
                    dynamic = True
    # tools is a flat package. Non-flat, non-Python, or new package members
    # are conservatively handled by the change gate, never read as file paths.
    return _tools(*(n.split(".")[1] for n in names if re.fullmatch(r"tools\.\w+(\.\w+)*", n))), dynamic


@lru_cache(maxsize=512)
def _inspect(name):
    """Read only this reviewer's own flat package, including a zip-imported wheel."""
    if not re.fullmatch(r"tools/[A-Za-z_]\w*\.py", name):
        return None
    try:
        raw = __loader__.get_data(str(Path(__file__).with_name(name.split("/")[1])))
        edges, unknown = _edges(raw)
    except (AttributeError, OSError, ImportError, ValueError, TypeError, SyntaxError, RecursionError):
        return None
    return hashlib.sha256(raw).hexdigest(), edges, unknown


def _closure(roots, old, new):
    pending = set(roots)
    seen = set()
    uncertain = False
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        source = _inspect(name)
        if source is None:
            uncertain = True
            continue
        fingerprint, edges, dynamic = source
        if dynamic or old.get(name) != fingerprint or new.get(name) != fingerprint:
            uncertain = True
        pending.update(edges - seen)
    return seen, uncertain


def inheritance_changes(case, old, new, *, snapshots=None):
    """Report differences in either dependency closure. A hash-only call cannot approve reuse."""
    declared = set(case["dependencies"])
    delta = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    changed = (declared & delta) | (declared - old.keys()) | (declared - new.keys())
    runtime = bool(case["rows"]) or case["identity"]["phase"] == "execution"
    roots = declared.copy()
    if runtime:
        # The product can select providers at runtime. Preserve the original
        # phase-wide execution and scorer obligations in addition to tracing.
        changed.update(k for k in delta if k.startswith("layer_streaming/") or
                       k in _COMMON | _FORMAL | _LOCAL)
        roots.update(_COMMON)
        if not declared.intersection(_LOCAL) or declared.intersection(_FORMAL):
            roots.update(_FORMAL)
        roots.update(_LOCAL)
    changed.update(delta & _tools("t08_regression", "t08_dependencies", "t08_policy"))
    if snapshots is not None:
        before, after = snapshots
        # A build's hash list need not repeat every external source asset. The
        # independently pinned archives bind those bytes, including additions.
        extra = {p for p in before.files.keys() | after.files.keys()
                 if before.files.get(p) != after.files.get(p)} - delta
        # An unregistered checksum index may change solely because a README
        # changed. Check the differing rows against the actual document bytes.
        # Explicit imports or reads of the index still take precedence.
        docs = {p for p in extra if _documentation_index(p, before.files, after.files)}
        delta.update(extra)
        for graph in snapshots:
            changed.update(graph.affected(roots, case["identity"]["entry"], delta, docs))
        return sorted(changed)
    # Legacy hash-only diagnostics. Do not treat a non-tool root as an empty graph.
    # Even the diagnostic helper reports known omissions on a trace with matching
    # entry bytes. A negative here is never proof of either physical inventory.
    pending, seen = set(roots), set()
    while pending:
        name = pending.pop()
        seen.add(name)
        item = _inspect(name)
        if item is not None and old.get(name) == new.get(name) == item[0]:
            for child in item[1] - seen:
                if child not in old and child not in new and _inspect(child) is not None:
                    changed.add(child)
                else:
                    pending.add(child)
    candidates = {n for n in delta - changed
                  if n.startswith(("tools/", "layer_streaming/"))
                  or not n.lower().endswith((".md", ".rst"))}
    if not candidates:
        return sorted(changed)
    reachable, uncertain = _closure(roots | {"tools/__init__.py"}, old, new)
    for name in candidates:
        if name in reachable:
            changed.add(name)
        elif name not in _TEST_DRIVERS and (
                uncertain or name not in old or name not in new or _inspect(name) is None):
            changed.add(name)
    return sorted(changed)


_PACKAGES = ("tools", "layer_streaming")
_RULES = ("pyproject.toml", "deployment/docker/versions.env")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _member(name, seen):
    # Never extract compared sources. Reject aliases even on case-insensitive hosts.
    from pathlib import PurePosixPath
    path = PurePosixPath(name)
    key = name.casefold()
    if (not path.parts or name != path.as_posix() or path.is_absolute() or
            ".." in path.parts or ":" in name or "\\" in name or "\0" in name or key in seen or
            any(p.endswith((" ", ".")) for p in path.parts)):
        raise ValueError("ambiguous or duplicate archive path")
    seen.add(key)
    if path.parts[0].casefold() in _PACKAGES and path.parts[0] not in _PACKAGES:
        raise ValueError("ambiguous package name")
    return path.parts[0]


def _source(data, extra, *, trace=False):
    import io
    import stat
    import tarfile
    import zipfile
    source, seen = {}, set()
    wanted = set(_RULES) | set(extra)

    def keep(name, folder, regular):
        root = _member(name, seen)
        if not folder and (root in _PACKAGES or name in wanted or name in ("SOURCE_SHA256SUMS", "NOTICE")):
            if not regular or name in _PACKAGES:
                raise ValueError("non-regular source member "+name)
            return True
        # Assets beyond the packages can be dependencies of a registered
        # source entry. Do not extract, import, or dereference archive paths.
        return trace and not folder and regular

    stream = io.BytesIO(data)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            for item in archive.infolist():
                name = item.orig_filename
                kind = stat.S_IFMT(item.external_attr >> 16)
                folder = item.is_dir()
                if name != item.filename or (folder and kind not in (0, stat.S_IFDIR)):
                    raise ValueError("invalid source member")
                if keep(name[:-1] if folder else name, folder, kind in (0, stat.S_IFREG)):
                    source[name] = archive.read(item)
    else:
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:*") as archive:
            for item in archive:
                if keep(item.name, item.isdir(), item.isfile()):
                    source[item.name] = archive.extractfile(item).read()
    missing = wanted - source.keys()
    if missing:
        raise ValueError("missing source member "+min(missing))
    return source



def _documentation_index(path, before, after):
    if not (path in before and path in after and before[path][:64].isalnum()
            and before[path][64:66] == after[path][64:66] == b"  "):
        return False
    left, right = before[path].splitlines(True), after[path].splitlines(True)
    if len(left) != len(right):
        return False
    for x, y in zip(left, right):
        if x == y:
            continue
        if x[64:] != y[64:] or x[64:66] != b"  ":
            return False
        doc = x[66:].rstrip(b"\r\n").decode("utf8", "replace")
        if (not doc.lower().endswith((".md", ".rst")) or doc not in before or doc not in after
                or x[:64] != _sha(before[doc]).encode() or y[:64] != _sha(after[doc]).encode()):
            return False
    return True


_LOADERS = {"import_module", "__import__", "run_module", "run_path", "spec_from_file_location",
            "SourceFileLoader", "load_module", "invoke", "find_spec"}
_READERS = {"open", "read_binary", "get_resource_reader",
            "glob", "rglob", "iterdir", "listdir", "scandir", "read_text", "read_bytes",
            "get_data", "open_binary", "open_text", "is_file", "exists"}


@lru_cache(maxsize=1024)
def _imports(path, raw):
    """Read literal imports from these archive bytes, never the reviewer's import path."""
    from importlib.util import resolve_name
    base = path.rpartition("/")[0].replace("/", ".")
    tree = ast.parse(raw.decode("utf-8-sig"), filename=path)
    targets, exposed, optional = set(), set(), set()
    modules, hints, unknown = set(), set(), set()
    aliases = {item.asname: item.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
               for item in node.names if item.asname and item.name in _LOADERS | _READERS}
    direct = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            caught = {n.id for handler in node.handlers if handler.type
                      for n in ast.walk(handler.type) if isinstance(n, ast.Name)}
            if caught.intersection(("ImportError", "ModuleNotFoundError")):
                optional.update(n for child in node.body for n in ast.walk(child))
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            exposed.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            exposed.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            exposed.update(item.asname or item.name.split(".")[0] for item in node.names)
            if isinstance(node, ast.Import):
                refs = {(item.name, None) for item in node.names}
            else:
                name = node.module or ""
                if node.level:
                    name = resolve_name("." * node.level + name, base)
                refs = {(name, item.name) for item in node.names}
            # An optional provider can appear, disappear or be replaced without
            # changing the import site. It is an edge, not a required member.
            for name, attr in refs:
                modules.add(name)
                if attr and attr != "*":
                    modules.add(name+"."+attr)
            if node not in optional:
                targets.update(refs)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if value and "\n" not in value:
                hints.add(value)
        elif (isinstance(node, (ast.Attribute, ast.Name)) and isinstance(node.ctx, ast.Load)
              and node not in direct):
            # The callable escaped its import site (assignment, callback, table,
            # partial, return, ...). Its eventual argument cannot be inferred.
            name = node.attr if isinstance(node, ast.Attribute) else node.id
            name = aliases.get(name, name)
            if name in _LOADERS:
                unknown.add("module")
            if name in _READERS:
                unknown.add("data")
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            name = aliases.get(name, name)
            if name in _LOADERS:
                arg = node.args[0] if node.args else None
                if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                    unknown.add("module")
                elif name == "invoke":
                    modules.add("tools."+arg.value)
                elif name in {"spec_from_file_location", "SourceFileLoader"}:
                    # The first argument here is a name, not the physical file.
                    unknown.add("module")
                elif arg.value.startswith("."):
                    package = node.args[1] if len(node.args) > 1 else None
                    if isinstance(package, ast.Constant) and isinstance(package.value, str):
                        try:
                            modules.add(resolve_name(arg.value, package.value))
                        except ImportError:
                            unknown.add("module")
                    elif getattr(package, "id", None) != "__package__":
                        unknown.add("module")
            elif name in {"exec", "eval", "exec_module", "entry_points", "iter_modules"}:
                unknown.add("module")
            elif name in _READERS:
                unknown.add("data")
            elif name == "getattr" and len(node.args) >= 2:
                value = getattr(node.args[1], "value", None)
                if value in _LOADERS:
                    unknown.add("module")
                if value in _READERS:
                    unknown.add("data")
    local = {(m, attr) for m, attr in targets if m.partition(".")[0] in _PACKAGES}
    return local, exposed, modules, hints, unknown


class _Snapshot:
    """Archive-local edges. Expand package initialization and both sides of optional loads."""

    def __init__(self, files, scripts):
        self.files = files
        self.scripts = scripts
        self.edges = {}
        self.members = {}
        for name in files:
            self.members.setdefault(name.rsplit("/", 1)[-1], set()).add(name)

    def modules(self, dotted):
        # Include all executed package initializers, including the parent of a
        # registered submodule. A module/package replacement is visible too.
        parts = dotted.split(".")
        paths = set()
        for i in range(1, len(parts)+1):
            name = "/".join(parts[:i])
            for candidate in (name+".py", name+"/__init__.py"):
                if candidate in self.files:
                    paths.add(candidate)
        return paths

    def references(self, path):
        if path in self.edges:
            return self.edges[path]
        edges, opaque = set(), set()
        if path.endswith(".py"):
            try:
                _, _, imports, literals, unknown = _imports(path, self.files[path])
            except (SyntaxError, ValueError, ImportError, RecursionError):
                # An external registered script can be outside packaged Python.
                imports, literals, unknown = (), (), {"module", "data"}
            opaque.update(unknown)
            package = path.rpartition("/")[0].replace("/", ".")
            for name in (*imports, package):
                edges.update(self.modules(name))
            for value in literals:
                # Also follow paths, data basenames, subprocess CLIs, lazy and
                # string-selected modules. Never resolve on the reviewer's disk.
                name = value.replace("\\", "/").rsplit("/", 1)[-1]
                edges.update(self.members.get(name, ()))
                module = value.partition(":")[0].replace("/", ".")
                if module.startswith("."):
                    from importlib.util import resolve_name
                    try:
                        module = resolve_name(module, package)
                    except ImportError:
                        continue
                if re.fullmatch(r"\w+(\.\w+)*", module):
                    edges.update(self.modules(module))
        else:
            # Configuration, native or opaque data can itself choose a provider
            # or reference another asset without a Python import statement.
            opaque.update(("module", "data"))
        self.edges[path] = edges, opaque
        return edges, opaque

    def affected(self, roots, entry, delta, docs):
        pending = roots.intersection(self.files)
        # Some plans use a plain label, others an explicit module, file or
        # published script. The latter is a root even if only a helper is named.
        name = self.scripts.get(entry, entry).partition(":")[0]
        pending.update(self.modules(name.removesuffix(".py").replace("/", ".")))
        seen, opaque = set(), set()
        while pending:
            path = pending.pop()
            if path in seen:
                continue
            seen.add(path)
            children, unknown = self.references(path)
            opaque.update(unknown)
            pending.update(children - seen)
        changed = seen & delta
        missing = not roots.issubset(self.files)
        for path in delta - changed - docs:
            if path.partition("/")[0] not in _PACKAGES and path.lower().endswith((".md", ".rst")):
                continue
            # Missing implicit runtime roots on historical snapshots cannot
            # establish that a helper is irrelevant to execution.
            if missing and path not in _TEST_DRIVERS:
                changed.add(path)
            elif "module" in opaque and path.endswith((".py", ".so", ".pyd")):
                changed.add(path)
            elif "data" in opaque and not path.endswith(".py"):
                changed.add(path)
        return changed


def _local_modules(source, code):
    modules, packages, imports = set(), {}, set()
    for path in code:
        parts = path[:-3].split("/")
        targets, exports, *_ = _imports(path, source[path])
        imports.update(targets)
        if parts[-1] == "__init__":
            parts.pop()
            packages[".".join(parts)] = exports
        modules.update(".".join(parts[:i]) for i in range(1, len(parts)+1))
    for module, attr in imports:
        if module not in modules:
            raise ValueError("missing imported module "+module)
        if (module in packages and attr not in (None, "*") and attr not in packages[module]
                and module+"."+attr not in modules):
            raise ValueError("missing package import "+module+"."+attr)
    # Legacy snapshots have older generated checksums. The list is a positive
    # witness only: it must not let a file disappear from both source and wheel.
    for row in source.get("SOURCE_SHA256SUMS", b"").decode().splitlines():
        _, sep, path = row.partition("  ")
        if sep and path.partition("/")[0] in _PACKAGES and path not in source:
            raise ValueError("listed source member absent "+path)


def _inventory(source, wheel, extra, expected=None, snapshots=None):
    """Bind the hash and parsed view to the same immutable bytes, never to a path."""
    import io
    import stat
    import zipfile
    from email.parser import BytesParser
    from fnmatch import fnmatchcase
    from .t08_deployment import wheel_contract
    try:
        import tomllib
    except ImportError:
        from pip._vendor import tomli as tomllib

    def read(path, key):
        if not path or Path(path).is_symlink() or not Path(path).is_file():
            raise ValueError("missing physical "+key)
        data = Path(path).read_bytes()
        value = _sha(data)
        if expected is not None and value != expected[key]:
            raise ValueError("wrong "+key+" digest")
        return data, value

    extra = set(extra)
    raw, snapshot = read(source, "source")
    files = _source(raw, extra, trace=snapshots is not None)
    del raw
    package = {p for p in files if p.partition("/")[0] in _PACKAGES}
    code = {p for p in package if p.endswith(".py")}
    project = tomllib.loads(files["pyproject.toml"].decode())
    rules = project["tool"]["setuptools"]
    find = rules["packages"]["find"]
    includes, excludes = find.get("include", ["*"]), find.get("exclude", [])
    if (find.get("where", ["."]) != ["."] or "package-dir" in rules or
            type(includes) is not list or type(excludes) is not list or
            not all(name+"/__init__.py" in code for name in _PACKAGES)):
        raise ValueError("missing package or unsupported discovery rule")
    for path in code:
        module = path.rsplit("/", 1)[0].replace("/", ".")
        if (not any(fnmatchcase(module, p) for p in includes) or
                any(fnmatchcase(module, p) for p in excludes)):
            raise ValueError("excluded Python member "+path)
    _local_modules(files, code)
    versions = tuple(line.strip() for line in files[_RULES[1]].decode().splitlines()
                     if line.strip() and not line.lstrip().startswith("#"))
    data, wheel_hash = read(wheel, "wheel")
    with zipfile.ZipFile(io.BytesIO(data)) as wh:
        seen = set()
        for item in wh.infolist():
            _member(item.orig_filename, seen)
            if (item.orig_filename != item.filename or item.is_dir() or
                    stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError("invalid wheel member")
        record, = (p for p in wh.namelist() if p.endswith(".dist-info/RECORD"))
        stem = record[:-len(".dist-info/RECORD")]
        payload = wheel_contract(wh, files.__getitem__, code, stem+"-py3-none-any.whl",
                                 archived=expected is not None)
        if not payload <= package:
            raise ValueError("unexpected package data")
        meta = BytesParser().parsebytes(wh.read(stem+".dist-info/METADATA"))
        # A README-only rebuild can change the metadata body, never these fields.
        policy = (project, versions,
                  tuple(sorted(meta.get_all("Requires-Dist", []))),
                  tuple(meta.get_all("Requires-Python", [])))
    result = dict(source=snapshot, wheel=wheel_hash,
                  files={key: _sha(files[key]) for key in sorted(package | extra)})
    if snapshots is not None:
        snapshots.append(_Snapshot(files, project["project"].get("scripts", {})))
    return result, policy, len(payload)


def build_inventory(source, wheel, *, extra=()):
    """Get the v1 source/wheel/files fields. Add independently verified device and environment."""
    return _inventory(source, wheel, extra)[0]


def inventory_proof(build, source, wheel, *, snapshots=None):
    """An incomplete build only blocks inherited cases. Do not hide unrelated replay verdicts."""
    try:
        files = build["files"]
        actual, policy, count = _inventory(source, wheel, files.keys(), build, snapshots)
        mismatch = sorted(k for k, v in actual["files"].items() if files.get(k) != v)
        if mismatch:
            raise ValueError("incomplete or incorrect source inventory: "+mismatch[0])
        return dict(verified=True, sources=len(files), payload=count), policy
    except Exception as exc:
        # Malformed inputs can raise different parser and decompressor errors.
        # Fail closed, including on unavailable reviewer dependencies.
        return dict(verified=False, error=type(exc).__name__+": "+str(exc)[:256]), None
