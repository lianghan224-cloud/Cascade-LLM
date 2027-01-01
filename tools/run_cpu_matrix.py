"""Run the versioned CPU profiles serially. Verify every child receipt and ID."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tests/cpu_profiles.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON field")
    return result


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def verify_environments(default, reference):
    """Use the versioned package pins. Two venv binaries can resolve to one symlink target."""
    versions = dict(line.split("=", 1) for line in
                    (ROOT / "deployment/docker/versions.env").read_text().splitlines()
                    if line and not line.startswith("#"))
    pins = dict(line.split("==", 1) for line in
                (ROOT / "requirements/cpu-hf-reference.lock").read_text().splitlines()
                if line and not line.startswith("#"))
    require(Path(default["prefix"]).resolve() != Path(reference["prefix"]).resolve(),
            "HF reference must have its own environment")
    for entry in (default, reference):
        require(entry["packages"]["torch"] == versions["PYTORCH_VERSION"] + "+cpu",
                "expected the locked CPU torch build")
    require(default["packages"]["transformers"] == versions["TRANSFORMERS_VERSION"],
            "default Transformers version mismatch")
    require(all(reference["packages"].get(k) == v for k, v in pins.items()),
            "independent HF package mismatch")


DAILY = "t08_regression"


def declared_ids(module, contents, source):
    ids = sorted(
        f"tests.{module}.{cls.name}.{method.name}"
        for cls in ast.parse(contents, filename=str(source)).body if isinstance(cls, ast.ClassDef)
        for method in cls.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        and method.name.startswith("test")
    )
    require(ids and len(ids) == len(set(ids)), "invalid declaration in " + module)
    return ids


def daily_inventory(config):
    """Bind full T08 and R7.6 modules to the CPU matrix or the supervised Linux job."""
    import shlex
    groups = config["profiles"]
    daily = groups.get(DAILY)
    require(daily and DAILY in config["hf_reference_profiles"], "missing reference CPU profile")
    require(DAILY not in config.get("method_allowlists", {}), "daily modules must run in full")
    flow = (ROOT / ".github/workflows/tests.yml").read_text()
    supervised = [arg.removeprefix("tests.") for line in flow.splitlines() if "-m unittest " in line
                  for arg in shlex.split(line) if arg.startswith("tests.test_t08_")]
    require(set(supervised) == set(config["supervised_t08"]) and len(supervised) == len(set(supervised)),
            "supervised T08 inventory disagrees with workflow")
    observed = [module for modules in groups.values() for module in modules
                if module.startswith(("test_t08_", "test_r76_"))]
    expected = {p.stem for pattern in ("test_t08_*.py", "test_r76_*.py")
                for p in (ROOT / "tests").glob(pattern)}
    covered = observed + supervised
    require(len(covered) == len(set(covered)) and set(covered) == expected,
            "missing or duplicate T08 module: " + str(sorted(expected.symmetric_difference(covered))))
    extra = set(config.get("loopback", {}))
    for profile in config.get("isolated_cpu", {}).values():
        extra.update(profile["methods"])
    require(not expected.intersection(extra), "overlapping CPU scope")
    require(set(daily) <= expected, "unexpected daily profile module")
    declarations = {}
    for module in daily:
        path = ROOT / "tests" / (module + ".py")
        contents = path.read_bytes()
        declarations[module] = dict(sha256=hashlib.sha256(contents).hexdigest(),
                                    ids=declared_ids(module, contents, path))
    return declarations


def plan(config, python, hf_python):
    require(python != hf_python, "independent reference interpreter required")
    groups = config["profiles"]
    lists = config.get("method_allowlists", {})
    references = config["hf_reference_profiles"]
    require(config["schema_version"] == 1 and groups and lists.keys() <= groups.keys()
            and references and set(references) <= groups.keys()
            and len(references) == len(set(references)), "unknown or repeated profile")
    daily_inventory(config)
    owners = set()
    for name, modules in groups.items():
        require(name.isidentifier() and type(modules) is list and modules, "empty or invalid profile")
        allowed = lists.get(name)
        if name in lists:
            require(set(allowed) == set(modules), "method allowlist coverage")
        for module in modules:
            require(module.isidentifier() and module.startswith("test_") and module not in owners,
                    "invalid or repeated module " + module)
            owners.add(module)
            require((ROOT / "tests" / (module + ".py")).is_file(), "missing " + module)
            if allowed is not None:
                methods = allowed[module]
                require(type(methods) is list and methods and len(set(methods)) == len(methods),
                        "empty or repeated selector in " + module)
        yield name, (hf_python if name in references else python), modules


def discover_ids(module, source, interpreter, evidence=None):
    """Run guarded unittest collection separately from the recorded test run."""
    require(module.isidentifier() and module.startswith("test_")
            and source.resolve() == ROOT / "tests" / (module + ".py"), "invalid module for discovery")
    # The suite hook can consistently omit or replace a method in both
    # subprocesses. Independently bind the unfiltered suite to its source.
    # Modules with generated or inherited selections need explicit selectors.
    contents = source.read_bytes()
    declared = declared_ids(module, contents, source)
    # Match run_cpu_profile's guarded child environment, including the selected
    # default or HF interpreter. Never choose an executable from the result.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(ROOT),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with TemporaryDirectory() as temp:
        folder = Path(temp).resolve() / module
        command = [interpreter, "-I", "-B", str(ROOT / "tools/run_cpu_file.py"),
                   module, "--out", str(folder), "--collect-only"]
        try:
            child = subprocess.run(command, cwd=ROOT, env=env, timeout=180, stdout=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("discovery timeout in " + module) from exc
        require(child.returncode == 0, "discovery process failed in " + module)
        row = load(folder / "result.json")
        require(row["status"] == "COLLECTED_NOT_EXECUTED" and row["module"] == module
                and row["python"] == interpreter and row["argv"] == command[3:] and row["cwd"] == str(ROOT)
                and row["module_file"] == row["test_file"] == str(source)
                and row["source_file"] == str(ROOT / "layer_streaming/__init__.py")
                and row["test_sha256"] == sha(source) and row["guard_violations"] == []
                and "primary_error" not in row and row["per_test"] == [] and row["tests_run"] == 0
                and row["production_call_trace"]["sha256"] == sha(folder / "production-calls.json")
                and row["production_call_trace"]["truncated"] is False,
                "invalid discovery receipt in " + module)
        ids = row["test_ids"]
        require(type(ids) is list and ids and all(type(x) is str and x.startswith("tests." + module + ".")
                for x in ids) and len(ids) == len(set(ids)), "empty or repeated discovery in " + module)
        require(source.read_bytes() == contents and ids == declared, "declaration drift in " + module)
        if evidence is not None:
            evidence[module] = dict(python=interpreter, pid=row["pid"], test_sha256=row["test_sha256"],
                                    declared_ids=declared,
                                    test_ids=ids, status=row["status"])
        return ids


def verify_record(row, module, methods, source, trace, *, interpreter=None, discovery=None):
    prefix = "tests." + module + "."
    ids = row["test_ids"]
    results = row["per_test"]
    require(row["module"] == module and row["test_sha256"] == sha(source)
            and row["production_call_trace"]["sha256"] == sha(trace)
            and not row["production_call_trace"]["truncated"], "wrong source or trace for " + module)
    require(type(ids) is list and ids and all(type(x) is str and x.startswith(prefix) for x in ids)
            and type(row["tests_run"]) is int
            and len(set(ids)) == len(ids) == row["tests_run"], "missing or repeated ID for " + module)
    require(row["status"] == "PASS" and row["guard_violations"] == [] and "primary_error" not in row
            and all(type(row[k]) is int and row[k] == 0 for k in ("failures", "errors", "skipped", "expected_failures",
                                        "unexpected_successes"))
            and results == [dict(id=x, status="PASS") for x in ids],
            "incomplete or failing result for " + module)
    if methods is None:
        expected = discover_ids(module, source, interpreter or sys.executable, discovery)
        require(ids == expected and row["test_sha256"] == sha(source), "discovery drift in " + module)
    else:
        require(ids == [prefix + m for m in methods], "selector drift in " + module)
    return ids


def verify_profile(folder, modules, selectors, interpreter, *, loopback=False, discovery=None, declarations=None):
    commands = load(folder / "commands.json")
    for child in commands:
        require(child["timeout"] is False, "timed out: " + child["module"])
    require([c["module"] for c in commands] == modules, "profile coverage or order")
    ids = []
    for cmd in commands:
        module = cmd["module"]
        require(type(cmd["exit_code"]) is int and cmd["exit_code"] == 0 and cmd["timeout"] is False,
                "failed process " + module)
        row = load(folder / module / "result.json")
        expected = [interpreter, str(ROOT / "tools/run_cpu_file.py"), module,
                    "--out", str(folder.resolve() / module)]
        if loopback:
            require(row.get("loopback_only") is True, "missing loopback guard")
            expected.append("--loopback")
        else:
            for method in selectors.get(module, ()):
                expected.extend(("--method", method))
        require(cmd["argv"] == expected and row["argv"] == expected[1:],
                "unexpected file, output or method filter in " + module)
        require(cmd["pid"] == row["pid"] and row["python"] == interpreter
                and cmd["cwd"] == row["cwd"] == str(ROOT)
                and row["module_file"] == row["test_file"] == str(ROOT / "tests" / (module + ".py"))
                and row["source_file"] == str(ROOT / "layer_streaming/__init__.py"),
                "process or source identity mismatch")
        methods = selectors.get(module)
        if declarations is not None:
            declaration = declarations[module]
            require(not methods and row["test_sha256"] == declaration["sha256"],
                    "test changed during run: " + module)
            methods = [name.removeprefix(f"tests.{module}.") for name in declaration["ids"]]
        ids.extend(verify_record(row, module, methods, ROOT / "tests" / (module + ".py"),
                                 folder / module / "production-calls.json", interpreter=interpreter,
                                 discovery=discovery))
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-only", action="store_true", help="validate source coverage without executing tests")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-python",
                        help="interpreter with the independent HF reference packages")
    args = parser.parse_args()
    config = load(CONFIG)
    if args.inventory_only:
        list(plan(config, "default", "reference"))
        batch = daily_inventory(config)
        print(json.dumps(dict(status="INVENTORY_ONLY", declarations=batch), indent=2))
        return 0
    if args.reference_python is None or args.output is None:
        parser.error("--reference-python and --output are required for execution")
    reference = str(Path(args.reference_python).absolute())
    rows = list(plan(config, sys.executable, reference))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="void",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    summary = dict(profiles_sha256=sha(CONFIG), profiles={}, interpreters={}, status="INCOMPLETE")
    for python in (sys.executable, reference):
        snapshot = subprocess.check_output([python, "-I", "-B", "-c",
            "import sys,json,importlib.metadata as m; print(json.dumps(dict(python=sys.version,prefix=sys.prefix,"
            "packages={p:m.version(p) for p in ('torch','transformers','huggingface-hub','tokenizers','numpy','safetensors')})))"],
            text=True, env=env)
        summary["interpreters"][python] = json.loads(snapshot)
    (out / "plan.json").write_text(json.dumps(dict(summary, matrix=rows), indent=2) + "\n")
    verify_environments(summary["interpreters"][sys.executable], summary["interpreters"][reference])
    failures, seen = [], set()
    for name, python, modules in rows:
        cmd = [python, "-I", "-B", str(ROOT / "tools/run_cpu_profile.py"),
               "--profile", name, "--output", str(out / name)]
        rc = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        record = dict(python=python, exit_code=rc, modules=modules, status="FAIL", discovery={})
        try:
            ids = verify_profile(out / name, modules, config.get("method_allowlists", {}).get(name, {}),
                                 python, discovery=record["discovery"])
            require(rc == 0 and not seen.intersection(ids) and len(set(ids)) == len(ids),
                    "nonzero exit or duplicated ID")
            seen.update(ids)
            record.update(status="PASS", ids=ids)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            failures.append(name)
            record["reason"] = str(exc)
        summary["profiles"][name] = record
        print(name, record["status"], len(record.get("ids", [])), record.get("reason", ""), flush=True)
    require(sha(CONFIG) == summary["profiles_sha256"], "profile set changed during execution")
    summary.update(status="FAIL" if failures else "PASS", failures=failures, unique_passed_ids=len(seen))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
