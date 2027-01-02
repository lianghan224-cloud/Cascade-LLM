"""Run an explicit CPU profile in isolated processes; preserve first failures."""
import argparse
import builtins
import re
import json
import os
from pathlib import Path
import subprocess
import sys


# The raw logs stay local. Only structured diagnostics can be echoed to CI.
_TAIL_BYTES = 12000
_DIAGNOSTIC_ROWS = 24


def _test_name(value):
    if isinstance(value, str) and re.fullmatch(r"[\w.]{1,256}", value, re.ASCII):
        return value
    return "<unknown>"


def _guard_name(value):
    if not isinstance(value, str):
        return "<unknown>"
    if value.startswith("ctypes.dlopen"):
        return "ctypes.dlopen"  # The suffix contains the full library path.
    if value in ("connect", "connect_ex", "getaddrinfo", "real model assets",
                 "real generic launch", "real Native writer launch", "NVRTC/Driver",
                 "torch C CUDA", "requires CPU-only torch"):
        return value
    if re.fullmatch(r"(?:non-loopback socket\.|(?:original )?torch\.cuda\.|_cuda_)\w{1,64}", value, re.ASCII):
        return value
    return "<unknown>"


def _stderr_tail(path):
    """Extract unittest locations and exception classes, never paths, arguments or messages."""
    if path.is_symlink() or not path.is_file():
        return []
    try:
        with path.open("rb") as log:
            offset = max(0, os.fstat(log.fileno()).st_size - _TAIL_BYTES)
            log.seek(offset)
            lines = log.read(_TAIL_BYTES).decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    tail = []
    for line in (lines[1:] if offset else lines):
        location = re.match(r"(?:(?:FAIL|ERROR): )?(test_\w{1,128}) \((tests\.[\w.]{1,256})\)", line, re.ASCII)
        kind = line.partition(":")[0]
        if location and not line.endswith(" ... ok"):
            method, owner = location.groups()
            tail.append(owner if owner.endswith("." + method) else owner + "." + method)
        elif kind.endswith(("Error", "Exception", "Interrupt", "Exit")) and isinstance(
                getattr(builtins, kind, None), type):
            tail.append(kind)
        elif re.fullmatch(r"(?:FAILED|OK)(?: \([a-z =,0-9]{1,128}\))?", line):
            tail.append(line)
    return tail[-_DIAGNOSTIC_ROWS:]


def _report_failure(output, module, code, timed_out, *, pid=None):
    """Describe an already recorded failure without changing supervision or the verdict."""
    print(f"{module}: exit {code}" + (" (timeout)" if timed_out else ""), file=sys.stderr)
    try:
        receipt = output / module / "result.json"
        if receipt.parent.is_symlink() or receipt.is_symlink() or not receipt.is_file():
            raise ValueError
        payload = json.loads(receipt.read_bytes())
        if (not isinstance(payload, dict) or payload.get("module", module) != module
                or (pid is not None and payload.get("pid", pid) != pid)):
            raise ValueError
    except (OSError, ValueError, RecursionError):
        print("  missing or unreadable result.json", file=sys.stderr)
        payload = {}
    count = 0
    entries = payload.get("per_test")
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("status") == "PASS":
                continue
            status = entry.get("status")
            if status not in ("FAIL", "ERROR", "SKIP", "INCOMPLETE"):
                status = "UNKNOWN"
            print(f"  {status}: {_test_name(entry.get('id'))}", file=sys.stderr)
            count += 1
            if count == _DIAGNOSTIC_ROWS:
                break
    guards = payload.get("guard_violations")
    if isinstance(guards, list):
        for entry in guards[:_DIAGNOSTIC_ROWS]:
            if isinstance(entry, dict):
                rule = _guard_name(entry.get("boundary"))
                print(f"  guard: {rule} [{_test_name(entry.get('test_id'))}]", file=sys.stderr)
    for line in _stderr_tail(output / (module + ".stderr")):
        print("  stderr: " + line, file=sys.stderr)


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from tools.run_cpu_matrix import CONFIG, DAILY, load
    config = load(CONFIG)
    profiles = config["profiles"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(profiles), default="basic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.profile == DAILY and not args.collect_only:
        return run_daily(config, args)
    modules = profiles[args.profile]
    methods_by_module = config.get("method_allowlists", {}).get(args.profile, {})
    if methods_by_module and (
        set(methods_by_module) != set(modules)
        or any(not methods for methods in methods_by_module.values())
    ):
        parser.error("an exact-method profile requires a nonempty allowlist for every module")
    return run_modules(root, args.output, modules, methods_by_module, collect_only=args.collect_only)


def run_daily(config, args):
    """Run exactly the default matrix's guarded file commands and preserve partial results."""
    from collections import Counter
    from importlib.metadata import version
    from tools.run_cpu_matrix import CONFIG, DAILY, ROOT, daily_inventory, load, plan, require, sha, verify_profile

    out = args.output
    if out.exists():
        raise FileExistsError(out)
    expected, actual, results = [], [], []
    summary = dict(profile=DAILY, status="FAIL", python=sys.executable, profiles_sha256=sha(CONFIG),
                   expected=expected, actual=actual, results=results, modules=[])
    try:
        list(plan(config, "default", "reference"))
        manifest = daily_inventory(config)
        modules = config["profiles"][DAILY]
        for item in manifest.values():
            expected.extend(item["ids"])
        summary["declarations"] = manifest
        versions = dict(line.split("=", 1) for line in (ROOT / "deployment/docker/versions.env").read_text().splitlines()
                        if line and not line.startswith("#"))
        pins = dict(line.split("==", 1) for line in (ROOT / "requirements/cpu-hf-reference.lock").read_text().splitlines()
                    if line and not line.startswith("#"))
        pins["torch"] = versions["PYTORCH_VERSION"] + "+cpu"
        summary["packages"] = {name: version(name) for name in pins}
        require(summary["packages"] == pins, "daily profile needs the locked CPU reference environment")
        rc = run_modules(ROOT, out, modules, {})
        for command in load(out / "commands.json"):
            module = command["module"]
            path = out / module / "result.json"
            row = load(path) if path.is_file() else {}
            summary["modules"].append(dict(module=module, exit_code=command["exit_code"],
                                           timeout=command["timeout"], status=row.get("status", "MISSING")))
            actual.extend(row.get("executed_ids", []))
            results.extend(dict(id=entry["id"], status=entry["status"]) for entry in row.get("per_test", []))
        ids = verify_profile(out, modules, {}, sys.executable, declarations=manifest)
        require(rc == 0 and expected == ids == actual, "daily test ID or exit mismatch")
        require(sha(CONFIG) == summary["profiles_sha256"] and daily_inventory(load(CONFIG)) == manifest,
                "daily inventory changed during execution")
        summary["status"] = "PASS"
    except (KeyError, OSError, TypeError, ValueError, SyntaxError, ImportError) as exc:
        summary["reason"] = str(exc)
    counts = Counter(actual)
    summary.update(missing=sorted(set(expected)-set(actual)), extra=sorted(set(actual)-set(expected)),
                   duplicates=sorted(k for k, n in counts.items() if n > 1),
                   skipped=[r["id"] for r in results if r["status"] == "SKIP"],
                   failed=[r["id"] for r in results if r["status"] not in ("SKIP", "PASS")],
                   exit_code=int(summary["status"] != "PASS"))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(DAILY, summary["status"], len(actual), "of", len(expected), summary.get("reason", ""), flush=True)
    return summary["exit_code"]


def run_modules(root, output, modules, methods_by_module, *, collect_only=False, loopback=False):
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1",
                       NVIDIA_VISIBLE_DEVICES="void", OPENBLAS_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(root),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    records = []
    failed = False
    for module in modules:
        command = [sys.executable, str(root / "tools/run_cpu_file.py"), module,
                   "--out", str(output / module)]
        if loopback:
            command.append("--loopback")
        for method in methods_by_module.get(module, ()):
            command.extend(("--method", method))
        if collect_only:
            command.append("--collect-only")
        with (output / (module + ".stdout")).open("wb") as stdout, \
             (output / (module + ".stderr")).open("wb") as stderr:
            process = subprocess.Popen(command, cwd=root, env=environment,
                                       stdout=stdout, stderr=stderr)
            timed_out = False
            try:
                code = process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process.kill()  # Only the child created by this launcher.
                killed_exit = process.wait()
                code, timed_out = 124, True
        records.append(dict(module=module, argv=command, cwd=str(root),
                            pid=process.pid, exit_code=code, timeout=timed_out))
        if timed_out:
            records[-1]["termination_exit_code"] = killed_exit
        (output / "commands.json").write_text(json.dumps(records, indent=2))
        if code != 0:
            _report_failure(output, module, code, timed_out, pid=process.pid)
            failed = True
        if timed_out:
            break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
