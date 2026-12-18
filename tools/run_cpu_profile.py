"""Run an explicit CPU profile in isolated processes; preserve first failures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def _report_failure(output, module, code, timed_out):
    """Surface a guarded child failure in CI without changing the child policy."""
    print(f"{module}: exit {code}{' (timeout)' if timed_out else ''}", file=sys.stderr)
    try:
        result = json.loads((output / module / "result.json").read_text())
    except (OSError, ValueError):
        result = {}
    for entry in result.get("per_test", []):
        if entry.get("status") != "PASS":
            print(f"  {entry.get('status')}: {entry.get('id')}", file=sys.stderr)
    for entry in result.get("guard_violations", []):
        print(f"  guard: {entry.get('boundary')} [{entry.get('test_id')}]", file=sys.stderr)
    # Some exceptions occur before a result can be written; keep only a bounded
    # stderr tail, never dump the process environment or the model directory.
    try:
        with (output / (module + ".stderr")).open("rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 12000))
            tail = log.read().decode("utf-8", "replace")
    except OSError:
        tail = ""
    if tail:
        print(tail.rstrip(), file=sys.stderr)


def main():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "tests/cpu_profiles.json").read_text())
    profiles = config["profiles"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=sorted(profiles), default="basic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1",
                       PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(root),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    records = []
    failed = False
    methods_by_module = config.get("method_allowlists", {}).get(args.profile, {})
    if methods_by_module and (
        set(methods_by_module) != set(profiles[args.profile])
        or any(not methods for methods in methods_by_module.values())
    ):
        parser.error("an exact-method profile requires a nonempty allowlist for every module")
    print(f"CPU profile: {args.profile}", flush=True)
    for module in profiles[args.profile]:
        command = [sys.executable, str(root / "tools/run_cpu_file.py"), module,
                   "--out", str(args.output / module)]
        for method in methods_by_module.get(module, ()):
            command.extend(("--method", method))
        if args.collect_only:
            command.append("--collect-only")
        with (args.output / (module + ".stdout")).open("wb") as stdout, \
             (args.output / (module + ".stderr")).open("wb") as stderr:
            process = subprocess.Popen(command, cwd=root, env=environment,
                                       stdout=stdout, stderr=stderr)
            timed_out = False
            try:
                code = process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                process.kill()  # Only the child created by this launcher.
                process.wait()
                code, timed_out = 124, True
        records.append(dict(module=module, argv=command, cwd=str(root),
                            pid=process.pid, exit_code=code, timeout=timed_out))
        (args.output / "commands.json").write_text(json.dumps(records, indent=2))
        if code != 0:
            _report_failure(args.output, module, code, timed_out)
            failed = True
        if timed_out:
            break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
