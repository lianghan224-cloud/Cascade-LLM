"""Run an explicit CPU profile in isolated processes; preserve first failures."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    profiles = json.loads((root / "tests/cpu_profiles.json").read_text())["profiles"]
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
    for module in profiles[args.profile]:
        command = [sys.executable, str(root / "tools/run_cpu_file.py"), module,
                   "--out", str(args.output / module)]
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
        failed = failed or code != 0
        if timed_out:
            break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
