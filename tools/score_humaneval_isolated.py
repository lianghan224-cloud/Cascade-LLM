#!/usr/bin/env python3
"""Execute HumanEval checks only inside a bounded, networkless container."""

import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def container_command(runtime, image, case_path, cidfile):
    return [runtime, "run", "--rm", "--pull=never", "--network=none",
            "--cidfile=" + str(cidfile),
            "--memory=256m", "--cpus=1", "--pids-limit=64",
            "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--user=65534:65534",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=16m",
            "--mount=type=bind,src={},dst=/case.py,readonly".format(case_path),
            image, "python", "-I", "-S", "/case.py"]


def score_one(sample, completion, *, runtime, image, timeout):
    if not runtime or not shutil.which(runtime):
        return {"status": "blocked_isolation_runtime_missing"}
    if not image:
        return {"status": "blocked_local_container_image_required"}
    source = sample["prompt"] + completion + "\n" + sample["test"] + "\ncheck({})\n".format(
        sample["entry_point"])
    try:
        ast.parse(source)
    except SyntaxError as error:
        return {"status": "invalid_syntax", "error": str(error)}
    with TemporaryDirectory() as temporary:
        case = Path(temporary) / "case.py"
        cidfile = Path(temporary) / "container.cid"
        case.write_text(source, encoding="utf-8")
        case.chmod(0o644)
        try:
            process = subprocess.run(container_command(runtime, image, case, cidfile),
                                     capture_output=True, text=True, timeout=timeout,
                                     check=False)
        except subprocess.TimeoutExpired:
            if cidfile.is_file():
                subprocess.run([runtime, "rm", "-f", cidfile.read_text().strip()],
                               capture_output=True, timeout=5, check=False)
            return {"status": "timeout"}
    return {"status": "passed" if process.returncode == 0 else "failed",
            "exit_code": process.returncode,
            "stderr_tail": process.stderr[-500:]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", choices=("docker", "podman"), default="podman")
    parser.add_argument("--image", required=True,
                        help="already installed local Python image; image pulling is disabled")
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if not shutil.which(args.runtime):
        parser.error("isolated container runtime is unavailable; generated code was not run")
    import pyarrow.parquet as parquet
    table = parquet.read_table(args.dataset_root / "HumanEval/openai_humaneval/test-00000-of-00001.parquet")
    by_id = {row["task_id"]: row for row in table.to_pylist()}
    results = []
    with args.predictions.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            sample_id = item["sample_id"]
            if sample_id not in by_id:
                raise ValueError("unknown HumanEval task ID: " + sample_id)
            results.append({"sample_id": sample_id, **score_one(
                by_id[sample_id], item["completion"], runtime=args.runtime,
                image=args.image, timeout=args.timeout)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"isolation": "container_networkless_bounded",
                                       "results": results}, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"samples": len(results),
                      "passed": sum(item["status"] == "passed" for item in results),
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
