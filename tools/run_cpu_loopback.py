"""Discover and reconcile the CPU HTTP tests in separate guarded processes."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.run_cpu_matrix import CONFIG, ROOT, load, require, sha, verify_profile
from tools.run_cpu_profile import run_modules


def expected_ids(config):
    expected = config["loopback"]
    offline = {name for group in config["profiles"].values() for name in group}
    require(type(expected) is dict and expected and not offline.intersection(expected),
            "empty or overlapping HTTP module inventory")
    # Dedicated loopback modules may not silently disappear from the CI inventory.
    required = {path.stem for path in (ROOT / "tests").glob("test_*_loopback.py")}
    required.update(name for name, reason in config["excluded_from_default"].items()
                    if reason.startswith("REAL_LOCALHOST;"))
    missing = sorted(required - expected.keys())
    require(not missing, "unregistered HTTP modules: " + ", ".join(missing))
    ids = []
    for name, methods in expected.items():
        require(name.isidentifier() and name.startswith("test_")
                and (ROOT / "tests" / (name + ".py")).is_file()
                and type(methods) is list and methods, "invalid HTTP inventory")
        for method in methods:
            cls, _, func = method.partition(".")
            require(cls.isidentifier() and func.isidentifier() and func.startswith("test_"),
                    "invalid HTTP test ID")
            ids.append(f"tests.{name}.{method}")
    require(len(ids) == len(set(ids)), "repeated HTTP test ID")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    digest = sha(CONFIG)
    config = load(CONFIG)
    methods = config["loopback"]
    expected = expected_ids(config)
    modules = list(methods)
    # Discover every method. Use the inventory only to reconcile the actual IDs.
    code = run_modules(ROOT, out, modules, {}, loopback=True)
    summary = dict(status="FAIL", profiles_sha256=digest, expected=expected, exit_code=code)
    try:
        ids = verify_profile(out, modules, methods, sys.executable, loopback=True)
        require(code == 0 and ids == expected and sha(CONFIG) == digest,
                "failed child, coverage mismatch or inventory changed")
        summary.update(status="PASS", ids=ids, unique_passed_ids=len(ids))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        summary["reason"] = str(exc)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
