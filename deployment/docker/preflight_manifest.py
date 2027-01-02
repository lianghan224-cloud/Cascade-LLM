"""CPU-only deployment input verification; never probes a device."""
import argparse
import json
import re
import subprocess
from pathlib import Path

def within(root, path):
    root = Path(root).resolve(strict=True)
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("checkpoint outside configured read-only model mount")
    return path

def checked_checkpoint(root, path):
    checkpoint=within(root,path)
    if not checkpoint.is_dir():
        raise ValueError("checkpoint must be a directory")
    # A safe checkpoint root alone is insufficient if weights or tokenizer
    # material escape via symlinks. Check names before hashing content.
    for child in checkpoint.rglob("*"):
        if child.is_symlink():
            if within(root,child).is_dir():
                raise ValueError("symlink directories not allowed in verified checkpoint")
    return checkpoint

def verify_deployment_input(argv, *, model_root, source_root):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--execution-manifest", type=Path)
    choice.add_argument("--legacy-smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.legacy_smoke:
        # Historic one-shot recipe, not a generic admission or qualification.
        cfg = json.loads((source_root / "configs/llama8b-smoke.json").read_text())
        checkpoint = checked_checkpoint(model_root, cfg["checkpoint"])
        receipt = source_root / "deployment/docker/MODEL_SHA256SUMS"
        subprocess.run(["sha256sum", "--strict", "-c", str(receipt)],
                       cwd=checkpoint, capture_output=True, text=True, check=True)
        return {"kind": "explicit_legacy_smoke", "checkpoint": str(checkpoint),
                "target": None, "qualification": "environment_only"}
    from layer_streaming.entry_manifest import load_manifest, NATIVE
    manifest_path = args.execution_manifest.resolve(strict=True)
    # Validate model mount before hashing payload or calling the loader.
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint = checked_checkpoint(model_root, manifest_path.parent / data["checkpoint"])
    manifest = load_manifest(manifest_path)
    manifest.verify()
    if manifest.checkpoint != checkpoint or manifest.profile != NATIVE:
        raise ValueError("GPU preflight requires an explicit Native manifest")
    return {"kind": "execution_manifest", "checkpoint": str(checkpoint),
            "checkpoint_sha256": manifest.sha256, "target": dict(manifest.native)["sm"],
            "limits": dict(manifest.limits), "native": dict(manifest.native), "qualification": "environment_only"}

def entry_manifest_arg(argv):
    """Extract exactly one manifest from the actual run/serve/benchmark CLI."""
    found = []
    for i, argument in enumerate(argv):
        if argument == "--execution-manifest":
            if i + 1 >= len(argv) or argv[i+1].startswith("--"):
                raise ValueError("missing execution manifest value")
            found.append(argv[i+1])
        elif argument.startswith("--execution-manifest="):
            found.append(argument.split("=", 1)[1])
    if len(found) != 1 or not found[0]:
        raise ValueError("exactly one execution manifest required for GPU preflight")
    return found[0]

def locked_torch_version(lock):
    """Read the exact distribution pin from the same lockfile installed by Docker."""
    rows=[line.split("#",1)[0].strip() for line in Path(lock).read_text().splitlines()]
    torch_rows=[line for line in rows if re.match(r"^torch(?=[^a-zA-Z0-9_.-]|$)",line,re.I)]
    if len(torch_rows)!=1 or not re.fullmatch(r"torch==[0-9a-z.+_-]+",torch_rows[0],re.I):
        raise ValueError("one exact torch runtime pin required")
    return torch_rows[0].split("==",1)[1]


def expected_uuid(value):
    if not isinstance(value, str) or not re.fullmatch(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", value):
        raise ValueError("explicit full authorized physical GPU UUID required")
    return "GPU-" + value[4:].lower()

def preflight_reserves(deployment):
    """Legacy smoke minima are a recipe, not generic model limits.

    Native checks declared GPU/pin reservations; the live runtime still owns
    KV allocation, host budget, and complete admission.
    """
    mib = 1024**2
    if deployment["kind"]=="explicit_legacy_smoke":
        return 8192*mib, 600*mib, 24576*mib
    if deployment["kind"] in ("explicit_legacy_hardware_only","explicit_legacy_compatibility"):
        return None, None, None  # identity-only envelope: no declared model reservations
    if deployment["kind"]!="execution_manifest":
        raise ValueError("unknown deployment reservation contract")
    limits = deployment["limits"]
    gpu = (limits["gpu_weight_budget_mib"] + limits["safety_margin_mib"]
           + deployment["native"]["workspace_mib"]) * mib
    pin = limits["pinned_budget_mib"] * mib
    return gpu, pin, pin

def option_values(argv, key):
    values=[]
    for i, arg in enumerate(argv):
        if arg == key:
            if i+1 >= len(argv) or argv[i+1].startswith("--"):
                raise ValueError("missing option value: " + key)
            values.append(argv[i+1])
        elif arg.startswith(key+"="):
            values.append(arg[len(key)+1:])
    return values

def preflight_entry(argv, *, model_root, source_root, legacy_policy=None):
    """Bind the actual container command, including explicitly opted legacy CLI.

    Legacy uses a separate identity envelope, not a new execution path.
    """
    if not argv:
        raise ValueError("missing command")
    command, arguments=argv[0],argv[1:]
    if option_values(arguments,"--execution-manifest"):
        if command not in ("run","serve","benchmark"):
            raise ValueError("execution manifest unsupported for this command")
        from layer_streaming.entry_manifest import parse_manifest_command, SCHEMA
        # Same parser as cascade run/serve/benchmark, without model/device work.
        # Retain the stricter exactly-one-physical-manifest identity contract.
        manifest = entry_manifest_arg(arguments)
        opts = parse_manifest_command(command, arguments)
        if opts.execution_manifest != manifest:
            raise ValueError("parsed manifest identity differs from submitted command")
        verified = verify_deployment_input(["--execution-manifest", manifest],
                model_root=model_root, source_root=source_root)
        return dict(verified, command=command, manifest_schema=SCHEMA,
                    listen_port=opts.port if command=="serve" else None)
    if not legacy_policy:
        raise ValueError("explicit legacy compatibility identity or execution manifest required")
    policy=Path(legacy_policy).resolve(strict=True)
    from layer_streaming.entry_manifest import _json, checkpoint_digest
    data=_json(policy)
    if type(data) is not dict or set(data)!={"schema","checkpoints"} or data["schema"]!="cascade.legacy.preflight.v1":
        raise ValueError("invalid legacy preflight identity schema")
    declared=data["checkpoints"]
    if type(declared) is not dict:
        raise ValueError("legacy checkpoint map required")
    if command == "qualify":
        if declared or any(option_values(arguments,k) for k in ("--checkpoint","--config","--input")):
            raise ValueError("hardware worksheet must not claim checkpoint validation")
        return {"kind":"explicit_legacy_hardware_only","qualification":"environment_only"}
    if command not in ("run","serve","benchmark","chat","validate","quantize"):
        raise ValueError("unsupported legacy command")
    if command == "quantize":
        plugins=option_values(arguments,"--plugin")
        if plugins and plugins!=["int8_per_channel"]:
            raise ValueError("unbound legacy quantization plugin")
    key="--input" if command=="quantize" else "--checkpoint"
    paths=option_values(arguments,key); configs=option_values(arguments,"--config")
    if command in ("run","benchmark"):
        from layer_streaming.cli import legacy_dense_arguments
        if command=="run":
            from tools.run_llama31 import parse_args
        else:
            from tools.benchmark import parse_args
        if len(configs)>1 or (configs and paths):
            raise ValueError("ambiguous legacy checkpoint source")
        # Reject malformed legacy config or CLI before opening weights/probing GPU.
        # parse_with_config owns config types, defaults and option spelling.
        opts=parse_args(legacy_dense_arguments(command,arguments))
        paths=[str(p) for p in (opts.checkpoint if command=="benchmark" else [opts.checkpoint])]
    elif configs:
        raise ValueError("ambiguous legacy checkpoint source")
    if not paths or any(type(p) is not str or not p for p in paths):
        raise ValueError("explicit legacy checkpoint required")
    actual=[checked_checkpoint(model_root,p) for p in paths]
    expected={checked_checkpoint(model_root,policy.parent/p):h for p,h in declared.items()}
    if len(expected)!=len(declared) or set(actual)!=set(expected):
        raise ValueError("legacy checkpoint set differs from verified identity")
    for path,digest in expected.items():
        if not re.fullmatch(r"[a-f0-9]{64}",str(digest)) or checkpoint_digest(path)!=digest:
            raise ValueError("legacy checkpoint digest mismatch")
    return {"kind":"explicit_legacy_compatibility","checkpoints":{str(p):expected[p] for p in actual},
            "qualification":"environment_only"}
