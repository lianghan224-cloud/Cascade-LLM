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

def verify_deployment_input(argv, *, model_root, source_root):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--execution-manifest", type=Path)
    choice.add_argument("--legacy-smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.legacy_smoke:
        # Historic one-shot recipe, not a generic admission or qualification.
        cfg = json.loads((source_root / "configs/llama8b-smoke.json").read_text())
        checkpoint = within(model_root, cfg["checkpoint"])
        receipt = source_root / "deployment/docker/MODEL_SHA256SUMS"
        subprocess.run(["sha256sum", "--strict", "-c", str(receipt)],
                       cwd=checkpoint, capture_output=True, text=True, check=True)
        return {"kind": "explicit_legacy_smoke", "checkpoint": str(checkpoint),
                "target": None, "qualification": "environment_only"}
    from layer_streaming.entry_manifest import load_manifest, NATIVE
    manifest_path = args.execution_manifest.resolve(strict=True)
    # Validate model mount before hashing payload or calling the loader.
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint = within(model_root, manifest_path.parent / data["checkpoint"])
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
    if deployment["kind"] == "explicit_legacy_smoke":
        return 8192*mib, 600*mib, 24576*mib
    limits = deployment["limits"]
    gpu = (limits["gpu_weight_budget_mib"] + limits["safety_margin_mib"]
           + deployment["native"]["workspace_mib"]) * mib
    pin = limits["pinned_budget_mib"] * mib
    return gpu, pin, pin
