#!/usr/bin/env python3
"""Read local DeepSeek V3 FP8 headers and budget without loading weights."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layer_streaming.checkpoint import CheckpointManifest  # noqa: E402
from layer_streaming.deepseek_fp8 import validate_fp8_block_manifest  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config_path = args.config or args.checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = CheckpointManifest.from_path(args.checkpoint)
    result = validate_fp8_block_manifest(config, manifest)
    result["checkpoint"] = str(args.checkpoint)
    result["metadata_only"] = True
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return result


if __name__ == "__main__":
    main()
