#!/usr/bin/env python3
"""Read local DeepSeek V2-Lite checkpoint headers without loading weights."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layer_streaming.deepseek_v2_weights import preflight_deepseek_v2_lite_checkpoint  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config = json.loads((args.config or args.checkpoint / "config.json").read_text(
        encoding="utf-8",
    ))
    result = preflight_deepseek_v2_lite_checkpoint(args.checkpoint, config)
    result.update(checkpoint=str(args.checkpoint), metadata_only=True)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return result


if __name__ == "__main__":
    main()
