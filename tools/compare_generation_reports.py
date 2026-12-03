#!/usr/bin/env python3
"""Compare two complete-generation wall-clock records, not preset-token microbenchmarks."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from layer_streaming.timing import compare_complete_generations  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cascade", type=Path, required=True)
    parser.add_argument("--airllm", type=Path, required=True)
    args = parser.parse_args(argv)
    cascade = json.loads(args.cascade.read_text(encoding="utf-8"))
    airllm = json.loads(args.airllm.read_text(encoding="utf-8"))
    print(json.dumps(compare_complete_generations(cascade, airllm), indent=2))


if __name__ == "__main__":
    main()
