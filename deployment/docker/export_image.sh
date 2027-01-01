#!/bin/bash
set -euo pipefail
dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
exec python3 -IB "$dir/image_build.py" export "$@"
