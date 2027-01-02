#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
python3 -IB deployment/docker/source_integrity.py verify --root "$root"
exec python3 -IB deployment/docker/image_build.py build "$@"
