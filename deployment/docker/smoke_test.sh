#!/bin/bash
set -euo pipefail
# Explicit target-server execution only, never run during image build.
run=$(mktemp -d /results/llama8b-smoke-XXXXXXXX)
exec > >(tee "$run/launcher.stdout") 2> >(tee "$run/launcher.stderr" >&2)
export SMOKE_OUTPUT_DIR="$run"
python /opt/cascade/deployment/docker/smoke_launcher.py
