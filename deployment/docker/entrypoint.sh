#!/bin/bash
set -euo pipefail
# Unlike optional hardware preflight, integrity applies to every command.
python3 -I /usr/local/libexec/cascade-source-integrity.py verify \
  --root /opt/cascade --strict runtime --stamp /usr/local/share/cascade/source-attestation.json >&2
export PYTHONPATH=/opt/cascade
mkdir -p /cache/cuda /cache/huggingface /results
cd /opt/cascade
if (( $# == 0 )); then set -- doctor; fi
case "$1" in
  quick-plan|quick-demo)
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec python3 -B /opt/cascade/deployment/docker/quick_runtime.py "$@" ;;
  doctor|inspect|shell) exec cascade "$@" ;;
  run|chat|benchmark|serve|qualify|validate|quantize)
    if [[ "${CASCADE_RUN_PREFLIGHT:-1}" == 1 ]]; then
      /opt/cascade/deployment/docker/preflight.sh --entry "$@" >&2
    fi
    exec cascade "$@" ;;
  *) exec "$@" ;;
esac
