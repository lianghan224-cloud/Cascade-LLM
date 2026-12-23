#!/bin/bash
set -euo pipefail
# Unlike optional hardware preflight, integrity applies to every command.
python3 -I /usr/local/libexec/cascade-source-integrity.py verify \
  --root /opt/cascade --strict runtime --stamp /usr/local/share/cascade/source-attestation.json
export PYTHONPATH=/opt/cascade
mkdir -p /cache/cuda /cache/huggingface /results
cd /opt/cascade
case "${1:-doctor}" in
  doctor|inspect|shell) exec cascade "$@" ;;
  run|chat|benchmark|serve|qualify|validate|quantize)
    if [[ "${CASCADE_RUN_PREFLIGHT:-1}" == 1 ]]; then
      /opt/cascade/deployment/docker/preflight.sh --entry "$@"
    fi
    exec cascade "$@" ;;
  *) exec "$@" ;;
esac
