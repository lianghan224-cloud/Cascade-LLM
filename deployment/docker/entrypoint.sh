#!/bin/bash
set -euo pipefail
mkdir -p /cache/cuda /cache/huggingface /results
cd /opt/cascade
case "${1:-doctor}" in
  doctor|inspect|shell) exec cascade "$@" ;;
  run|chat|benchmark|serve|qualify|validate|quantize)
    if [[ "${CASCADE_RUN_PREFLIGHT:-1}" == 1 ]]; then
      /opt/cascade/deployment/docker/preflight.sh
    fi
    exec cascade "$@" ;;
  *) exec "$@" ;;
esac
