#!/usr/bin/env bash
# Run locally on an authorized host or as a single scheduled step.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
unset PYTHONPATH CASCADE_GPU_AUTHORIZED CASCADE_G5_AUTHORIZED ALLOCATED_GPU_UUID
unset CASCADE_DEVICE_BINDING CASCADE_DEVICE_SHA256
exec "${CASCADE_PYTHON:-python3}" -B -u -m tools.practical_launch "$@"
