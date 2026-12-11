#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
python="${CASCADE_VENV_DIR:-$root/.venv}/bin/python"
[[ -x "$python" ]] || { echo 'Missing Python environment' >&2; exit 2; }
output=${CASCADE_MIGRATION_REPORT_DIR:-$(mktemp -d /tmp/cascade-cpu-verify-XXXXXXXX)}
export CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$python" -m pip check
"$python" "$root/tools/run_cpu_profile.py" --profile basic --output "$output/basic"
printf 'CPU verification records: %s\nGPU/model validation NOT_RUN.\n' "$output"
