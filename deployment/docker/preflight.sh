#!/bin/bash
set -euo pipefail
# TARGET SERVER ONLY: this initializes CUDA, but launches no model/kernel test.
cd /opt/cascade
python /opt/cascade/deployment/docker/target_preflight.py "$@"
