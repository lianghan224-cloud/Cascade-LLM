#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
python3 -I deployment/docker/source_integrity.py verify --root "$root"
set -a
source deployment/docker/versions.env
set +a
# CPU-only image build; never pass GPU devices to the builder.
exec docker build -f deployment/docker/Dockerfile --target runtime \
 --build-arg CUDA_IMAGE_VERSION="$CUDA_IMAGE_VERSION" \
 --build-arg UBUNTU_VERSION="$UBUNTU_VERSION" \
 --build-arg CASCADE_VERSION="$CASCADE_VERSION" \
 --build-arg PYTORCH_VERSION="$PYTORCH_VERSION" \
 --build-arg CUDA_VERSION="$CUDA_VERSION" \
 --build-arg PROVIDER_ABI="$PROVIDER_ABI" \
 --build-arg EXECUTION_PLAN_SCHEMA="$EXECUTION_PLAN_SCHEMA" \
 --build-arg RUN_REPORT_SCHEMA="$RUN_REPORT_SCHEMA" \
 -t "${CASCADE_IMAGE:-cascade-llm:cleaned}" .
