#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
# Give integrity errors before prerequisites; verify the archived build input again.
python3 -I deployment/docker/source_integrity.py verify --root "$root"
fail() { printf '%s\n' "$*" >&2; exit 2; }
[[ $(git rev-parse --show-toplevel 2>/dev/null) == "$root" ]] ||
    fail "Source build requires the complete committed Git checkout (not a source ZIP). Use the offline image bundle otherwise."
revision=$(git rev-parse --verify HEAD)
[[ $revision =~ ^[0-9a-f]{40}$ ]] || fail "Expected a full Git SHA-1 revision."
[[ ${GIT_COMMIT-$revision} == "$revision" && ${GITHUB_SHA-$revision} == "$revision" ]] ||
    fail "Requested revision does not match checked out HEAD."
status=$(git status --porcelain=v1 --untracked-files=all --ignore-submodules=none)
[[ -z $status ]] ||
    fail "Refusing to build a dirty or untracked checkout as $revision."
command -v docker >/dev/null || fail "Docker CLI unavailable; build on a Docker-enabled Linux host."

# Build from the fixed commit, not from mutable/ignored local files.
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git archive "$revision" | tar -xf - -C "$stage"
cd "$stage"
python3 -I deployment/docker/source_integrity.py verify --root "$stage"
source docker/versions.env
# CPU-only image build; never pass GPU devices to the builder.
docker build -f deployment/docker/Dockerfile --target runtime \
 --build-arg GIT_COMMIT="$revision" \
 --build-arg PROVIDER_BUNDLE=generic \
 --build-arg IMAGE_TYPE=runtime \
 --build-arg CUDA_IMAGE_VERSION="$CUDA_IMAGE_VERSION" \
 --build-arg UBUNTU_VERSION="$UBUNTU_VERSION" \
 --build-arg CASCADE_VERSION="$CASCADE_VERSION" \
 --build-arg PYTORCH_VERSION="$PYTORCH_VERSION" \
 --build-arg CUDA_VERSION="$CUDA_VERSION" \
 --build-arg PROVIDER_ABI="$PROVIDER_ABI" \
 --build-arg EXECUTION_PLAN_SCHEMA="$EXECUTION_PLAN_SCHEMA" \
 --build-arg RUN_REPORT_SCHEMA="$RUN_REPORT_SCHEMA" \
 -t "${CASCADE_IMAGE:-cascade-llm:cleaned}" .
