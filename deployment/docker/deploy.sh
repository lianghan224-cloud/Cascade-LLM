#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$root"
[[ -f .env ]] || { echo 'Configure .env from deployment/docker/.env.example first.' >&2; exit 2; }
docker compose --env-file .env -f deployment/docker/docker-compose.yml config --quiet
gpu_uuid=$(docker compose --env-file .env -f deployment/docker/docker-compose.yml config --format json | python3 -c 'import json,sys;print(json.load(sys.stdin)["services"]["cascade"]["environment"]["AUTHORIZED_GPU_UUID"])')
[[ "$gpu_uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]] || exit 2
exec flock -n "/tmp/cascade-$gpu_uuid.lock" docker compose --env-file .env -f deployment/docker/docker-compose.yml up --abort-on-container-exit --exit-code-from cascade
